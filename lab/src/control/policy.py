"""LeRobot checkpoint inference, with identical pre/postprocessing for PyTorch and IR."""
from pathlib import Path
import json
import numpy as np
class PolicyRunner:
    def __init__(self,checkpoint,device='cpu',ir=None,ov_device='GPU',seed=42,*,self_contained=False,device_map=None,flow_steps=None,ir_variants=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class,make_pre_post_processors
        self.torch=torch; self.device=device; self.cfg=PreTrainedConfig.from_pretrained(checkpoint); self.cfg.device=device; self.kind=self.cfg.type; self.flow_steps=flow_steps
        if self_contained and self.kind=='smolvla':
            self.cfg.load_vlm_weights=False
        self.pre,self.post=make_pre_post_processors(policy_cfg=self.cfg,pretrained_path=checkpoint,preprocessor_overrides={'device_processor':{'device':device}})
        # Legacy checkpoints may contain zero coordinate std. Preserve all non-coordinate stats.
        for step in self.pre.steps:
            stats=getattr(step,'stats',None)
            if stats and 'observation.state' in stats and 'std' in stats['observation.state']:
                from src.data.coverage import floor_stats
                std=np.asarray(stats['observation.state']['std']);
                if std.shape[-1] in (13,19,25):
                    floor_stats(stats);step.to(device=device)
        self.rng=torch.Generator(device="cpu").manual_seed(seed); self.ir=None; self.ir_variants={}; self.static_tokens=None
        if ir_variants and not ir:raise ValueError("IR variants require a default --ir")
        if ir:
            import openvino as ov
            core=ov.Core(); precision='f16' if ov_device=='NPU' else 'f32'
            if device_map:
                from src.control.ov_routing import verified_route
                ov_device,precision=verified_route(Path(ir),Path(device_map),core)
            self.ov_device=ov_device; self.ir=core.compile_model(str(ir),ov_device,{'INFERENCE_PRECISION_HINT':precision}); self.spec=json.loads(Path(ir).with_suffix('.json').read_text()); self.policy=None
            if self.kind=='smolvla':
                from lerobot.utils.constants import OBS_LANGUAGE_TOKENS
                self.static_tokens=self.spec['inputs'][OBS_LANGUAGE_TOKENS][-1]
            if ir_variants:
                from src.control.ov_routing import verified_route
                variants=json.loads(Path(ir_variants).read_text())
                if self.kind!='smolvla' or set(variants)!=set(map(str,(1,3,5,10))):raise ValueError('adaptive IR requires verified SmolVLA variants for 1,3,5,10 steps')
                for key,item in variants.items():
                    path=Path(item['ir']); spec=json.loads(path.with_suffix('.json').read_text())
                    if spec.get('flow_steps')!=int(key) or spec['inputs']!=self.spec['inputs']:raise ValueError('IR variant input/flow mismatch')
                    d,h=verified_route(path,Path(item['device_map']),core)
                    self.ir_variants[int(key)]=core.compile_model(str(path),d,{'INFERENCE_PRECISION_HINT':h})
        else:
            self.policy=get_policy_class(self.kind).from_pretrained(checkpoint,config=self.cfg,strict=self_contained and self.kind=='smolvla').to(device).eval()
            if self_contained and self.kind=='smolvla':
                from safetensors import safe_open
                path=Path(checkpoint)/'model.safetensors'
                if not path.is_file():raise ValueError('self-contained inference requires local model.safetensors')
                # Safetensors loading copies into constructor dtype. Restore exact stored tensors
                # to preserve mixed BF16 VLM / FP32 flow expert across CPU and CUDA.
                params=dict(self.policy.named_parameters(remove_duplicate=False)); buffers=dict(self.policy.named_buffers(remove_duplicate=False))
                with safe_open(str(path),framework='pt',device='cpu') as f, torch.no_grad():
                    for key in f.keys():
                        obj=params.get(key,buffers.get(key))
                        if obj is not None:obj.data=f.get_tensor(key).to(device=device)
                self.policy.eval()
    def reset(self):
        if self.policy is not None: self.policy.reset()
    def reset_peak_vram(self):
        if self.torch.cuda.is_available() and str(self.device).startswith('cuda'):
            self.torch.cuda.reset_peak_memory_stats(self.device)
    def peak_vram_mb(self) -> float | None:
        if self.torch.cuda.is_available() and str(self.device).startswith('cuda'):
            return float(self.torch.cuda.max_memory_allocated(self.device) / (1024 * 1024))
        return None
    def preprocess(self,obs,task):
        t=self.torch; state=np.asarray(obs['observation.state']); dim=self.cfg.input_features['observation.state'].shape[0]
        if state.shape[-1]==25 and dim in (13,19):state=np.concatenate([state[:dim-7],state[-7:]])
        if state.shape[-1]!=dim:raise ValueError('checkpoint state dimension mismatch')
        batch={'observation.state':t.as_tensor(state,dtype=t.float32),'task':task}
        for k,v in obs.items():
            if k.startswith('observation.images.'):
                name=k
                if k not in self.cfg.image_features and 'observation.images.camera'+str(('top','wrist','inspect').index(k.rsplit('.',1)[-1])+1) in self.cfg.image_features:
                    from src.common import CAMERAS
                    name='observation.images.camera'+str(CAMERAS.index(k.rsplit('.',1)[-1])+1)
                if name not in self.cfg.image_features: continue
                v=np.asarray(v); shape=tuple(self.cfg.image_features[name].shape)
                if v.ndim==3 and v.shape[-1]==3 and v.shape[:2]!=shape[1:]:
                    # Match the stored training resolution (e.g. 256x256 wrist) exactly.
                    import cv2
                    v=cv2.resize(v,(shape[2],shape[1]),interpolation=cv2.INTER_AREA)
                a=t.as_tensor(v); batch[name]=a.permute(2,0,1).float()/255 if a.ndim==3 and a.shape[-1]==3 else a.float()
        return self.pre(batch)
    def inputs(self,batch):
        # Exported IR graphs need every declared image input; the PyTorch path lets the policy pad absent
        # cameras itself (e.g. SmolVLA trained on top+wrist still declares the base model's camera3).
        image_keys=[k for k in self.cfg.image_features if self.ir is not None or k in batch]
        keys=image_keys+['observation.state']; values=[batch[k] for k in keys]
        if self.kind=='smolvla':
            from lerobot.utils.constants import OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK
            tokens,mask=batch[OBS_LANGUAGE_TOKENS],batch[OBS_LANGUAGE_ATTENTION_MASK]
            if self.static_tokens is not None:
                pad=self.static_tokens-tokens.shape[-1]
                if pad<0:raise ValueError('language prompt exceeds exported token shape')
                if pad:
                    tokens=self.torch.nn.functional.pad(tokens,(0,pad));mask=self.torch.nn.functional.pad(mask,(0,pad))
            keys.extend([OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK,'flow_noise']); values.extend([tokens,mask,self.noise((1,self.cfg.chunk_size,self.cfg.max_action_dim))])
        return keys,values
    def noise(self,shape: tuple, dtype=None):
        return self.torch.randn(shape,generator=self.rng,dtype=self.torch.float32,device='cpu').to(device=self.device,dtype=dtype or self.torch.float32)
    def _chunk(self,obs,task,full: bool=False,rtc_kwargs: dict|None=None,flow_steps: int|None=None):
        t=self.torch; batch=self.preprocess(obs,task)
        if self.ir is not None or self.kind=='smolvla':keys,values=self.inputs(batch)
        with t.inference_mode():
            if self.ir is not None:
                steps=flow_steps or self.flow_steps
                graph=self.ir_variants.get(steps,self.ir)
                x={k:v.detach().cpu().numpy() for k,v in zip(keys,values)}; result=graph(x); actions=t.from_numpy(np.asarray(result[graph.output(0)]))
            else:
                import inspect
                steps=flow_steps or self.flow_steps; fn=self.policy.predict_action_chunk; kw=dict(rtc_kwargs or {})
                if self.kind=='smolvla':kw['noise']=values[-1]
                elif self.kind=='pi05':
                    kw['noise']=self.noise((1,self.cfg.chunk_size,self.cfg.max_action_dim))
                elif self.kind in ('xvla','molmoact2'):
                    # Do not silently claim cross-device parity for samplers without a noise input.
                    if 'noise' not in inspect.signature(fn).parameters:raise RuntimeError(f'{self.kind} sampler lacks explicit deterministic noise adapter')
                    dim=self.policy.model.dim_action if self.kind=='xvla' else self.cfg.expected_max_action_dim
                    kw['noise']=self.noise((1,self.cfg.chunk_size,dim))
                if steps and self.kind!='act':
                    if self.kind=='smolvla': attr='num_steps'
                    elif hasattr(self.cfg,'num_inference_steps'):attr='num_inference_steps'
                    elif hasattr(self.cfg,'num_denoising_steps'):attr='num_denoising_steps'
                    else:raise ValueError('flow step override unsupported')
                    if not hasattr(self.cfg,attr):raise ValueError(f'no {attr} in checkpoint')
                    previous=getattr(self.cfg,attr);setattr(self.cfg,attr,steps)
                    try:actions=fn(batch,**kw)
                    finally:setattr(self.cfg,attr,previous)
                else:actions=fn(batch,**kw)
            result=self.post(actions).detach().float().cpu().numpy()[0]
        if result.ndim==1:result=result[None,:]
        if self.kind in ('xvla','evo1','nat_vla') and result.ndim==2 and result.shape[1]>6:result=result[:,:6]
        if result.ndim!=2 or result.shape[1]!=6:raise ValueError('policy must output six joint commands')
        if not np.isfinite(result).all():raise ValueError('nonfinite policy action')
        return result if full else result[:self.cfg.n_action_steps]

    def chunk(self, obs, task, uncertainty_samples: int = 1, *, full: bool=False, rtc_kwargs: dict|None=None,flow_steps: int|None=None):
        steps=flow_steps or getattr(self,'flow_steps',None)
        if steps and getattr(self,'ir',None) is not None and steps not in self.ir_variants and steps!=self.spec.get('flow_steps'):raise ValueError('static IR flow steps cannot be overridden; export and verify a matching graph')
        if not 1 <= uncertainty_samples <= 3: raise ValueError('uncertainty_samples must be 1..3')
        chunks=np.stack([(self._chunk(obs,task,full,rtc_kwargs,flow_steps) if flow_steps is not None else self._chunk(obs,task,full,rtc_kwargs)) for _ in range(uncertainty_samples)])
        self.last_uncertainty=float(np.max(chunks.std(axis=0)))
        return chunks[0]
