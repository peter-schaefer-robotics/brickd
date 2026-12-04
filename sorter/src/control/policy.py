"""LeRobot checkpoint inference, with identical pre/postprocessing for PyTorch and IR."""
from pathlib import Path
import json
import numpy as np
class PolicyRunner:
    def __init__(self,checkpoint,device='cpu',ir=None,ov_device='GPU',seed=42,*,self_contained=False):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class,make_pre_post_processors
        self.torch=torch; self.device=device; self.cfg=PreTrainedConfig.from_pretrained(checkpoint); self.cfg.device=device; self.kind=self.cfg.type
        if self_contained and self.kind=='smolvla':
            self.cfg.load_vlm_weights=False
        self.pre,self.post=make_pre_post_processors(policy_cfg=self.cfg,pretrained_path=checkpoint,preprocessor_overrides={'device_processor':{'device':device}})
        self.rng=torch.Generator(device=device).manual_seed(seed); self.ir=None
        if ir:
            import openvino as ov
            self.ir=ov.Core().compile_model(str(ir),ov_device); self.spec=json.loads(Path(ir).with_suffix('.json').read_text()); self.policy=None
        else: self.policy=get_policy_class(self.kind).from_pretrained(checkpoint,config=self.cfg,strict=self_contained).to(device).eval()
    def reset(self):
        if self.policy is not None: self.policy.reset()
    def preprocess(self,obs,task):
        t=self.torch; batch={'observation.state':t.as_tensor(obs['observation.state'],dtype=t.float32),'task':task}
        for k,v in obs.items():
            if k.startswith('observation.images.'):
                name=k
                if self.kind=='smolvla' and k not in self.cfg.image_features:
                    from src.common import CAMERAS
                    name='observation.images.camera'+str(CAMERAS.index(k.rsplit('.',1)[-1])+1)
                if name not in self.cfg.image_features: continue
                a=t.as_tensor(np.asarray(v)); batch[name]=a.permute(2,0,1).float()/255 if a.ndim==3 and a.shape[-1]==3 else a.float()
        return self.pre(batch)
    def inputs(self,batch):
        keys=list(self.cfg.image_features)+['observation.state']; values=[batch[k] for k in keys]
        if self.kind=='smolvla':
            from lerobot.utils.constants import OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK
            keys.extend([OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK,'flow_noise']); values.extend([batch[OBS_LANGUAGE_TOKENS],batch[OBS_LANGUAGE_ATTENTION_MASK],self.torch.randn((1,self.cfg.chunk_size,self.cfg.max_action_dim),generator=self.rng,device=self.device)])
        return keys,values
    def chunk(self,obs,task):
        t=self.torch; batch=self.preprocess(obs,task); keys,values=self.inputs(batch)
        with t.inference_mode():
            if self.ir is not None:
                x={k:v.detach().cpu().numpy() for k,v in zip(keys,values)}; result=self.ir(x); actions=t.from_numpy(np.asarray(result[self.ir.output(0)]))
            elif self.kind=='smolvla': actions=self.policy.predict_action_chunk(batch,noise=values[-1])
            else: actions=self.policy.predict_action_chunk(batch)
            result=self.post(actions).detach().cpu().numpy()[0]
        return result[:min(self.cfg.n_action_steps,12) if self.kind=='smolvla' else self.cfg.n_action_steps]
