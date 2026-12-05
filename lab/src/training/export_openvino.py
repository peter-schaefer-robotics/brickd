"""Static IR export with actual samples, deterministic flow-noise input and parity gates."""
import argparse,json
from pathlib import Path
import numpy as np

def convert(model,examples,path,names,precision='fp16',device='CPU',calibration=None,atol=.03,rtol=.05,route_map=None,transform=None,flow_steps=None):
    import openvino as ov
    import torch
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); model.eval(); first=examples[0]
    with torch.inference_mode(): reference=[model(*x).detach().cpu().numpy() for x in examples]
    ir=ov.convert_model(model,example_input=tuple(first));
    if len(ir.inputs)!=len(names): raise ValueError(f'export input contract differs: {len(ir.inputs)} != {len(names)}')
    for port,name,value in zip(ir.inputs,names,first): port.get_tensor().set_names({name});
    ir.reshape({name:list(v.shape) for name,v in zip(names,first)}); ir.output(0).get_tensor().set_names({'actions'})
    if precision in ('int4','int8_weights'):
        import nncf
        ir=nncf.compress_weights(ir,mode=nncf.CompressWeightsMode.INT4_ASYM if precision=='int4' else nncf.CompressWeightsMode.INT8_ASYM)
    if precision=='int8':
        import nncf
        if not calibration: raise ValueError('INT8 requires representative calibration samples')
        data=nncf.Dataset(calibration,lambda row:{k:v.detach().cpu().numpy() for k,v in zip(names,row)}); ir=nncf.quantize(ir,data,subset_size=len(calibration))
    ov.save_model(ir,str(path),compress_to_fp16=precision=='fp16'); errors=[]
    if route_map:
        from src.control.ov_routing import auto_route
        route=auto_route(path,[{k:v.detach().cpu().numpy() for k,v in zip(names,x)} for x in examples],reference,Path(route_map),transform=transform);device=route['selected']['device'];hint=route['selected']['precision']
    else:hint='f16' if device=='NPU' else 'f32'
    compiled=ov.Core().compile_model(str(path),device,{'INFERENCE_PRECISION_HINT':hint})
    for x,ref in zip(examples,reference):
        got=np.asarray(compiled({k:v.detach().cpu().numpy() for k,v in zip(names,x)})[compiled.output(0)]); np.testing.assert_allclose(got,ref,atol=atol,rtol=rtol); errors.append(float(np.max(abs(got-ref))))
    report={'inputs':{k:list(v.shape) for k,v in zip(names,first)},'precision':precision,'parity_device':device,'max_abs_error':max(errors),'atol':atol,'rtol':rtol,'parity_examples':len(errors),'flow_steps':flow_steps}; path.with_suffix('.json').write_text(json.dumps(report,indent=2)); return report

def _traceable_kv_cache():
    """LeRobot 0.7.0 SmolVLA uses transformers' DynamicCache, whose first update concatenates onto an
    empty rank-1 tensor; OpenVINO cannot convert that Concat. During export the first write assigns
    the K/V directly (numerically identical), later writes concatenate as usual."""
    import contextlib
    from transformers.cache_utils import DynamicLayer
    original=DynamicLayer.update
    def update(self,key_states,value_states,*args,**kwargs):
        if not self.is_initialized or self.keys is None or self.keys.numel()==0:
            if not self.is_initialized: self.lazy_initialization(key_states,value_states)
            self.keys,self.values=key_states,value_states; return self.keys,self.values
        return original(self,key_states,value_states,*args,**kwargs)
    @contextlib.contextmanager
    def patched():
        DynamicLayer.update=update
        try: yield
        finally: DynamicLayer.update=original
    return patched()

def policy_export(checkpoint,root,repo_id,path,precision,device,samples,route_map=None,flow_steps=None):
    with _traceable_kv_cache(): return _policy_export(checkpoint,root,repo_id,path,precision,device,samples,route_map,flow_steps)

def _policy_export(checkpoint,root,repo_id,path,precision,device,samples,route_map=None,flow_steps=None):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from src.control.policy import PolicyRunner
    runner=PolicyRunner(checkpoint); policy=runner.policy; cfg=runner.cfg
    policy.float()  # FP32 reference for parity (the VLM loads in bf16); the IR is FP16-compressed separately
    if cfg.type not in ('smolvla','act'):raise ValueError('full IR export supports SmolVLA/ACT only')
    if flow_steps is not None:
        if cfg.type!='smolvla' or not hasattr(cfg,'num_steps'):raise ValueError('unsupported flow-step export')
        cfg.num_steps=flow_steps
    class Wrapper(torch.nn.Module):
        def __init__(self): super().__init__(); self.p=policy
        def forward(self,*values):
            n=len(cfg.image_features); batch={k:v for k,v in zip(cfg.image_features,values[:n])}; batch['observation.state']=values[n]
            if cfg.type=='act': return self.p.predict_action_chunk(batch)
            from lerobot.utils.constants import OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK
            batch[OBS_LANGUAGE_TOKENS]=values[n+1]; batch[OBS_LANGUAGE_ATTENTION_MASK]=values[n+2]; images,masks=self.p.prepare_images(batch); state=self.p.prepare_state(batch)
            return self.p.model.sample_actions(images,masks,values[n+1],values[n+2],state,noise=values[n+3])[:,:,:cfg.action_feature.shape[0]]
    if cfg.type=='smolvla':runner.static_tokens=int(cfg.tokenizer_max_length)
    dataset=LeRobotDataset(repo_id,root=root); ids=np.linspace(0,len(dataset)-1,min(samples+3,len(dataset)),dtype=int); examples=[]
    for i in ids:
        row=dataset[int(i)]; batch=runner.preprocess({k:v for k,v in row.items() if k.startswith('observation.')},row['task']); names,values=runner.inputs(batch); examples.append(values)
    if len(examples)<4: raise ValueError('need at least four real samples')
    print(convert(Wrapper(),examples[:3],path,names,precision,device,examples[3:],atol=.01,rtol=.05,route_map=route_map,flow_steps=cfg.num_steps if cfg.type=='smolvla' else None,transform=lambda a:runner.post(torch.from_numpy(np.asarray(a).copy())).detach().float().cpu().numpy()))

def onnx_export(source,path,shapes,precision,device,calibration_dir=None,atol=.03,rtol=.05):
    """For segmentation or anomaly models: named ONNX inputs, real NPZ parity/calibration."""
    import openvino as ov
    import onnxruntime as ort
    if not calibration_dir: raise ValueError('provide real .npz samples for parity')
    rows=[dict(np.load(p)) for p in sorted(Path(calibration_dir).glob('*.npz'))];
    if len(rows)<2: raise ValueError('need at least two samples')
    model=ov.convert_model(source); model.reshape(shapes)
    if precision=='int8':
        import nncf
        model=nncf.quantize(model,nncf.Dataset(rows[1:]),subset_size=len(rows)-1)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); ov.save_model(model,str(path),compress_to_fp16=precision=='fp16'); compiled=ov.Core().compile_model(str(path),device); sess=ort.InferenceSession(str(source),providers=['CPUExecutionProvider']); ref=sess.run(None,rows[0]); out=compiled(rows[0]); errors=[]
    for port,expected in zip(compiled.outputs,ref):
        actual=np.asarray(out[port]); np.testing.assert_allclose(actual,expected,atol=atol,rtol=rtol); errors.append(float(np.max(np.abs(actual.astype(float)-expected.astype(float)))))
    path.with_suffix('.json').write_text(json.dumps({'max_abs_error':max(errors),'precision':precision,'device':device,'parity_examples':1},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='kind',required=True); a=sub.add_parser('policy'); a.add_argument('--checkpoint',required=True); a.add_argument('--root',required=True); a.add_argument('--repo-id',default='local/so101_multitask'); a.add_argument('--samples',type=int,default=32); a.add_argument('--auto-route',action='store_true'); a.add_argument('--device-map',default='configs/ov_device_map.yaml'); a.add_argument('--flow-steps',type=int,choices=[1,3,5,10]); b=sub.add_parser('onnx'); b.add_argument('--source',required=True); b.add_argument('--shapes',required=True,help='JSON mapping from input names to dimensions'); b.add_argument('--calibration-dir',required=True)
    for s in (a,b): s.add_argument('--output',required=True); s.add_argument('--precision',choices=['fp32','fp16','int8','int8_weights','int4'],default='fp16'); s.add_argument('--device',choices=['CPU','GPU','NPU'],default='CPU')
    x=p.parse_args(); policy_export(x.checkpoint,x.root,x.repo_id,x.output,x.precision,x.device,x.samples,x.device_map if x.auto_route else None,x.flow_steps) if x.kind=='policy' else onnx_export(x.source,x.output,json.loads(x.shapes),x.precision,x.device,x.calibration_dir)
