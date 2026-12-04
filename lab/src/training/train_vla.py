"""Versioned LeRobot training presets, with explicit admission and CLI validation."""
import argparse,json,os,shlex,subprocess,sys
from pathlib import Path
from src.common import config,CAMERAS

BACKBONES=('smolvla','xvla','pi05','molmoact2','act')
def options(root: str,output: str,backbone: str,hardware: str,steps: int,device: str,repo_id: str,checkpoint: str|None=None,batch_size: int|None=None,accum: int|None=None,norm_mode: str='quantiles',state_dim: int=25) -> dict:
    preset=config(f'models/{backbone}.yaml'); policy=dict(preset['policy']); profile=preset[hardware]; features=json.loads((Path(root)/'meta/info.json').read_text())['features']
    if features['observation.state']['shape']!=[25] or features['action']['shape']!=[6]: raise ValueError('expected canonical 25D / 6D dataset')
    if state_dim not in (13,25):raise ValueError('state_dim must be 13 or 25')
    if checkpoint:
        for k in ('type','checkpoint_path','pretrained_path'):policy.pop(k,None)
        policy['path']=checkpoint
    if backbone=='molmoact2':policy['scheduler_decay_steps']=steps;policy['scheduler_warmup_steps']=min(100,max(1,steps//10))
    if device=='cpu' and 'dtype' in policy:policy['dtype']='float32'
    if backbone=='pi05' and norm_mode=='mean_std':policy['normalization_mapping']={'VISUAL':'IDENTITY','STATE':'MEAN_STD','ACTION':'MEAN_STD'}
    if backbone=='smolvla' and state_dim==13:raise ValueError('13D baseline uses separately generated 13D dataset and legacy trainer')
    images={f'observation.images.{k}':f'observation.images.camera{i+1}' if backbone=='smolvla' else f'observation.images.{k}' for i,k in enumerate(CAMERAS)}
    ins={'observation.state':{'type':'STATE','shape':[25]}}
    for k,v in images.items():ins[v]={'type':'VISUAL','shape':features[k]['shape']}
    policy['input_features']=ins;policy['output_features']={'action':{'type':'ACTION','shape':[6]}}
    return {'dataset.root':str(Path(root).resolve()),'dataset.repo_id':repo_id,'dataset.video_backend':'pyav','output_dir':str(Path(output).resolve()),'steps':steps,'batch_size':batch_size or profile['batch_size'],'num_workers':2,'save_freq':min(1000,steps),'rename_map':images,'policy.device':device,'accelerator.mixed_precision':'bf16' if device=='cuda' else 'no','accelerator.gradient_accumulation.steps':accum or profile['gradient_accumulation'],**{'policy.'+k:v for k,v in policy.items()}}

def cli(opts: dict) -> list[str]:
    return ['lerobot-train',*[f'--{k}={json.dumps(v,separators=(",",":")) if isinstance(v,(dict,list,bool)) else v}' for k,v in opts.items()]]

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--backbone',choices=BACKBONES,default='smolvla');p.add_argument('--hardware-profile',choices=['l4_24gb','a100_80gb'],default='l4_24gb');p.add_argument('--steps',type=int,default=3000);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--repo-id',default='local/so101_multitask');p.add_argument('--checkpoint');p.add_argument('--batch-size',type=int);p.add_argument('--grad-accum',type=int);p.add_argument('--norm-mode',choices=['quantiles','mean_std'],default='quantiles');p.add_argument('--oracle-report');p.add_argument('--allow-unbalanced',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--resume-config');a=p.parse_args()
    opts=options(a.root,a.output,a.backbone,a.hardware_profile,a.steps,a.device,a.repo_id,a.checkpoint,a.batch_size,a.grad_accum,a.norm_mode);cmd=cli(opts)
    if a.resume_config:cmd=['lerobot-train',f'--config_path={a.resume_config}','--resume=true']
    print(shlex.join(cmd),flush=True)
    if a.dry_run:return
    from importlib.metadata import version
    if version('lerobot')!='0.7.0':raise RuntimeError('modern trainer requires isolated LeRobot 0.7.0 environment; legacy train_smolvla remains available')
    from src.data.coverage import guard_dataset,coverage,read_manifest
    from src.eval.eval_swap import summarize
    import numpy as np
    root=Path(a.root)
    if not a.allow_unbalanced:
        if not a.oracle_report:p.error('--oracle-report required')
        rows=json.loads(Path(a.oracle_report).read_text())['rows']
        if not summarize(rows,oracle=True)['passed'] or any(r['target_xy'] is None for r in rows) or not coverage(read_manifest(root),np.array([r['target_xy'] for r in rows]))['passed']:raise RuntimeError('oracle or dataset coverage failed')
    guard_dataset(root)
    if a.backbone=='pi05' and a.norm_mode=='quantiles':
        from src.data.quantiles import update_quantiles
        update_quantiles(root)
    subprocess.run(cmd,check=True)
if __name__=='__main__':main()
