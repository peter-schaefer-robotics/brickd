"""Pin the LeRobot v0.4.4 interface; explicitly override stale checkpoint features."""
import argparse,json,os,shlex,subprocess
from pathlib import Path
from src.common import config,CAMERAS

def command(root,output,repo_id,policy='smolvla',device='cpu',steps=None,batch_size=None,tiny=False,checkpoint=None):
    cfg=config('smolvla_multitask.yaml' if policy=='smolvla' else 'act_local_grasp.yaml'); meta=json.loads((Path(root)/'meta/info.json').read_text()); features=meta['features']; dim=features['observation.state']['shape'][0]; assert dim in (13,19,25)
    opts={**cfg['training']}; opts['steps']=steps or opts['steps']; opts['batch_size']=batch_size or opts['batch_size']; opts.update({'dataset.root':str(Path(root).resolve()),'dataset.repo_id':repo_id,'dataset.video_backend':'pyav','output_dir':str(Path(output).resolve()),'policy.device':device,'wandb.enable':False})
    opts.update({'policy.'+k:v for k,v in cfg['policy'].items()})
    if policy=='smolvla':
        # Base checkpoint already has a 32-wide projection. No slicing or resizing weights.
        keys={f'observation.images.{k}':f'observation.images.camera{i+1}' for i,k in enumerate(CAMERAS)}; ins={'observation.state':{'type':'STATE','shape':[dim]}}
        for k,v in keys.items():
            c,h,w=features[k]['shape']; ins[v]={'type':'VISUAL','shape':[c,h,w]}
        opts['rename_map']=keys; opts['policy.input_features']=ins; opts['policy.use_amp']=device=='cuda'
        if checkpoint: opts['policy.path']=checkpoint
    elif checkpoint:
        opts.pop('policy.type',None); opts['policy.path']=checkpoint
    if tiny: opts.update(steps=1,batch_size=1,num_workers=0,save_freq=1)
    def val(v): return json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list,bool)) else str(v)
    return ['lerobot-train',*[f'--{k}={val(v)}' for k,v in opts.items()]]

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--output',required=True); p.add_argument('--repo-id',default='local/so101_multitask'); p.add_argument('--policy',choices=['smolvla','act'],default='smolvla'); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--steps',type=int); p.add_argument('--batch-size',type=int); p.add_argument('--checkpoint'); p.add_argument('--tiny',action='store_true'); p.add_argument('--dry-run',action='store_true'); p.add_argument('--bf16',action='store_true'); a=p.parse_args(); cmd=command(a.root,a.output,a.repo_id,a.policy,a.device,a.steps,a.batch_size,a.tiny,a.checkpoint); env=os.environ.copy()
    if a.bf16:
        if a.device!='cuda': p.error('--bf16 requires CUDA')
        env['ACCELERATE_MIXED_PRECISION']='bf16'
    print(shlex.join(cmd),flush=True)
    if not a.dry_run: subprocess.run(cmd,check=True,env=env)
if __name__=='__main__': main()
