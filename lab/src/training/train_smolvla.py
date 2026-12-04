"""Pin the LeRobot v0.4.4 interface; explicitly override stale checkpoint features."""
import argparse,json,os,shlex,subprocess,sys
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
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--output',required=True); p.add_argument('--repo-id',default='local/so101_multitask'); p.add_argument('--policy',choices=['smolvla','act'],default='smolvla'); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--steps',type=int); p.add_argument('--batch-size',type=int); p.add_argument('--checkpoint'); p.add_argument('--tiny',action='store_true'); p.add_argument('--dry-run',action='store_true'); p.add_argument('--bf16',action='store_true'); p.add_argument('--require-coverage',action='store_true'); p.add_argument('--oracle-report',help='successful held-out oracle gate JSON, required for new SmolVLA training'); p.add_argument('--allow-unbalanced',action='store_true',help='explicitly bypass coverage only for debugging/legacy datasets'); p.add_argument('--co-train',metavar='SIM_ROOT',help='--root must be the real dataset'); p.add_argument('--sim-repo-id',default='local/so101_sim'); p.add_argument('--real-fraction',type=float,default=.7); p.add_argument('--swap-every',type=int,default=0); p.add_argument('--swap-patience',type=int,default=2);p.add_argument('--swap-device',choices=['cpu','cuda'],help='checkpoint evaluation device (defaults to the training device)');p.add_argument('--swap-wrist',choices=['rgb','grayscale'],default='grayscale');p.add_argument('--resume-config'); a=p.parse_args(); cmd=command(a.root,a.output,a.repo_id,a.policy,a.device,a.steps,a.batch_size,a.tiny,a.checkpoint); env=os.environ.copy()
    if a.bf16:
        if a.device!='cuda': p.error('--bf16 requires CUDA')
        env['ACCELERATE_MIXED_PRECISION']='bf16'
    if a.co_train or a.swap_every:
        prefix=[sys.executable,'-m','src.training.cotrain']
        if a.co_train:prefix+=['--sim-root',a.co_train,'--sim-repo-id',a.sim_repo_id,'--real-fraction',str(a.real_fraction)]
        if a.swap_every:
            prefix+=['--swap-every',str(a.swap_every),'--swap-patience',str(a.swap_patience)]
            cmd=[x for x in cmd if not x.startswith('--save_freq=')]+[f'--save_freq={a.swap_every}']
        prefix+=['--swap-wrist',a.swap_wrist,'--swap-device',a.swap_device or a.device];cmd=prefix+cmd[1:]
    if a.resume_config:
        cmd=(prefix if a.co_train or a.swap_every else ['lerobot-train'])+[f'--config_path={a.resume_config}','--resume=true']
    print(shlex.join(cmd),flush=True)
    if not a.dry_run:
        from src.data.coverage import guard_dataset, coverage, read_manifest
        if a.policy=='smolvla' and not a.tiny and not a.allow_unbalanced or a.require_coverage:
            gate_root=Path(a.co_train or a.root)
            if not a.oracle_report: p.error('new SmolVLA training requires --oracle-report; use --allow-unbalanced only for debugging')
            import numpy as np
            from src.eval.eval_swap import summarize
            report=json.loads(Path(a.oracle_report).read_text()); rows=report['rows']
            if not summarize(rows,oracle=True)['passed'] or any(r['target_xy'] is None for r in rows):raise SystemExit('physical oracle gate failed')
            if not coverage(read_manifest(gate_root),np.array([r['target_xy'] for r in rows]))['passed']: raise SystemExit('counterfactual coverage gate failed')
        guard_dataset(Path(a.root));
        if a.co_train:guard_dataset(Path(a.co_train))
        subprocess.run(cmd,check=True,env=env)
if __name__=='__main__': main()
