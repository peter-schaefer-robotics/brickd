"""Pin the LeRobot v0.4.4 interface; explicitly override stale checkpoint features."""
import argparse,json,os,shlex,subprocess,sys
from pathlib import Path
from src.common import config,CAMERAS

# Photometric-only augmentation: spatial crops/rotations would break the alignment between the
# canonical top view, its painted target marker and the state-vector target coordinates.
COLOR_TRANSFORMS={
    'brightness':{'weight':1.0,'type':'ColorJitter','kwargs':{'brightness':[0.8,1.2]}},
    'contrast':{'weight':1.0,'type':'ColorJitter','kwargs':{'contrast':[0.8,1.2]}},
    'saturation':{'weight':1.0,'type':'ColorJitter','kwargs':{'saturation':[0.6,1.4]}},
    'hue':{'weight':1.0,'type':'ColorJitter','kwargs':{'hue':[-0.04,0.04]}},
    'sharpness':{'weight':1.0,'type':'SharpnessJitter','kwargs':{'sharpness':[0.6,1.4]}},
}
# LoRA on the SmolVLM text + vision attention/MLP linears; the action expert and projections train fully.
VLM_LORA_TARGETS=r'model\.vlm_with_expert\.vlm\..*\.(q_proj|k_proj|v_proj|o_proj|out_proj|fc1|fc2|gate_proj|up_proj|down_proj)'
FULL_TRAINING_MODULES=['lm_expert','state_proj','action_in_proj','action_out_proj','action_time_mlp_in','action_time_mlp_out']


def default_workers() -> int:
    return max(2,min(8,(os.cpu_count() or 4)-1))


def command(root,output,repo_id,policy='smolvla',device='cpu',steps=None,batch_size=None,tiny=False,checkpoint=None,*,
            n_action_steps=None,num_workers=None,image_transforms=True,lora_rank=0,train_episodes=None,save_freq=None,log_freq=None,bf16=False,lr=None,gradient_accumulation_steps=1):
    cfg=config('smolvla_multitask.yaml' if policy=='smolvla' else 'act_local_grasp.yaml')
    features=json.loads((Path(root)/'meta/info.json').read_text())['features']
    dim=features['observation.state']['shape'][0]; assert dim in (13,19,25)
    opts={**cfg['training']}
    opts['steps']=steps or opts['steps']; opts['batch_size']=batch_size or opts['batch_size']
    if save_freq: opts['save_freq']=int(save_freq)
    if log_freq: opts['log_freq']=int(log_freq)
    # LeRobot 0.7.0 passes accelerator.mixed_precision ("no" by default) to Accelerate explicitly, so the
    # ACCELERATE_MIXED_PRECISION env var is ignored: set it in the config (also persisted for --resume).
    if bf16: opts['accelerator.mixed_precision']='bf16'
    if not tiny and gradient_accumulation_steps != 1:
        opts['accelerator.gradient_accumulation.steps'] = gradient_accumulation_steps
        # LeRobot 0.7 counts microbatches in its loop, checkpoints and LR schedule.
        # The launcher accepts optimizer steps and checkpoints on accumulation boundaries.
        for key in ('steps', 'save_freq', 'log_freq'):
            opts[key] *= gradient_accumulation_steps
    opts['num_workers']=num_workers if num_workers is not None else max(opts.get('num_workers',4),default_workers())
    opts.update({'dataset.root':str(Path(root).resolve()),'dataset.repo_id':repo_id,'dataset.video_backend':'pyav','output_dir':str(Path(output).resolve()),'policy.device':device})  # no --wandb.enable: removed in LeRobot >0.4 (W&B is off by default)
    if train_episodes is not None: opts['dataset.episodes']=sorted(int(e) for e in train_episodes)
    opts.update({'policy.'+k:v for k,v in cfg['policy'].items()})
    if n_action_steps: opts['policy.n_action_steps']=int(n_action_steps)
    if policy=='smolvla':
        # Base checkpoint already has a 32-wide projection. No slicing or resizing weights.
        # Stable camera slots (camera1=top, camera2=wrist, camera3=inspect); only stored cameras are inputs.
        keys={f'observation.images.{k}':f'observation.images.camera{i+1}' for i,k in enumerate(CAMERAS) if f'observation.images.{k}' in features}
        ins={'observation.state':{'type':'STATE','shape':[dim]}}
        for k,v in keys.items():
            c,h,w=features[k]['shape']; ins[v]={'type':'VISUAL','shape':[c,h,w]}
        opts['rename_map']=keys; opts['policy.input_features']=ins; opts['policy.use_amp']=device=='cuda'
        # Anneal the cosine schedule over the actual run, not the preset's 30k steps.
        opts['policy.scheduler_decay_steps']=opts['steps']
        effective_accumulation = opts.get('accelerator.gradient_accumulation.steps', 1)
        opts['policy.scheduler_warmup_steps']=min(1000,max(50,opts['steps']//effective_accumulation//10))*effective_accumulation
        if lr: opts['policy.optimizer_lr']=float(lr)   # fine-tune peak LR (preset 1e-4)
        if image_transforms:
            opts['dataset.image_transforms.enable']=True; opts['dataset.image_transforms.max_num_transforms']=2
            opts['dataset.image_transforms.tfs']=COLOR_TRANSFORMS
        if lora_rank:
            opts['policy.train_expert_only']=False
            opts.update({'peft.method_type':'LORA','peft.r':int(lora_rank),'peft.lora_alpha':2*int(lora_rank),
                         'peft.target_modules':VLM_LORA_TARGETS,'peft.full_training_modules':FULL_TRAINING_MODULES})
        if checkpoint: opts['policy.path']=checkpoint
    elif checkpoint:
        opts.pop('policy.type',None); opts['policy.path']=checkpoint
    if tiny: opts.update(steps=1,batch_size=1,num_workers=0,save_freq=1)
    def val(v): return json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list,bool)) else str(v)
    return ['lerobot-train',*[f'--{k}={val(v)}' for k,v in opts.items()]]


def split_by_scene(root,val_fraction: float) -> tuple[list[int],list[int]]:
    """Hold out whole scenes (seeds) so validation frames never share a layout with training."""
    from src.data.coverage import read_manifest
    rows=read_manifest(Path(root))
    # Stratified: hold out the same fraction of scenes from every (source shard, counterfactual, task, disturbed)
    # group, chosen by a seed hash (was the last seeds, so whole modes - e.g. all counterfactuals - fell out of val).
    import hashlib
    groups={}
    # also by shape class (box vs hard) and correction demos, so normal bricks stay in val (owner).
    shape=lambda k:None if not k else ('box' if k in ('brick_2x2','brick_2x4') else 'hard')
    for r in rows: groups.setdefault((r.get('source'),bool(r.get('counterfactual')),r.get('task'),bool(r.get('disturbance')),shape(r.get('target_kind')),bool(r.get('dagger_start'))),set()).add((r.get('source'),r['seed']))
    held=set()
    for keys in groups.values():
        keys=sorted(keys,key=lambda k:hashlib.sha1(f'{k[0]}:{k[1]}'.encode()).hexdigest())
        n_val=(max(1,int(round(len(keys)*val_fraction))) if len(keys)>=8 else int(round(len(keys)*val_fraction))) if val_fraction>0 else 0
        held|=set(keys[:n_val])
    train=[r['episode_index'] for r in rows if (r.get('source'),r['seed']) not in held]; val=[r['episode_index'] for r in rows if (r.get('source'),r['seed']) in held]
    return train,val

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--output',required=True); p.add_argument('--repo-id',default='local/so101_multitask'); p.add_argument('--policy',choices=['smolvla','act'],default='smolvla'); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--steps',type=int); p.add_argument('--batch-size',type=int); p.add_argument('--checkpoint'); p.add_argument('--tiny',action='store_true'); p.add_argument('--dry-run',action='store_true'); p.add_argument('--bf16',action='store_true'); p.add_argument('--require-coverage',action='store_true'); p.add_argument('--oracle-report',help='successful held-out oracle gate JSON, required for new SmolVLA training'); p.add_argument('--allow-unbalanced',action='store_true',help='explicitly bypass coverage only for debugging/legacy datasets'); p.add_argument('--co-train',metavar='SIM_ROOT',help='--root must be the real dataset'); p.add_argument('--sim-repo-id',default='local/so101_sim'); p.add_argument('--real-fraction',type=float,default=.7); p.add_argument('--swap-every',type=int,default=0); p.add_argument('--swap-patience',type=int,default=2);p.add_argument('--swap-device',choices=['cpu','cuda'],help='checkpoint evaluation device (defaults to the training device)');p.add_argument('--swap-wrist',choices=['rgb','grayscale'],default='rgb');p.add_argument('--resume-config')
    p.add_argument('--n-action-steps',type=int,help='executed actions per chunk (default: configs/smolvla_multitask.yaml)')
    p.add_argument('--num-workers',type=int,help=f'dataloader workers (default: max(config, {default_workers()}))')
    p.add_argument('--gradient-accumulation-steps', type=int, default=1)
    p.add_argument('--no-image-transforms',action='store_true',help='disable photometric augmentation')
    p.add_argument('--lora-rank',type=int,default=0,help='LoRA rank on the SmolVLM text+vision layers (0 = expert-only training)')
    p.add_argument('--log-freq',type=int,help='lerobot log interval in steps')
    p.add_argument('--save-freq',type=int,help='checkpoint every N steps (default: config training.save_freq)')
    p.add_argument('--lr',type=float,help='peak learning rate (default: SmolVLA preset 1e-4; ~5e-5 for fine-tunes)')
    p.add_argument('--frame-weights',help='npy from src.training.frame_weights: weighted frame sampling (quality / hard shapes / corrections)')
    p.add_argument('--val-fraction',type=float,default=0.,help='hold out this fraction of scenes; writes <output>.val_episodes.json')
    a=p.parse_args()
    if a.gradient_accumulation_steps < 1:
        p.error('--gradient-accumulation-steps must be positive')
    train_episodes=None
    if a.val_fraction>0:
        train_episodes,val_episodes=split_by_scene(a.root,a.val_fraction)
        Path(str(Path(a.output))+'.val_episodes.json').write_text(json.dumps({'train':train_episodes,'val':val_episodes}))
        print(f'held out {len(val_episodes)} validation episodes',flush=True)
    cmd=command(a.root,a.output,a.repo_id,a.policy,a.device,a.steps,a.batch_size,a.tiny,a.checkpoint,n_action_steps=a.n_action_steps,num_workers=a.num_workers,image_transforms=not a.no_image_transforms,lora_rank=a.lora_rank,train_episodes=train_episodes,save_freq=a.save_freq,log_freq=a.log_freq,bf16=a.bf16,lr=a.lr,gradient_accumulation_steps=a.gradient_accumulation_steps); env=os.environ.copy()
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
    if a.frame_weights:
        # Weighted sampling: same lerobot-train, EpisodeAwareSampler draws frames by weight.
        if a.co_train or a.swap_every: p.error('--frame-weights is not supported with --co-train/--swap-every')
        if not Path(a.frame_weights).exists(): p.error(f'{a.frame_weights} not found')
        env['SO101_FRAME_WEIGHTS']=str(Path(a.frame_weights).resolve()); cmd=[sys.executable,'-m','src.training.weighted_train']+cmd[1:]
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
