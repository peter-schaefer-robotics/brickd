"""Same-observation CPU/CUDA checkpoint parity, with a fixed CPU flow-noise stream."""
import argparse,json
from pathlib import Path
import numpy as np
from src.common import target_prompt

def compare(checkpoint: str,seed: int=91005,brick_id: str='brick_2') -> dict:
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for CPU/CUDA parity gate')
    from src.sim.env import SO101Env
    from src.control.run_sim import SimExecutor
    from src.control.policy import PolicyRunner
    from src.perception.canonical_view import PolicyConditioning,CanonicalView
    e=SO101Env(dr_profile='nominal',held_out=True)
    try:
        raw,_=e.reset(seed=seed,options={'task':2,'brick_count':4});ex=SimExecutor(e);g=ex.scan();nodes={k:n for k,n in g['nodes'].items() if not n['missed']};key=next(k for k,n in nodes.items() if n['source_id']==brick_id);c=PolicyConditioning(CanonicalView(**e.cfg['canonical_view']));c.select(g,key,'bin_good');obs=c.prepare(raw);prompt=target_prompt(2,key,{k:n['pos_3d'] for k,n in nodes.items()})
    finally:e.close()
    results=[]
    for device in ('cpu','cuda'):
        runner=PolicyRunner(checkpoint,device=device,seed=seed,self_contained=True);results.append(runner.chunk(obs,prompt));del runner
    diff=float(np.max(abs(results[0]-results[1])));return {'seed':seed,'brick':brick_id,'max_abs_action_delta_rad':diff,'passed':diff<.01}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--seed',type=int,default=91005);p.add_argument('--brick',default='brick_2');p.add_argument('--output',default='parity.json');a=p.parse_args();r=compare(a.checkpoint,a.seed,a.brick);Path(a.output).write_text(json.dumps(r,indent=2));print(r);raise SystemExit(0 if r['passed'] else 1)
