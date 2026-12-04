"""Slow watchdog-gated replay. Requires an explicitly calibrated robot factory."""
import argparse,time
import numpy as np
from src.control.calibrate_gravity import load_factory

def replay(robot,guard,actions: np.ndarray,speed: float=.25) -> None:
    actions=np.asarray(actions,dtype=np.float32)
    if actions.ndim!=2 or actions.shape[1]!=6 or not np.isfinite(actions).all() or not 0<speed<=.5:raise ValueError('invalid replay trajectory or speed')
    if np.any(actions<guard.limits[:,0]) or np.any(actions>guard.limits[:,1]):raise ValueError('trajectory exceeds calibrated joint limits')
    try:
        for target in actions:
            # Keep safety updates at 50 Hz even for very slow playback.
            for _ in range(max(1,round(50/(30*speed)))):
                obs=robot.get_observation(); cmd=guard.step(obs,target); robot.send_action(cmd);time.sleep(.02)
    finally:robot.emergency_stop()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',required=True);p.add_argument('--episode',type=int,default=0);p.add_argument('--factory',required=True);p.add_argument('--speed',type=float,default=.25);p.add_argument('--confirm-clear-workspace',action='store_true');a=p.parse_args()
    if not a.confirm_clear_workspace:p.error('clear the workspace and confirm before replay')
    from pathlib import Path
    import pyarrow.parquet as pq
    rows=[]
    for path in sorted((Path(a.dataset)/'data').rglob('*.parquet')):
        t=pq.read_table(path,columns=['episode_index','frame_index','action']).to_pydict();rows.extend((i,v) for e,i,v in zip(t['episode_index'],t['frame_index'],t['action']) if e==a.episode)
    if not rows:raise ValueError('episode not found')
    robot,guard,*_=load_factory(a.factory)
    try:replay(robot,guard,np.asarray([v for _,v in sorted(rows)]),a.speed)
    finally:robot.disconnect()
if __name__=='__main__':main()
