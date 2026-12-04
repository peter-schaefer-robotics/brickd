"""Fit an unloaded gravity/load model with conservative safe-pose sampling."""
import argparse, importlib, time
from pathlib import Path
import numpy as np
import yaml
from src.common import config,vec

def basis(q: np.ndarray) -> np.ndarray:
    q=np.asarray(q); return np.concatenate([np.ones((*q.shape[:-1],1)),np.sin(q),np.cos(q),np.sin(np.cumsum(q[...,:5],axis=-1)),np.cos(np.cumsum(q[...,:5],axis=-1))],axis=-1)

def fit(q: np.ndarray,load: np.ndarray,ridge: float=.05) -> dict:
    q=np.asarray(q); load=np.asarray(load); X=basis(q)
    if q.shape!=load.shape or q.ndim!=2 or q.shape[1]!=6 or len(q)<20:raise ValueError('20 or more six-axis poses required')
    w=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@load); return {'weights':w.tolist(),'rmse_nm':np.sqrt(np.mean((X@w-load)**2,axis=0)).tolist()}

def expected_load(calib: dict,q: np.ndarray) -> np.ndarray:return (basis(q)@np.asarray(calib['weights'])).astype(np.float32)

def load_factory(spec: str):
    mod,name=spec.split(':',1); return getattr(importlib.import_module(mod),name)()

def safe_move(robot,guard,goal: np.ndarray,timeout: float=12.) -> None:
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        obs=robot.get_observation(); cmd=guard.step(obs,goal)
        if np.max(abs(obs.state[:6]-goal))<.035:return
        robot.send_action(cmd);time.sleep(.02)
    raise RuntimeError('safe move timed out')

def collect(robot,guard,read_load,seed: int=42) -> tuple[np.ndarray,np.ndarray]:
    rng=np.random.default_rng(seed); home=robot.get_observation().state[:6].copy(); poses=[]; loads=[]
    try:
        for _ in range(20):
            target=home+rng.uniform(-.12,.12,6);target[-1]=home[-1];target=np.clip(target,*guard.limits.T);safe_move(robot,guard,target);time.sleep(.4)
            obs=robot.get_observation(); poses.append(obs.state[:6]);loads.append(vec(read_load()))
        safe_move(robot,guard,home)
    finally:robot.emergency_stop()
    return np.array(poses),np.array(loads)

def sim_samples(seed: int=42) -> tuple[np.ndarray,np.ndarray]:
    """Unloaded in-air SO-101 poses, using compiled MuJoCo gravity/actuation."""
    import mujoco as mj
    from src.sim.env import SO101Env
    from src.control.robot_interface import SimRobot
    from src.control.safety_watchdog import Watchdog
    env=SO101Env(render=False,dr_profile='nominal');env.reset(seed=seed,options={'task':0});robot=SimRobot(env);robot.connect();d=mj.MjData(env.model)
    def fk(q):
        d.qpos[:]=env.data.qpos;d.qpos[env.qidx]=q;mj.mj_forward(env.model,d);return d.site_xpos[env.site].copy()
    guard=Watchdog(robot,env.limits,fk);rng=np.random.default_rng(seed);home=env.q;qs=[];loads=[]
    try:
        for _ in range(20):
            target=np.clip(home+np.r_[rng.uniform(-.12,.12,5),0],*env.limits.T)
            for i in range(120):
                cmd=guard.step(robot.get_observation(),target);env.step(cmd,observe=False)
                if i>=45 and np.max(abs(env.q-target))<.035:break
            else:raise RuntimeError('simulation calibration pose did not settle')
            qs.append(env.q);loads.append(env.raw_torque.copy())
        return np.asarray(qs),np.asarray(loads)
    finally:env.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples');p.add_argument('--sim',action='store_true');p.add_argument('--factory',help='module:function -> (connected robot, watchdog, raw load callback)');p.add_argument('--confirm-unloaded',action='store_true');p.add_argument('--output',default='configs/gravity_calib.yaml');a=p.parse_args()
    if a.sim:q,load=sim_samples()
    elif a.samples:
        d=np.load(a.samples);q,load=d['q'],d['load']
    elif a.factory and a.confirm_unloaded:
        robot,guard,reader=load_factory(a.factory)
        try:q,load=collect(robot,guard,reader)
        finally:robot.disconnect()
    else:p.error('provide --samples or --factory with --confirm-unloaded')
    Path(a.output).write_text(yaml.safe_dump(fit(q,load)))
if __name__=='__main__':main()
