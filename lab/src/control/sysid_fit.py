"""Fit a delayed second-order joint response using measured position trajectories."""
import argparse,time
from pathlib import Path
import numpy as np
import yaml
from scipy.optimize import least_squares
from src.control.calibrate_gravity import load_factory

def simulate(cmd: np.ndarray,initial: float,dt: float,damping: float,friction: float,latency: int,kp: float=85.,inertia: float=.025,kv: float=2.) -> np.ndarray:
    q=float(initial); v=0.; out=[q]; sub=max(1,int(np.ceil(dt/.001))); h=dt/sub
    for i in range(1,len(cmd)):
        for _ in range(sub):
            torque=kp*(cmd[max(0,i-latency)]-q)-(damping+kv)*v-friction*np.tanh(v/.015);v+=h*torque/inertia;q+=h*v
        out.append(q)
    return np.asarray(out)

def fit(cmd: np.ndarray,actual: np.ndarray,dt: float=1/30) -> dict:
    if cmd.shape!=actual.shape or cmd.ndim!=2 or cmd.shape[1]!=6 or len(cmd)<30:raise ValueError('invalid 6-axis trajectory')
    result=[]
    for j in range(6):
        best=None
        for delay in range(3):
            def residual(p):return simulate(cmd[:,j],actual[0,j],dt,*p,delay)-actual[:,j]
            opt=least_squares(residual,[.45,.08],bounds=([.02,0],[2.,.4]),max_nfev=40); rmse=float(np.sqrt(np.mean(opt.fun**2)))
            candidate={'damping':float(opt.x[0]),'frictionloss':float(opt.x[1]),'latency_frames':delay,'rmse_rad':rmse}
            if best is None or rmse<best['rmse_rad']:best=candidate
        result.append(best)
    return {'joints':result,'dt':dt,'model':'second_order_joint_proxy'}

def fit_mujoco(cmd: np.ndarray, actual: np.ndarray, seed: int=42) -> dict:
    """Coordinate-descent system ID in the compiled SO-101 rigid-body model."""
    import mujoco as mj
    from src.sim.env import SO101Env
    if cmd.shape!=actual.shape or cmd.ndim!=2 or cmd.shape[1]!=6 or len(cmd)<30:raise ValueError('invalid 6-axis trajectory')
    env=SO101Env(render=False,dr_profile='nominal');env.reset(seed=seed,options={'task':0});m=env.model;vid=env.vidx; qid=env.qidx
    initial=env.data.qpos.copy();initial[qid]=actual[0];damp=m.dof_damping[vid].copy();fric=m.dof_frictionloss[vid].copy();delays=np.zeros(6,dtype=int)
    def response() -> np.ndarray:
        m.dof_damping[vid]=damp;m.dof_frictionloss[vid]=fric;d=mj.MjData(m);d.qpos[:]=initial;d.ctrl[env.aidx]=actual[0];mj.mj_forward(m,d);out=[actual[0].copy()]
        for i in range(1,len(cmd)):
            target=cmd[np.maximum(0,i-delays),np.arange(6)];d.ctrl[env.aidx]=np.clip(target,*env.limits.T)
            while d.time+m.opt.timestep/2<i/30:mj.mj_step(m,d)
            out.append(d.qpos[qid].copy())
        return np.asarray(out)
    try:
        for j in range(6):
            best=None
            for delay in range(3):
                delays[j]=delay
                def residual(p):
                    damp[j],fric[j]=p;return response()[:,j]-actual[:,j]
                opt=least_squares(residual,np.clip([damp[j],fric[j]],[.02,0],[2.,.4]),bounds=([.02,0],[2.,.4]),max_nfev=18,diff_step=.02)
                err=float(np.sqrt(np.mean(opt.fun**2)));candidate=(err,delay,*opt.x)
                if best is None or err<best[0]:best=candidate
            _,delays[j],damp[j],fric[j]=best
        error=np.sqrt(np.mean((response()-actual)**2,axis=0))
        return {'model':'mujoco_so101','dt':1/30,'joints':[{'damping':float(damp[j]),'frictionloss':float(fric[j]),'latency_frames':int(delays[j]),'rmse_rad':float(error[j])} for j in range(6)]}
    finally:env.close()

def collect(robot,guard,duration: float=30.) -> tuple[np.ndarray,np.ndarray]:
    home=robot.get_observation().state[:6].copy();cmd=[];actual=[]; start=time.monotonic()
    try:
        for i in range(int(duration*30)):
            t=i/30; target=home+.055*np.sin(2*np.pi*np.array([.31,.43,.57,.67,.79,.23])*t);target[-1]=home[-1]
            obs=robot.get_observation(); action=guard.step(obs,target);robot.send_action(action);cmd.append(action);actual.append(obs.state[:6]);time.sleep(max(0,start+(i+1)/30-time.monotonic()))
    finally:robot.emergency_stop()
    return np.array(cmd),np.array(actual)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples');p.add_argument('--mujoco',action='store_true',help='fit compiled rigid-body dynamics instead of fast proxy');p.add_argument('--factory');p.add_argument('--confirm-clear-workspace',action='store_true');p.add_argument('--output',default='configs/sysid_fitted.yaml');a=p.parse_args()
    if a.samples:d=np.load(a.samples);cmd,actual=d['q_cmd'],d['q_actual']
    elif a.factory and a.confirm_clear_workspace:
        robot,guard,*_=load_factory(a.factory)
        try:cmd,actual=collect(robot,guard)
        finally:robot.disconnect()
    else:p.error('provide samples or explicitly confirm hardware excitation')
    Path(a.output).write_text(yaml.safe_dump(fit_mujoco(cmd,actual) if a.mujoco else fit(cmd,actual)))
if __name__=='__main__':main()
