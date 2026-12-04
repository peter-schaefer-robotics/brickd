"""Optional advisory short-horizon simulation screening, no real command output."""
import numpy as np

def screen(env,chunks: list[np.ndarray],workspace: list,destination: str|None=None,horizon: int=12) -> np.ndarray|None:
    import mujoco as mj
    bounds=np.asarray(workspace);m=env.model;data=mj.MjData(m);kind=mj.mjtState.mjSTATE_INTEGRATION;state=np.empty(mj.mj_stateSize(m,kind));mj.mj_getState(m,env.data,state,kind);arms={m.body(name).id for name in ('gripper','moving_jaw_so101_v1')};bins={m.body(b).id for b in env.rnd.bins};valid=[]
    for i,chunk in enumerate(chunks[:3]):
        if not len(chunk) or not np.isfinite(chunk).all():continue
        mj.mj_setState(m,data,state,kind);mj.mj_forward(m,data);cost=0.;safe=True
        for command in chunk[:horizon]:
            q=data.qpos[env.qidx];cmd=np.clip(q+np.clip(command-q,-env.cfg['robot']['max_relative_target'],env.cfg['robot']['max_relative_target']),*env.limits.T);cost+=float(np.linalg.norm(cmd-q));data.ctrl[env.aidx]=cmd
            for _ in range(round(1/(env.fps*m.opt.timestep))):
                mj.mj_step(m,data);p=data.site_xpos[env.site]
                if np.any(p<bounds[0]) or np.any(p>bounds[1]) or any({int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])}&arms and {int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])}&bins for c in data.contact[:data.ncon]):safe=False;break
            if not safe:break
        if safe:valid.append((cost,i))
    return chunks[valid[0][1]] if valid else None  # preserve student preference among safe candidates
