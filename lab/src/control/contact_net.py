"""10-frame contact classifier; deterministic watchdog remains authoritative."""
from collections import deque
import numpy as np
LABELS=('FREE_SPACE','GRASP_OK','EMPTY_GRASP','SLIP','COLLISION_STALL')

def make_model():
    import torch.nn as nn
    return nn.Sequential(nn.Conv1d(24,64,3,padding=1),nn.ReLU(),nn.Conv1d(64,96,3,padding=1),nn.ReLU(),nn.Conv1d(96,32,1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(32,5))

class ContactWindow:
    def __init__(self, predictor, threshold: float=.9):
        self.predict=predictor; self.threshold=threshold; self.history=deque(maxlen=10); self.previous=None
    def update(self,state: np.ndarray,timestamp: float) -> str|None:
        s=np.asarray(state,np.float32); q=s[:6]; dq=np.zeros(6,np.float32) if self.previous is None else (q-self.previous[0])/max(timestamp-self.previous[1],1e-3); self.previous=(q.copy(),timestamp)
        self.history.append(np.r_[q,dq,s[6:]].astype(np.float32))
        if len(self.history)<10:return None
        logits=np.asarray(self.predict(np.stack(self.history).T[None])).reshape(5); p=np.exp(logits-logits.max()); p/=p.sum(); i=int(p.argmax()); return LABELS[i] if p[i]>=self.threshold else None

class ContactRecorder:
    """Labels from real MuJoCo bilateral jaw contact, lift and measured stall."""
    def __init__(self): self.history=deque(maxlen=10); self.windows=[]; self.labels=[]; self.grasped=False
    def capture(self,e,teacher,brick: str,expect_grasp: bool) -> None:
        import mujoco as mj
        q=e.full_state; dq=e.data.qvel[e.vidx]; self.history.append(np.r_[q[:6],dq,q[6:]].astype(np.float32)); bilateral=len(teacher.contacts(brick))==2
        force=np.zeros(6); collision=False; target=e.model.body(brick).id; jaws={e.model.body(n).id for n in ('gripper','moving_jaw_so101_v1')}
        for i,c in enumerate(e.data.contact[:e.data.ncon]):
            bodies={int(e.model.geom_bodyid[g]) for g in (c.geom1,c.geom2)}
            if bodies & jaws and target not in bodies:
                mj.mj_contactForce(e.model,e.data,i,force); collision|=abs(force[0])>5
        label=4 if collision and np.max(abs(q[6:11]))>.2 else 1 if bilateral else 3 if self.grasped and expect_grasp else 2 if expect_grasp and q[5]<-.10 else 0
        self.grasped=bilateral if expect_grasp else False
        if len(self.history)==10:self.windows.append(np.stack(self.history).T); self.labels.append(label)
    def reset_episode(self):
        self.history.clear();self.grasped=False
    def save(self,path) -> None:
        np.savez_compressed(path,x=np.asarray(self.windows,np.float32),y=np.asarray(self.labels,np.int64))

class OVContact:
    def __init__(self,path,device: str='CPU'):
        import openvino as ov
        self.device=device;self.model=ov.Core().compile_model(str(path),device)
        if tuple(self.model.input().shape)!=(1,24,10):raise ValueError('contact model must have static (1,24,10) input')
    def __call__(self,x: np.ndarray) -> np.ndarray:return np.asarray(self.model([x])[self.model.output(0)])
