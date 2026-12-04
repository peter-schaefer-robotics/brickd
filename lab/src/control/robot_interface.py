"""Internal radians contract; real drivers must provide explicit calibration and telemetry."""
from dataclasses import dataclass
from typing import Protocol,Callable
import time
import numpy as np
from src.common import JOINTS,vec
from src.sim.telemetry import Telemetry
@dataclass
class RobotObservation:
    state: np.ndarray
    xyz: np.ndarray
    timestamp: float
    images: dict

class Robot(Protocol):
    joint_names: tuple
    def connect(self): ...
    def disconnect(self): ...
    def get_observation(self)->RobotObservation: ...
    def send_action(self,target): ...
    def emergency_stop(self): ...

class SimRobot:
    joint_names=JOINTS
    def __init__(self,env): self.env=env; self.connected=False; self.last=None
    def connect(self): self.connected=True
    def disconnect(self): self.connected=False
    def get_observation(self):
        if not self.connected: raise RuntimeError('not connected')
        return RobotObservation(self.env.full_state.copy(),self.env.xyz,time.monotonic(),{})
    def policy_observation(self,conditioning=None):
        raw=self.env.observe(); return conditioning.prepare(raw) if conditioning else raw
    def send_action(self,target):
        if not self.connected: raise RuntimeError('not connected')
        self.last=self.env.step(target)
    def emergency_stop(self): self.send_action(self.env.q)

class PhysicalAIAdapter:
    """Wrap a connected PhysicalAI robot protocol. User supplies measured torque, FK and stop.

    `units` is explicit: official PhysicalAI robot protocol uses radians; some LeRobot drivers use degrees or normalized gripper positions.
    """
    joint_names=JOINTS
    def __init__(self,driver,fk:Callable,load_nm:Callable,gravity_nm:Callable,stop:Callable,cameras:Callable=lambda:{},units='radians',wrist_color_mode='grayscale'):
        if units not in ('radians','degrees'): raise ValueError('calibrate normalized grippers separately')
        self.driver=driver; self.fk=fk; self.load=load_nm; self.gravity=gravity_nm; self.stop=stop; self.cameras=cameras; self.units=units; self.wrist_color_mode=wrist_color_mode; self.filter=Telemetry(); self.target=None; self.connected=False
    def connect(self):
        self.driver.connect()
        if set(self.driver.joint_names)!=set(JOINTS): self.driver.disconnect(); raise ValueError('driver joint names differ')
        self.order=[list(self.driver.joint_names).index(j) for j in JOINTS]; self.inverse=np.argsort(self.order); self.connected=True
    def disconnect(self): self.driver.disconnect(); self.connected=False
    def get_observation(self):
        if not self.connected: raise RuntimeError('not connected')
        raw=self.driver.get_observation(); stamp=time.monotonic(); q=vec(np.asarray(raw.joint_positions)[self.order]); q=np.deg2rad(q) if self.units=='degrees' else q
        if self.target is None: self.target=q.copy()
        state=self.filter.update(q,self.target,self.load(raw,q),self.gravity(q)); xyz=vec(self.fk(q),3); return RobotObservation(state,xyz,stamp,{})
    def policy_observation(self,conditioning=None):
        obs=self.get_observation(); raw={'observation.state':obs.state,**self.cameras()}
        if self.wrist_color_mode=='grayscale' and 'observation.images.wrist' in raw:
            import cv2
            wrist=raw['observation.images.wrist']; gray=cv2.cvtColor(wrist,cv2.COLOR_RGB2GRAY) if wrist.ndim==3 else wrist; raw['observation.images.wrist']=np.repeat(gray[...,None],3,axis=-1).astype(np.uint8)
        return conditioning.prepare(raw) if conditioning else raw
    def send_action(self,target):
        if not self.connected: raise RuntimeError('not connected')
        self.target=vec(target); q=np.rad2deg(self.target) if self.units=='degrees' else self.target; self.driver.send_action(q[self.inverse].tolist())
    def emergency_stop(self): self.stop(self.driver)
