"""Deterministic external disturbances for closed-loop evaluation; never commands robot joints."""
from dataclasses import dataclass
import numpy as np
from src.sim.hand import HAND_KINDS,EVAL_KINDS,HandActor

@dataclass
class DisturbanceSchedule:
    kind: str
    started: bool=False
    completed: bool=False
    ticks: int=0
    def ready(self,distance: float,height: float,lift: float,grasped: bool) -> bool:
        if self.started:return False
        if self.kind in ('nudge','sensor_dropout',*HAND_KINDS):return distance<.035 and .04<=height<=.10 and not grasped
        if self.kind in ('slip','external_slip','bin_shift'):return grasped and .025<=lift<=.09
        return False

class ExternalDisturbance:
    def __init__(self,env,brick: str,kind: str,destination: str='bin_good'):
        if kind not in EVAL_KINDS:raise ValueError('unknown disturbance')
        self.e=env;self.brick=brick;self.dest=destination;self.schedule=DisturbanceSchedule(kind);self.initial=env.brick_position(brick);self.origin=self.initial.copy();self.bid=env.model.body(brick).id;self.mocap=int(env.model.body_mocapid[env.model.body(destination).id]);self.bin_origin=env.data.mocap_pos[self.mocap].copy();self.shift=0.;self.actor=HandActor(env,brick,kind,env.seed_value+773) if kind in HAND_KINDS else None;self.valid=False;self.lost=False
    def tick(self) -> None:
        e=self.e;s=self.schedule;p=e.brick_position(self.brick);delta=e.xyz-p;grasped=False
        # Ground truth used exclusively to trigger a controlled external test event.
        if s.kind in ('slip','external_slip','bin_shift'):
            jaws=set()
            for c in e.data.contact[:e.data.ncon]:
                bodies=[int(e.model.geom_bodyid[g]) for g in (c.geom1,c.geom2)]
                if self.bid in bodies:jaws.update(e.jaw_bodies.get(b,e.model.body(b).name) for b in bodies if b!=self.bid)
            grasped={'gripper','moving_jaw_so101_v1'}<=jaws
        if s.ready(float(np.linalg.norm(delta[:2])),float(delta[2]),float(p[2]-self.initial[2]),grasped):s.started=True;self.origin=p.copy()
        if not s.started or s.completed:return
        s.ticks+=1
        if self.actor:
            if s.ticks==1 and not self.actor.start():s.completed=True;return
            self.actor.tick()
            if not self.actor.active:
                if s.kind=='hand_repeat' and self.actor.repetitions==1 and not self.actor.robot_contacts:
                    if self.actor.start():return
                s.completed=True; self.shift=self.actor.shift
                self.valid=not self.actor.robot_contacts and (self.actor.finished if s.kind=='hand_occlude' else self.actor.contacts>0 and (self.actor.rotation>=.15 if s.kind=='hand_rotate' else self.actor.shift>=.025)) and (s.kind!='hand_repeat' or self.actor.repetitions>=2)
            return
        if s.kind=='sensor_dropout':
            if s.ticks==1:e.sensor_dropout_until=e.frame+10
            if s.ticks>=10:s.completed=True;self.valid=True
            return
        if s.kind=='bin_shift':
            direction=e.rnd.table_rotation@np.array([1. if self.bin_origin[0]<.23 else -1.,0.,0.]);self.shift=min(1.,s.ticks/15)*.05;e.data.mocap_pos[self.mocap]=self.bin_origin+self.shift*direction
            s.completed=s.ticks>=15;self.valid=s.completed
        else:
            self.shift=float(np.linalg.norm(p[:2]-self.origin[:2]));limit=.05 if s.kind=='nudge' else .035;duration=12 if s.kind=='nudge' else 18
            self.lost |= not grasped and p[2]<self.origin[2]-.012
            if s.ticks>duration or (self.shift>=limit if s.kind=='nudge' else self.lost):
                self.close();s.completed=True;self.valid=self.shift>=.025 if s.kind=='nudge' else self.lost;return
            direction=np.array([0.,-1. if self.origin[1]>0 else 1.,0.]);e.data.xfrc_applied[self.bid,:3]=e.model.body_mass[self.bid]*(7. if s.kind=='nudge' else 18.+2*s.ticks)*direction
    def close(self) -> None:
        self.e.data.xfrc_applied[self.bid]=0.
        if self.actor:self.actor.close()
    def report(self) -> dict:
        return {'disturbance':self.schedule.kind,'disturbance_triggered':self.schedule.started,'disturbance_completed':self.schedule.completed,'disturbance_shift_m':self.shift,'disturbance_verified':self.valid,**(self.actor.report() if self.actor else {})}
