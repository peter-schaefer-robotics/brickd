"""Independent 50 Hz command gate. Software only; hardware e-stop remains mandatory."""
import threading
import time
import numpy as np
from src.common import vec,config

class SafetyFault(RuntimeError):
    """Latched physical safety fault requiring explicit operator recovery."""
class Watchdog:
    def __init__(self,robot,limits,fk, cfg=None,hz=50):
        self.robot=robot; self.limits=np.asarray(limits); self.fk=fk; self.cfg=cfg or config(); self.hz=hz; self.lock=threading.Lock(); self.stop_event=threading.Event(); self.queue=[]; self.fault=None; self.stalls=0; self.expect_grasp=False; self.thread=None; self.latest=None; self.contact_net=None; self.interrupt_listeners=[]; self.last_sent=None
    def submit(self,chunk,expect_grasp=False):
        a=np.asarray(chunk,dtype=float)
        if a.ndim!=2 or a.shape[1]!=6 or not len(a) or not np.isfinite(a).all(): raise ValueError('invalid action chunk')
        with self.lock:
            if self.fault: raise SafetyFault(self.fault)
            self.queue=list(a); self.expect_grasp=expect_grasp
    def add_interrupt_listener(self,callback):
        self.interrupt_listeners.append(callback)
    def cancel_pending(self,notify=True):
        """Cancel an obsolete chunk without clearing an existing safety fault."""
        with self.lock: self.queue.clear()
        if notify:
            for callback in tuple(self.interrupt_listeners): callback()
    def interrupt(self,reason):
        with self.lock: self.queue.clear(); self.fault=reason
        try:
            for callback in tuple(self.interrupt_listeners): callback()
        finally:self.robot.emergency_stop()
    def clear(self):
        with self.lock: self.fault=None; self.stalls=0; self.expect_grasp=False; self.queue.clear()
    def step(self,obs,target=None,expect_grasp=False):
        c=self.cfg; s=c['safety']; q=vec(obs.state[:6]); bounds=np.asarray(c['workspace']); now=time.monotonic()
        if now-obs.timestamp>s['max_observation_age']: raise SafetyFault('stale telemetry')
        if not np.all(np.isfinite(obs.xyz)) or np.any(obs.xyz<bounds[0]) or np.any(obs.xyz>bounds[1]): raise SafetyFault('current TCP outside workspace')
        state=vec(obs.state,18); err=state[6:12]; load=state[12:18]; excessive=np.any(abs(err[:5])>s['tracking_error']) or np.any(abs(load[:5])>s['load_residual']); self.stalls=self.stalls+1 if excessive else 0
        if self.stalls>=s['stall_ticks']: raise SafetyFault('sustained tracking/load residual')
        if expect_grasp and q[-1]<=s['empty_closed']: raise SafetyFault('empty grasp')
        if self.contact_net is not None:
            label=self.contact_net.update(state,obs.timestamp)
            if label=='COLLISION_STALL' or (expect_grasp and label in ('SLIP','EMPTY_GRASP')): raise SafetyFault('learned contact detector: '+label)
        if target is None: return None
        delta=c['robot']['max_relative_target']; cmd=np.clip(q+np.clip(vec(target)-q,-delta,delta),*self.limits.T); xyz=vec(self.fk(cmd),3)
        if np.any(xyz<bounds[0]) or np.any(xyz>bounds[1]): raise SafetyFault('predicted TCP outside workspace')
        return cmd
    def _loop(self):
        deadline=time.monotonic()
        while not self.stop_event.is_set():
            try:
                obs=self.robot.get_observation(); self.latest=obs
                with self.lock:
                    target=self.queue[0] if self.queue and not self.fault else None; expect=self.expect_grasp and not self.fault
                cmd=self.step(obs,target,expect)
                if cmd is not None:
                    with self.lock:
                        if self.fault or not self.queue or self.queue[0] is not target: continue
                        self.robot.send_action(cmd);self.last_sent=cmd.copy()
                        if np.max(abs(cmd-target))<.025: self.queue.pop(0)
            except Exception as exc:
                try: self.interrupt(str(exc))
                finally: self.stop_event.set()
            deadline+=1/self.hz; self.stop_event.wait(max(0,deadline-time.monotonic()))
            if time.monotonic()-deadline>1/self.hz: deadline=time.monotonic()
    def start(self):
        if self.thread and self.thread.is_alive(): raise RuntimeError('watchdog already running')
        self.stop_event.clear(); self.thread=threading.Thread(target=self._loop,daemon=True); self.thread.start()
    def close(self):
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=2)
        self.robot.emergency_stop()
