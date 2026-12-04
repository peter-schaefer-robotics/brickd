"""One in-flight inference with generation fencing and bounded RTC overlap."""
from concurrent.futures import ThreadPoolExecutor, Future
from threading import RLock
import numpy as np

def blend_prefix(new: np.ndarray, committed: np.ndarray) -> np.ndarray:
    out=np.asarray(new,dtype=np.float32).copy(); old=np.asarray(committed,dtype=np.float32); n=min(len(old),len(out))
    if n:
        w=(1+np.cos(np.linspace(0,np.pi,n+1)[:-1]))[:,None]/2
        out[:n]=w*old[:n]+(1-w)*out[:n]
    return out

class AsyncRunner:
    def __init__(self, policy, watchdog=None):
        self.policy=policy; self.guard=watchdog; self.pool=ThreadPoolExecutor(max_workers=1); self.lock=RLock(); self.generation=0; self.pending: Future|None=None; self.ticket=0; self.retired=None
        self.listener=lambda:self.flush(cancel_guard=False)
        if self.guard:self.guard.add_interrupt_listener(self.listener)
    def submit(self, obs: dict, prompt: str, **kwargs) -> bool:
        with self.lock:
            if self.pending is not None or (self.retired is not None and not self.retired.done()) or (self.guard and self.guard.fault): return False
            # Snapshot camera arrays, not references to mutable capture buffers.
            snapshot={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in obs.items()}; self.ticket=self.generation
            self.pending=self.pool.submit(self.policy.chunk,snapshot,prompt,**kwargs); return True
    def poll(self, committed: np.ndarray, elapsed: int=0) -> np.ndarray|None:
        with self.lock:
            if self.guard and self.guard.fault: self.flush(); return None
            f=self.pending
            if f is None or not f.done(): return None
            self.pending=None
            if self.ticket!=self.generation: return None
            result=f.result()[elapsed:]
            return blend_prefix(result,committed) if len(result) else None
    def flush(self,cancel_guard: bool=True) -> None:
        with self.lock:
            self.generation+=1
            if self.pending is not None:
                self.pending.cancel(); self.retired=self.pending; self.pending=None
            if self.guard and cancel_guard: self.guard.cancel_pending(notify=False)
    def drain(self) -> None:
        if self.retired is not None:
            if not self.retired.cancelled():self.retired.result()
            self.retired=None
    def close(self) -> None:
        self.flush(); self.pool.shutdown(wait=True,cancel_futures=True)
        if self.guard and self.listener in self.guard.interrupt_listeners:self.guard.interrupt_listeners.remove(self.listener)
