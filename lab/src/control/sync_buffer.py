"""Timestamp interpolation in a common monotonic clock domain, without extrapolation."""
from collections import deque
from threading import RLock
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Sample:
    timestamp: float
    q: np.ndarray
    load: np.ndarray

class SensorRing:
    def __init__(self,capacity: int=256,lag_s: float=.05,max_gap_s: float=.04):
        if capacity<2 or lag_s<0 or max_gap_s<=0:raise ValueError('invalid sync settings')
        self.samples: deque[Sample]=deque(maxlen=capacity);self.lock=RLock();self.lag=lag_s;self.max_gap=max_gap_s
    def push(self,timestamp: float,q: np.ndarray,load: np.ndarray) -> None:
        q=np.asarray(q,dtype=float);load=np.asarray(load,dtype=float)
        if q.shape!=(6,) or load.shape!=(6,) or not np.isfinite(np.r_[timestamp,q,load]).all():raise ValueError('invalid telemetry')
        with self.lock:
            if self.samples and timestamp<=self.samples[-1].timestamp:raise ValueError('telemetry timestamps must increase')
            self.samples.append(Sample(timestamp,q.copy(),load.copy()))
    def at(self,frame_arrival: float,*,capture_timestamp: bool=False) -> Sample:
        t=frame_arrival if capture_timestamp else frame_arrival-self.lag
        with self.lock:items=tuple(self.samples)
        if not items or t<items[0].timestamp or t>items[-1].timestamp:raise LookupError('camera time outside telemetry history')
        i=int(np.searchsorted([s.timestamp for s in items],t));b=items[i]
        if b.timestamp==t:return Sample(t,b.q.copy(),b.load.copy())
        a=items[i-1];dt=b.timestamp-a.timestamp
        if dt>self.max_gap:raise LookupError('telemetry gap too large')
        w=(t-a.timestamp)/dt;return Sample(t,(1-w)*a.q+w*b.q,(1-w)*a.load+w*b.load)
