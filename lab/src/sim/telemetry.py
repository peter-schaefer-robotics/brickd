"""EMA of measured generalized actuator torque minus zero-velocity qfrc_bias.

Tracking error is commanded target minus measured joint position, not velocity.
The 6+6 residual channels receive fixed drift, white noise and causal frame delay;
raw joint positions remain current. The policy adds target coordinates separately.
"""
from collections import deque
import numpy as np
from src.common import vec, STATE_DIMS
class Telemetry:
    def __init__(self, alpha=.2, delay=0, noise=0., drift=0., rng=None):
        self.alpha=alpha; self.delay=delay; self.noise=noise
        self.rng=np.random.default_rng() if rng is None else rng
        self.offset=self.rng.normal(0,drift,12); self.queue=deque(maxlen=delay+1); self.ema=None
    def update(self, actual, target, torque, gravity, mode='full_smoothed_force'):
        actual,target,torque,gravity=map(vec,(actual,target,torque,gravity))
        self.ema=torque.copy() if self.ema is None else self.alpha*torque+(1-self.alpha)*self.ema
        extra=np.r_[target-actual,self.ema-gravity]+self.offset+self.rng.normal(0,self.noise,12)
        self.queue.append(extra)
        return np.r_[actual,self.queue[0]][:STATE_DIMS[mode]].astype(np.float32)
