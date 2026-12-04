"""Bounded phase-aware flow integration and action commitment."""
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class Budget:
    flow_steps: int
    horizon: int

def choose_budget(distance: float,load: np.ndarray,phase: str,load_threshold: float=.15) -> Budget:
    if not np.isfinite(distance) or not np.isfinite(load).all():raise ValueError('invalid physical feedback')
    if phase in ('SINGULATE','RECOVER') or np.max(np.abs(load))>load_threshold:return Budget(10,3)
    if distance<=.03:return Budget(5,3)
    if distance<=.08:return Budget(3,6)
    return Budget(1,18)
