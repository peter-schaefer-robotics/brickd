"""Shared units: metres, radians, seconds, RGB uint8, optical depth metres."""
from pathlib import Path
import yaml
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
JOINTS = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
CAMERAS = ('top','wrist','inspect')
TASKS = ('sweep over the workspace to inspect all bricks', 'separate the clustered bricks',
         'pick up the target brick and place it in the good bin',
         'pick up the defective brick and place it in the reject bin',
         'pick up the brick, rotate wrist for inspection, and place in the appropriate bin')
STATE_DIMS = {'joints_only':6,'joints_plus_tracking_error':12,'full_smoothed_force':18}
POLICY_STATE_DIMS = {k:v+7 for k,v in STATE_DIMS.items()}
BIN_IDS = ('bin_good','bin_reject','bin_structural')
def destination_for(brick,bins):
    return 'bin_structural' if brick.fused and 'bin_structural' in bins else ('bin_reject' if brick.defective else 'bin_good')
def config(name='sim_env.yaml') -> dict:
    with (ROOT/'configs'/name).open() as f: return yaml.safe_load(f)
def vec(x, n=6) -> np.ndarray:
    a=np.asarray(x,dtype=np.float32)
    if a.shape!=(n,) or not np.isfinite(a).all(): raise ValueError(f'expected finite ({n},), got {a.shape}')
    return a

def target_prompt(task: int, target: str, candidates: dict[str, np.ndarray]) -> str:
    """Use visible spatial ordering, not simulator instance IDs, in policy language.

    Top camera image x increases with world x; image y decreases with world y.
    Break ties by choosing the axis with greatest separation from the other targets.
    """
    base=TASKS[task]
    if task==0 or len(candidates)<=1: return base
    if target not in candidates: raise ValueError('target not among exposed bricks')
    p=np.asarray(candidates[target]); others=[np.asarray(v) for k,v in candidates.items() if k!=target]
    gaps=[min(abs(p[a]-q[a]) for q in others) for a in range(3)]
    axis=int(np.argmax(gaps)); order=sorted(candidates,key=lambda k:(float(candidates[k][axis]),float(candidates[k][(axis+1)%3]),k),reverse=axis in (1,2)); rank=order.index(target)+1
    direction=('left to right in the overhead image','top to bottom in the overhead image','highest to lowest above the table')[axis]
    return f'{base}; select brick {rank} of {len(order)} among exposed unsorted bricks, ordered {direction}'

def task_index(prompt: str) -> int:
    for i,base in enumerate(TASKS):
        if prompt==base or prompt.startswith(base+'; select brick '): return i
    raise ValueError(f'unknown skill prompt: {prompt}')
