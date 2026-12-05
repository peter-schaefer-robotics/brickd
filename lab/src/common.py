"""Shared units: metres, radians, seconds, RGB uint8, optical depth metres."""
import os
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
# VLA prompts: one fixed wording per mode. The destination is only ever
# "the blue-circled bin"; good/reject is decided by the controller, never by the VLA.
PROMPT_PICK = 'pick up the brick at the green crosshair'
PROMPT_PLACE = 'place the held brick in the blue-circled bin'
PROMPT_COMBINED = 'pick up the brick at the green crosshair and place it in the blue-circled bin'
VLA_PROMPTS = (PROMPT_PICK, PROMPT_PLACE, PROMPT_COMBINED)
STATE_DIMS = {'joints_only':6,'joints_plus_tracking_error':12,'full_smoothed_force':18}
POLICY_STATE_DIMS = {k:v+7 for k,v in STATE_DIMS.items()}
BIN_IDS = ('bin_good','bin_reject','bin_structural')
def destination_for(brick,bins):
    return 'bin_structural' if brick.fused and 'bin_structural' in bins else ('bin_reject' if brick.defective else 'bin_good')
def config(name='sim_env.yaml') -> dict:
    with (ROOT/'configs'/name).open() as f: cfg=yaml.safe_load(f)
    # SO101_PLACEMENT=slots|uniform overrides brick.placement (tests pinned to the legacy slot layout use it).
    if name=='sim_env.yaml' and os.environ.get('SO101_PLACEMENT'):
        cfg['brick']['placement']=os.environ['SO101_PLACEMENT']
        if cfg['brick']['placement']=='slots':
            # Full legacy scene: fixed bins, no prefilled bins or invisible spots, destinations by brick semantics.
            cfg['bins'].update(placement='fixed',prefill_probability=0.,invisible_probability=0.); cfg['teacher']['random_destination']=False
    return cfg
def vec(x, n=6) -> np.ndarray:
    a=np.asarray(x,dtype=np.float32)
    if a.shape!=(n,) or not np.isfinite(a).all(): raise ValueError(f'expected finite ({n},), got {a.shape}')
    return a

def target_prompt(task: int, target: str, candidates: dict[str, np.ndarray]) -> str:
    """Use visible spatial ordering, not simulator instance IDs, in policy language.

    Top camera image x increases with world x; image y decreases with world y.
    Quantize columns to 25 mm and break ties top-to-bottom.
    """
    base=TASKS[task]
    if task==0 or len(candidates)<=1: return base
    if target not in candidates: raise ValueError('target not among exposed bricks')
    order=sorted(candidates,key=lambda k:(round(float(candidates[k][0])/.025),-float(candidates[k][1]),float(candidates[k][0]),k)); rank=order.index(target)+1
    direction='left to right in the overhead image'
    return f'{base}; select brick {rank} of {len(order)} among exposed unsorted bricks, ordered {direction}'

VLA_PROMPT_SKILL = {PROMPT_COMBINED: 2, PROMPT_PICK: 4, PROMPT_PLACE: 4}

def task_index(prompt: str) -> int:
    if prompt in VLA_PROMPT_SKILL: return VLA_PROMPT_SKILL[prompt]
    for i,base in enumerate(TASKS):
        if prompt==base or prompt.startswith(base+'; select brick '): return i
    raise ValueError(f'unknown skill prompt: {prompt}')
