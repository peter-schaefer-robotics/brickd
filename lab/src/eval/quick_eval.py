"""Shortened final-eval settings for short training runs (a ~2 h run gets a few minutes of eval).

Read from <V2_ROOT>/.eval_quick if present (so a live run can be switched without touching its running bash launcher),
else from the JSON env var SO101_EVAL_QUICK. Empty dict = full eval. Keys (all optional):
  candidates      closed-loop checkpoints (prod_eval)            per_case   one-brick scenes per use case
  multi           3-brick scenes                                 videos     closed-loop videos of the best
  offline_frames  frames per checkpoint for offline action error pick_n     seeds per pick probe
  skip_base       skip pick/sensitivity probes of the base model skip_full_servo  skip the old full_dr servo pick probe
  skip_sens       skip the wrist sensitivity probe (~15 min per model on A100)
"""
import json, os
from pathlib import Path


def settings() -> dict:
    # The live file wins over the launch-time env, so a running job's evals can still be changed.
    f = Path(os.environ['V2_ROOT']) / '.eval_quick' if os.environ.get('V2_ROOT') else None
    raw = f.read_text() if f is not None and f.exists() else os.environ.get('SO101_EVAL_QUICK')
    try: return json.loads(raw) if raw else {}
    except ValueError: return {}


def subset_scenes(scenes: list, per_case: int, multi: int) -> list:
    """Keep the first `per_case` one-brick scenes of each case and the first `multi` multi-brick scenes, in order."""
    seen, out = {}, []
    for scene in scenes:
        key = scene[2] if scene[1] == 1 else 'multi'
        if seen.get(key, 0) < (per_case if key != 'multi' else multi):
            seen[key] = seen.get(key, 0) + 1; out.append(scene)
    return out


def skip_probe(checkpoint: str, servo_full: bool = False, sens: bool = False) -> str | None:
    """Reason to skip a pick/sensitivity probe under the quick settings, else None."""
    q = settings()
    if q.get('skip_base') and 'base_ckpt' in str(checkpoint): return 'quick eval: base model skipped'
    if servo_full and q.get('skip_full_servo'): return 'quick eval: full_dr servo profile skipped'
    if sens and q.get('skip_sens'): return 'quick eval: wrist sensitivity probe skipped'
    return None
