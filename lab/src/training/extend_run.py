"""Extend a resumable LeRobot run to a wall-clock budget by stretching steps and the cosine decay together.

LeRobot's cosine scheduler clamps at `decay_lr` after `num_decay_steps`, so adding steps alone would train at the
floor LR. Rewriting both totals in the checkpoint's train_config keeps one continuous schedule on resume.
All step counts in the config are LeRobot microsteps; --accumulation converts to optimizer steps.

    python -m src.training.extend_run <run>/train/checkpoints/last --cutoff <epoch> --sec-per-step 2.7 \
        --accumulation 8 --save-freq 100 [--steps-json <root>/steps.json]
"""
import argparse, json, time
from pathlib import Path


def extend(last: Path, cutoff: float, sec_per_step: float, accumulation: int, save_freq: int,
           steps_json: Path | None = None, now: float | None = None, max_extra: int = 0) -> tuple[int, int, int]:
    done = json.loads((last / 'training_state/training_step.json').read_text())['step']
    extra = int((cutoff - (time.time() if now is None else now)) / sec_per_step)
    if max_extra: extra = min(extra, max_extra)   # e.g. a target number of passes; the cutoff stays a hard cap
    extra = extra // save_freq * save_freq
    cfg_path = last / 'pretrained_model/train_config.json'
    cfg = json.loads(cfg_path.read_text())
    old = cfg['steps']
    total = max(old, done + max(extra, 0) * accumulation)
    if total > old:
        cfg['steps'] = total
        cfg['policy']['scheduler_decay_steps'] = total
        if cfg.get('scheduler'): cfg['scheduler']['num_decay_steps'] = total
        cfg_path.write_text(json.dumps(cfg, indent=4))
        if steps_json is not None and steps_json.exists():
            meta = json.loads(steps_json.read_text())
            meta.update(steps=total // accumulation, extended_from=old // accumulation)
            steps_json.write_text(json.dumps(meta))
    return done, old, total


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('last', type=Path); p.add_argument('--cutoff', type=float, required=True)
    p.add_argument('--sec-per-step', type=float, required=True); p.add_argument('--accumulation', type=int, default=1)
    p.add_argument('--save-freq', type=int, required=True); p.add_argument('--steps-json', type=Path)
    p.add_argument('--max-extra-steps', type=int, default=0, help='cap on added optimizer steps (0 = time budget only)')
    a = p.parse_args()
    done, old, total = extend(a.last, a.cutoff, a.sec_per_step, a.accumulation, a.save_freq, a.steps_json, max_extra=a.max_extra_steps)
    acc = a.accumulation
    print(f'Extend: done {done // acc} optimizer steps, total {old // acc} -> {total // acc} '
          f'({a.sec_per_step:.2f} s/step, cutoff {time.strftime("%H:%M", time.localtime(a.cutoff))})', flush=True)
