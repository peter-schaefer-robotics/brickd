"""Wall-clock GPU-minute training wrapper for the 3-way VLA benchmark (SmolVLA, NAT VLA, Evo-1).

Trains each model on the exact same dataset and scene-level train split, snapshotting
checkpoints at configured GPU-minute budgets (default: 15, 30, 60 min) and recording
exact (gpu_minutes, step, loss, stage) metadata in ``<output>/train_meta.json``.

For Evo-1, runs a progress-gated two-stage schedule (Stage 1: frozen InternVL3 backbone;
Stage 2: unfrozen joint fine-tuning once Stage-1 loss plateaus or hits its time cap).

    python -m src.training.train_vla_bench --model smolvla --root BENCH_DATA \
        --split BENCH_DATA.val_episodes.json --output RUNS/smolvla --budgets 15 30 60
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time

from src.common import CAMERAS, config
from src.training.train_smolvla import COLOR_TRANSFORMS, default_workers

STEP_LOSS_RE = re.compile(r'step[:=\s]+(\d+).*?loss[:=\s]+([0-9]*\.?[0-9]+(?:e[-+]?\d+)?)', re.IGNORECASE)


def _fmt(v) -> str:
    return json.dumps(v, separators=(',', ':')) if isinstance(v, (dict, list, bool)) else str(v)


def _latest_checkpoint(output_dir: Path) -> Path | None:
    ck_root = output_dir / 'checkpoints'
    if not ck_root.is_dir():
        return None
    last = ck_root / 'last' / 'pretrained_model'
    if last.is_dir() and any(last.glob('*.safetensors')):
        return last
    numbered = sorted(
        (p / 'pretrained_model' for p in ck_root.iterdir() if p.is_dir() and p.name.isdigit() and (p / 'pretrained_model').is_dir()),
        key=lambda p: int(p.parent.name),
    )
    return numbered[-1] if numbered else None


def build_command(
    model: str,
    root: str | Path,
    output: str | Path,
    *,
    bench_cfg: dict | None = None,
    split_path: str | Path | None = None,
    device: str = 'cuda',
    stage: int = 1,
    save_freq: int = 250,
    resume_config: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
    tiny: bool = False,
) -> list[str]:
    """Build the lerobot-train CLI command for smolvla, nat_vla, or evo1."""
    bcfg = bench_cfg or config('vla_bench.yaml')
    if model not in bcfg['models']:
        raise ValueError(f'unknown benchmark model {model!r}; expected one of {list(bcfg["models"])}')

    if resume_config is not None:
        return ['lerobot-train', f'--config_path={Path(resume_config).resolve()}', '--resume=true']

    mcfg = bcfg['models'][model]
    ds_cfg = bcfg['dataset']
    root_p = Path(root).resolve()
    out_p = Path(output).resolve()

    info = json.loads((root_p / 'meta/info.json').read_text())
    features = info['features']
    state_dim = features['observation.state']['shape'][0]

    train_episodes = None
    if split_path is not None and Path(split_path).is_file():
        train_episodes = sorted(int(e) for e in json.loads(Path(split_path).read_text())['train'])

    opts: dict = {
        'dataset.root': str(root_p),
        'dataset.repo_id': ds_cfg['repo_id'],
        'dataset.video_backend': 'pyav',
        'output_dir': str(out_p),
        'policy.device': device,
        'policy.push_to_hub': False,
        'batch_size': 1 if tiny else int(mcfg['batch_size']),
        'steps': 1 if tiny else int(mcfg['max_steps']),
        'save_freq': 1 if tiny else int(save_freq),
        'log_freq': 1 if tiny else 50,
        'num_workers': 0 if tiny else max(4, default_workers()),
        'policy.n_action_steps': int(mcfg['n_action_steps']),
        'policy.chunk_size': int(mcfg['chunk_size']),
        'policy.use_amp': device == 'cuda',
    }
    if train_episodes is not None:
        opts['dataset.episodes'] = train_episodes
    if mcfg.get('use_color_aug', True) and not tiny:
        opts['dataset.image_transforms.enable'] = True
        opts['dataset.image_transforms.max_num_transforms'] = 2
        opts['dataset.image_transforms.tfs'] = COLOR_TRANSFORMS

    if model == 'smolvla':
        keys = {
            f'observation.images.{k}': f'observation.images.camera{i + 1}'
            for i, k in enumerate(CAMERAS)
            if f'observation.images.{k}' in features
        }
        ins = {'observation.state': {'type': 'STATE', 'shape': [state_dim]}}
        for k, v in keys.items():
            c, h, w = features[k]['shape']
            ins[v] = {'type': 'VISUAL', 'shape': [c, h, w]}
        opts.update({
            'policy.path': str(init_checkpoint or mcfg['pretrained_path']),
            'policy.max_state_dim': int(mcfg['max_state_dim']),
            'policy.max_action_dim': int(mcfg['max_action_dim']),
            'policy.train_expert_only': bool(mcfg['train_expert_only']),
            'policy.train_state_proj': bool(mcfg['train_state_proj']),
            'policy.input_features': ins,
            'rename_map': keys,
            'policy.scheduler_decay_steps': opts['steps'],
            'policy.scheduler_warmup_steps': min(500, max(20, opts['steps'] // 20)),
        })
    elif model == 'nat_vla':
        opts.update({
            'policy.type': 'nat_vla',
            'policy.setup': mcfg['setup'],
            'policy.control_mode': mcfg['control_mode'],
        })
        if init_checkpoint is not None:
            opts['policy.pretrained_path'] = str(init_checkpoint)
    elif model == 'evo1':
        st_cfg = mcfg['stage1'] if stage == 1 else mcfg['stage2']
        opts.update({
            'policy.type': 'evo1',
            'policy.vlm_model_name': mcfg['vlm_model_name'],
            'policy.training_stage': 'stage1' if stage == 1 else 'stage2',
            'policy.max_state_dim': max(32, state_dim),
            'policy.max_action_dim': 24,
            'policy.optimizer_lr': float(st_cfg['lr']),
        })
        if init_checkpoint is not None:
            opts['policy.pretrained_path'] = str(init_checkpoint)

    return ['lerobot-train', *[f'--{k}={_fmt(v)}' for k, v in opts.items()]]


def _run_timed_segment(
    cmd: list[str],
    env: dict[str, str],
    *,
    max_seconds: float,
    log_file: Path,
    plateau_cfg: dict | None = None,
) -> dict:
    """Run a lerobot-train subprocess until max_seconds or optional loss plateau, then stop cleanly."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    last_step = 0
    last_loss: float | None = None
    best_loss: float | None = None
    stale_count = 0
    stop_reason = 'completed'

    with log_file.open('a') as lf:
        lf.write(f'\n$ {shlex.join(cmd)}\n')
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                print(line, end='', flush=True)
                m = STEP_LOSS_RE.search(line)
                if m:
                    last_step = int(m.group(1))
                    last_loss = float(m.group(2))
                    if plateau_cfg is not None:
                        elapsed_min = (time.monotonic() - t0) / 60.0
                        if best_loss is None or (best_loss - last_loss) / max(best_loss, 1e-8) > float(plateau_cfg['plateau_rel_tol']):
                            best_loss = last_loss
                            stale_count = 0
                        elif elapsed_min >= float(plateau_cfg['min_minutes']):
                            stale_count += 1
                            if stale_count >= int(plateau_cfg['plateau_patience']):
                                stop_reason = 'plateau'
                                os.killpg(proc.pid, signal.SIGINT)
                                break
                if (time.monotonic() - t0) >= max_seconds:
                    stop_reason = 'budget'
                    os.killpg(proc.pid, signal.SIGINT)
                    break
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    return {
        'elapsed_min': (time.monotonic() - t0) / 60.0,
        'step': last_step,
        'last_loss': last_loss,
        'stop_reason': stop_reason,
    }


def _snapshot_checkpoint(src: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def train_model(
    model: str,
    root: str | Path,
    output: str | Path,
    *,
    split_path: str | Path | None = None,
    bench_cfg: dict | None = None,
    budgets_min: list[float] | None = None,
    device: str = 'cuda',
    save_freq: int = 250,
    tiny: bool = False,
    dry_run: bool = False,
) -> dict:
    bcfg = bench_cfg or config('vla_bench.yaml')
    budgets = sorted(float(b) for b in (budgets_min or bcfg['schedule']['checkpoints_min']))
    out_dir = Path(output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if device == 'cuda' and bcfg['schedule'].get('precision', 'bf16') == 'bf16':
        env['ACCELERATE_MIXED_PRECISION'] = 'bf16'

    if dry_run:
        cmds = {}
        if model == 'evo1':
            cmds['stage1'] = shlex.join(build_command(model, root, out_dir / 'stage1', bench_cfg=bcfg, split_path=split_path, device=device, stage=1, save_freq=save_freq, tiny=tiny))
            cmds['stage2'] = shlex.join(build_command(model, root, out_dir / 'stage2', bench_cfg=bcfg, split_path=split_path, device=device, stage=2, save_freq=save_freq, init_checkpoint=out_dir / 'stage1/checkpoints/last/pretrained_model', tiny=tiny))
        else:
            cmds['train'] = shlex.join(build_command(model, root, out_dir / 'run', bench_cfg=bcfg, split_path=split_path, device=device, save_freq=save_freq, tiny=tiny))
        print(json.dumps({'model': model, 'budgets_min': budgets, 'commands': cmds}, indent=2))
        return {'model': model, 'dry_run': True, 'commands': cmds}

    meta_path = out_dir / 'train_meta.json'
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {'model': model, 'checkpoints': []}
    total_elapsed_min = sum(c.get('segment_min', 0.0) for c in meta['checkpoints'])
    stage = 1
    evo_stage1_dir = out_dir / 'stage1'
    run_dir = evo_stage1_dir if model == 'evo1' else (out_dir / 'run')
    # Resuming after a VM loss (state restored from HF): continue Evo-1 in Stage 2 if it already got there.
    if model == 'evo1' and (_latest_checkpoint(out_dir / 'stage2') is not None
                            or any(c.get('stage') == 2 for c in meta['checkpoints'])):
        stage, run_dir = 2, out_dir / 'stage2'

    for budget in budgets:
        snap_name = f'ckpt_{int(round(budget))}m'
        snap_dir = out_dir / snap_name
        if snap_dir.is_dir() and any(snap_dir.glob('*.safetensors')):
            print(f'[{model}] skipping existing {snap_name}', flush=True)
            continue

        remaining_min = max(0.5, budget - total_elapsed_min)
        plateau_cfg = None
        if model == 'evo1' and stage == 1:
            st1 = bcfg['models']['evo1']['stage1']
            s1_cap = max(0.5, float(st1['max_minutes']) - total_elapsed_min)
            seg_min = min(remaining_min, s1_cap)
            plateau_cfg = st1
        else:
            seg_min = remaining_min

        resume_cfg = None
        last_ck = _latest_checkpoint(run_dir)
        if last_ck is not None and (last_ck / 'train_config.json').is_file():
            resume_cfg = last_ck / 'train_config.json'

        cmd = build_command(
            model,
            root,
            run_dir,
            bench_cfg=bcfg,
            split_path=split_path,
            device=device,
            stage=stage,
            save_freq=save_freq,
            resume_config=resume_cfg,
            tiny=tiny,
        )
        res = _run_timed_segment(
            cmd,
            env,
            max_seconds=60.0 if tiny else seg_min * 60.0,
            log_file=out_dir / 'train.log',
            plateau_cfg=None if tiny else plateau_cfg,
        )
        total_elapsed_min += res['elapsed_min']

        # Handle Evo-1 Stage 1 -> Stage 2 transition mid-budget if Stage 1 ended early.
        if model == 'evo1' and stage == 1 and (res['stop_reason'] == 'plateau' or total_elapsed_min >= float(bcfg['models']['evo1']['stage1']['max_minutes']) - 0.1):
            s1_ck = _latest_checkpoint(evo_stage1_dir)
            stage = 2
            run_dir = out_dir / 'stage2'
            leftover = budget - total_elapsed_min
            if leftover > 0.5 and s1_ck is not None and not tiny:
                cmd2 = build_command(
                    model,
                    root,
                    run_dir,
                    bench_cfg=bcfg,
                    split_path=split_path,
                    device=device,
                    stage=2,
                    save_freq=save_freq,
                    init_checkpoint=s1_ck,
                )
                res2 = _run_timed_segment(cmd2, env, max_seconds=leftover * 60.0, log_file=out_dir / 'train.log')
                total_elapsed_min += res2['elapsed_min']
                res = res2

        ck = _latest_checkpoint(run_dir) or _latest_checkpoint(evo_stage1_dir)
        if ck is None:
            raise RuntimeError(f'No checkpoint saved for {model} at {budget}m; inspect {out_dir / "train.log"}')
        _snapshot_checkpoint(ck, snap_dir)
        meta['checkpoints'].append({
            'name': snap_name,
            'budget_min': budget,
            'gpu_minutes': round(total_elapsed_min, 2),
            'segment_min': round(res['elapsed_min'], 2),
            'step': res['step'],
            'last_loss': res['last_loss'],
            'stage': stage if model == 'evo1' else 1,
            'checkpoint': str(snap_dir),
        })
        meta_path.write_text(json.dumps(meta, indent=2))
        if tiny:
            break

    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=['smolvla', 'nat_vla', 'evo1'])
    p.add_argument('--root', required=True)
    p.add_argument('--split', help='<root>.val_episodes.json')
    p.add_argument('--output', required=True)
    p.add_argument('--config', default='vla_bench.yaml')
    p.add_argument('--budgets', type=float, nargs='+', help='GPU-minute checkpoints, e.g. 15 30 60')
    p.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    p.add_argument('--save-freq', type=int, default=250)
    p.add_argument('--tiny', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()

    train_model(
        a.model,
        a.root,
        a.output,
        split_path=a.split,
        bench_cfg=config(a.config),
        budgets_min=a.budgets,
        device=a.device,
        save_freq=a.save_freq,
        tiny=a.tiny,
        dry_run=a.dry_run,
    )


if __name__ == '__main__':
    main()
