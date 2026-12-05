"""Generate the stratified Tier-1 (or Tier-2 mixed-shape) VLA benchmark dataset.

Produces verified, quality-judged LeRobot v3 demonstrations across:
  - single: single brick, randomized position/yaw + swapped bins
  - counterfactual: 6-brick scattered scenes with paired target switching across slots
  - stack: stacked bricks, accessible top brick

Writes a shared scene-level stratified train/val split to ``<root>.val_episodes.json`` so
SmolVLA, NAT VLA and Evo-1 train and validate on the exact same episodes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import numpy as np

from src.common import POLICY_STATE_DIMS, config
from src.data.generate_dataset import (
    dataset_cameras,
    decode_frame,
    make_encoder,
    make_writer,
    write_episode,
)


def bench_env_overrides(bench_cfg: dict, *, mixed_shapes: bool = False, gripper: str | None = None) -> dict:
    """Return sim_env.yaml section overrides for the benchmark."""
    sim = bench_cfg['sim']
    overrides: dict = {'gripper': {'model': gripper or sim['gripper']}}
    if not mixed_shapes:
        overrides['brick'] = {'kinds': dict(sim['brick_kinds_tier1']), 'balanced_sizes': True}
    return overrides


def _bench_rollout(args):
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher

    seed, scenario, profile, telemetry, wrist, slots, teacher_opts = args
    opts = dict(teacher_opts)
    env_opts = opts.pop('env', {})
    cfg = config()
    for section, values in env_opts.get('overrides', {}).items():
        cfg.setdefault(section, {}).update(values)
    cameras = tuple(env_opts['cameras'])
    wrist_size = env_opts.get('wrist_size')
    e = SO101Env(cfg=cfg, dr_profile=profile, telemetry_mode=telemetry, wrist_color_mode=wrist, cameras=cameras)

    def make_teacher():
        t = Teacher(e, disturbance_prob=0.0, **opts)
        t.encode = make_encoder(cameras, wrist_size)
        return t

    try:
        if scenario == 'counterfactual':
            results = []
            for slot in slots:
                obs, _ = e.reset(seed=seed, options={'task': 2, 'brick_count': 6})
                brick = next(b for b in e.rnd.bricks if e.rnd.scatter_slots[b.name] == slot)
                res = make_teacher().run(obs, task=2, brick=brick)
                res.scatter_slot = slot
                res.target_xy = brick.pos[:2].tolist()
                res.counterfactual = True
                res.bench_scenario = 'counterfactual'
                results.append(res)
            return results
        obs, _ = e.reset(seed=seed, options={'task': 2, 'scenario': scenario})
        # For stack, bricks[-1] is the top accessible brick (see Randomizer.build).
        brick = e.rnd.bricks[-1] if scenario == 'stack' else e.rnd.bricks[0]
        res = make_teacher().run(obs, task=2, brick=brick)
        res.scatter_slot = None
        res.target_xy = brick.pos[:2].tolist()
        res.counterfactual = False
        res.bench_scenario = scenario
        return [res]
    finally:
        e.close()


def stratified_scene_split(rows: list[dict], val_fraction: float) -> tuple[list[int], list[int]]:
    """Hold out whole scenes (seeds) within each scenario so validation layouts never leak."""
    if val_fraction <= 0:
        return [r['episode_index'] for r in rows], []
    by_scenario: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        by_scenario[r.get('bench_scenario', 'counterfactual')].add(int(r['seed']))
    held: set[tuple[str, int]] = set()
    for sc, seeds in sorted(by_scenario.items()):
        ordered = sorted(seeds)
        n_val = max(1, int(round(len(ordered) * val_fraction)))
        for s in ordered[-n_val:]:
            held.add((sc, s))
    train = [r['episode_index'] for r in rows if (r.get('bench_scenario', 'counterfactual'), int(r['seed'])) not in held]
    val = [r['episode_index'] for r in rows if (r.get('bench_scenario', 'counterfactual'), int(r['seed'])) in held]
    return train, val


def generate_bench(
    root: str | Path,
    *,
    bench_cfg: dict | None = None,
    single: int | None = None,
    counterfactual: int | None = None,
    stack: int | None = None,
    mixed_shapes: bool = False,
    gripper: str | None = None,
    workers: int = 4,
    seed: int | None = None,
    streaming: bool = True,
    max_localization_error_mm: float = 15.0,
) -> dict:
    from src.data.coverage import guard_dataset
    from src.data.quantiles import update_quantiles
    from src.data.quality import summary as quality_summary
    from src.data.validate_dataset import validate_frames

    bcfg = bench_cfg or config('vla_bench.yaml')
    sim = bcfg['sim']
    ds = bcfg['dataset']
    quotas = {
        'single': int(ds['scenarios']['single'] if single is None else single),
        'counterfactual': int(ds['scenarios']['counterfactual'] if counterfactual is None else counterfactual),
        'stack': int(ds['scenarios']['stack'] if stack is None else stack),
    }
    quotas = {k: v for k, v in quotas.items() if v > 0}
    if not quotas:
        raise ValueError('at least one scenario quota must be > 0')
    total_target = sum(quotas.values())
    cf_budget = quotas.get('counterfactual', 0)
    if cf_budget and cf_budget < 6:
        raise ValueError('counterfactual quota must be 0 or >= 6')

    telemetry = sim['telemetry']
    dim = POLICY_STATE_DIMS[telemetry]
    cameras, wrist_size = dataset_cameras(sim['cameras'], sim['wrist_size'])
    profile = sim['profile']
    wrist = sim['wrist_color_mode']
    base_seed = int(ds['seed'] if seed is None else seed)
    modality_aug = bool(ds.get('modality_augmentation', True))
    quality_gate = bool(ds.get('quality_gate', True))
    min_score = float(ds.get('min_quality_score', 0.0))

    overrides = bench_env_overrides(bcfg, mixed_shapes=mixed_shapes, gripper=gripper)
    teacher_opts = {
        'modality_augmentation': modality_aug and wrist == 'rgb',
        'max_localization_error_m': max_localization_error_mm / 1000.0,
        'env': {'cameras': cameras, 'wrist_size': wrist_size, 'overrides': overrides},
    }

    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = root.parent / (root.name + '_accepted.jsonl')
    failed_path = root.parent / (root.name + '_failed.jsonl')
    weights_path = root.parent / (root.name + '_chunk_weights.jsonl')

    counts = {k: 0 for k in quotas}
    slot_counts = {i: 0 for i in range(6)}
    planned_slots = {i: 0 for i in range(6)}
    accepted_rows: list[dict] = []

    writer = make_writer(root, ds['repo_id'], dim, streaming=streaming, cameras=cameras, wrist_size=wrist_size)
    max_attempts = total_target * int(ds.get('max_attempts_per_episode', 25))
    attempt = 0
    scenario_order = [k for k in ('counterfactual', 'single', 'stack') if k in quotas]

    try:
        with (
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool,
            failed_path.open('w') as bad,
            manifest_path.open('w') as good,
            weights_path.open('w') as wf,
        ):
            inflight: deque = deque()
            window = max(2 * workers, workers + 1)

            while True:
                while len(inflight) < window and attempt < max_attempts and sum(counts.values()) < total_target:
                    pending = [sc for sc in scenario_order if counts[sc] < quotas[sc]]
                    if not pending:
                        break
                    sc = pending[attempt % len(pending)]
                    if sc == 'counterfactual':
                        open_slots = [k for k, n in slot_counts.items() if n < cf_budget // 6 + (k < cf_budget % 6)]
                        if not open_slots:
                            break
                        slots = tuple(sorted(open_slots, key=lambda k: (slot_counts[k] + planned_slots[k], (k - attempt) % 6))[:3])
                        for k in slots:
                            planned_slots[k] += 1
                    else:
                        slots = ()
                    args = (base_seed + attempt, sc, profile, telemetry, wrist, slots, teacher_opts)
                    inflight.append((args, pool.submit(_bench_rollout, args)))
                    attempt += 1

                if not inflight:
                    break

                args, fut = inflight.popleft()
                results = fut.result()
                if args[1] == 'counterfactual':
                    for k in args[5]:
                        planned_slots[k] -= 1

                for seg, res in enumerate(results):
                    sc = getattr(res, 'bench_scenario', args[1])
                    gt_xy = getattr(res, 'target_xy', None)
                    loc_err_mm = getattr(res, 'localization_error_mm', None)
                    item = {
                        'seed': res.seed,
                        'task': res.task,
                        'skill': res.skill,
                        'bench_scenario': sc,
                        'target': res.target,
                        'target_brick_id': res.target,
                        'target_bin_id': res.destination,
                        'remaining': res.remaining,
                        'segment_index': seg,
                        'reason': res.reason,
                        'frames': len(res.frames),
                        'scatter_slot': getattr(res, 'scatter_slot', None),
                        'target_xy': gt_xy,
                        'gt_target_xy': gt_xy,
                        'localization_error_mm': loc_err_mm,
                        'counterfactual': getattr(res, 'counterfactual', False),
                        'grasp_yaw': res.grasp_yaw,
                        'state_yaw': res.state_yaw,
                        'yaw_flip': res.yaw_flip,
                    }
                    if res.quality is not None:
                        item.update(quality_summary(res.quality))

                    if not res.success:
                        bad.write(json.dumps(item) + '\n')
                        bad.flush()
                        continue
                    if counts[sc] >= quotas[sc]:
                        continue
                    if res.quality is not None and quality_gate and (res.quality['rejected'] or res.quality['score'] < min_score):
                        reason = 'quality gate: ' + ('; '.join(res.quality['reject_reasons']) or f"score {res.quality['score']:.1f}<{min_score:g}")
                        bad.write(json.dumps({**item, 'reason': reason}) + '\n')
                        bad.flush()
                        continue
                    try:
                        validate_frames(res.frames, dim, config()['height'], config()['width'], wrist, cameras=cameras, wrist_size=wrist_size)
                    except ValueError as exc:
                        bad.write(json.dumps({**item, 'reason': str(exc)}) + '\n')
                        bad.flush()
                        continue

                    state_xy = decode_frame(res.frames[0])['observation.state'][-7:-5]
                    if loc_err_mm is not None and loc_err_mm > max_localization_error_mm:
                        bad.write(json.dumps({**item, 'reason': f'localization error {loc_err_mm:.1f}mm exceeds gate'}) + '\n')
                        bad.flush()
                        continue
                    if gt_xy is not None:
                        state_err_mm = float(np.linalg.norm(np.asarray(gt_xy) - state_xy) * 1000.0)
                        jitter_margin = 12.0 if (modality_aug and wrist == 'rgb') else 0.0
                        if state_err_mm > max_localization_error_mm + jitter_margin:
                            bad.write(json.dumps({**item, 'reason': f'state target_xy error {state_err_mm:.1f}mm exceeds gate'}) + '\n')
                            bad.flush()
                            continue

                    if sc == 'counterfactual':
                        slot = res.scatter_slot
                        cap = cf_budget // 6 + (slot < cf_budget % 6)
                        if slot_counts[slot] >= cap:
                            continue
                        item['target_xy'] = state_xy.tolist()
                        slot_counts[slot] += 1

                    ep_idx = len(accepted_rows)
                    from src.eval.vla_bench_eval import bench_prompt
                    prompt_override = bench_prompt(res.destination or 'bin_good')
                    for frame in res.frames:
                        frame['task'] = prompt_override
                    write_episode(writer, res.frames)
                    counts[sc] += 1
                    item['episode_index'] = ep_idx
                    accepted_rows.append(item)
                    if res.quality is not None:
                        wf.write(json.dumps({'episode_index': ep_idx, 'weights': res.quality['chunk_weights'][:len(res.frames)]}) + '\n')
                        wf.flush()
                    good.write(json.dumps(item) + '\n')
                    good.flush()
                    print(f'accepted {ep_idx + 1}/{total_target} {counts}', flush=True)

                if sum(counts.values()) >= total_target:
                    for _, pending_fut in inflight:
                        pending_fut.cancel()
                    break
    finally:
        writer.finalize()

    if sum(counts.values()) < total_target:
        raise RuntimeError(f'only collected {counts} of {quotas}; inspect {failed_path}')

    guard_dataset(root)
    update_quantiles(root)

    train_eps, val_eps = stratified_scene_split(accepted_rows, float(ds.get('val_fraction', 0.05)))
    split_path = root.parent / (root.name + '.val_episodes.json')
    split_path.write_text(json.dumps({'train': train_eps, 'val': val_eps, 'counts': counts, 'mixed_shapes': mixed_shapes}, indent=2))
    return {'counts': counts, 'train': len(train_eps), 'val': len(val_eps), 'split_path': str(split_path)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True)
    p.add_argument('--config', default='vla_bench.yaml')
    p.add_argument('--single', type=int)
    p.add_argument('--counterfactual', type=int)
    p.add_argument('--stack', type=int)
    p.add_argument('--no-stack', action='store_true', help='omit stacked-brick episodes from Tier 1')
    p.add_argument('--mixed-shapes', action='store_true', help='Tier 2: enable full duplo.py shape mix')
    p.add_argument('--gripper', choices=['rigid', 'flex'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int)
    p.add_argument('--no-streaming', action='store_true')
    a = p.parse_args()
    report = generate_bench(
        a.root,
        bench_cfg=config(a.config),
        single=a.single,
        counterfactual=a.counterfactual,
        stack=0 if a.no_stack else a.stack,
        mixed_shapes=a.mixed_shapes,
        gripper=a.gripper,
        workers=a.workers,
        seed=a.seed,
        streaming=not a.no_streaming,
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
