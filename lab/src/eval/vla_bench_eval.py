"""Unified 30-seed closed-loop VLA benchmark evaluator + inference latency/VRAM bench.

Evaluates SmolVLA, NAT VLA, Evo-1 (or the classical-IK oracle when --checkpoint is omitted)
on identical seeded episodes across single-brick, counterfactual multi-brick, and stacked-brick
scenarios using oracle target identification while preserving the exact PolicyConditioning
input representation.

    python -m src.eval.vla_bench_eval --checkpoint RUN/ckpt_30m --device cuda \
        --output reports/eval_smolvla_30m.json --video-dir reports/videos/smolvla_30m
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from src.common import config
from src.data.generate_bench_dataset import bench_env_overrides

BENCH_PROMPTS = {
    'bin_good': 'pick up the brick at the green crosshair and place it in the blue-circled good bin',
    'bin_reject': 'pick up the brick at the green crosshair and place it in the red-circled reject bin',
    'bin_structural': 'pick up the brick at the green crosshair and place it in the orange-circled bin',
}


def bench_prompt(bin_id: str = 'bin_good') -> str:
    return BENCH_PROMPTS.get(bin_id, BENCH_PROMPTS['bin_good'])


def build_oracle_graph(env) -> dict:
    """Build a SceneGraph-compatible dict directly from MuJoCo ground-truth poses."""
    from scipy.spatial.transform import Rotation
    from src.perception.scene_graph import yaw_symmetry
    from src.sim.duplo import ORIENTED

    nodes = {}
    for idx, b in enumerate(env.rnd.bricks):
        pos = env.brick_position(b.name)
        R = env.data.body(b.name).xmat.reshape(3, 3)
        yaw = float(Rotation.from_matrix(R).as_euler('xyz')[2])
        sym = 2 if b.kind in ORIENTED else yaw_symmetry(b.size)
        in_bin = any(env.in_bin(b.name, bid) for bid in env.rnd.bins)
        nodes[f'b{idx}'] = {
            'source_id': b.name,
            'pos_3d': pos.copy(),
            'size_3d': np.asarray(b.size, float).copy(),
            'yaw': yaw,
            'symmetry': sym,
            'missed': 0,
            'in_bin': in_bin,
        }
    bins = {}
    for bid in env.rnd.bins:
        spec = env.rnd.bin_specs[bid]
        bpos = env.bin_position(bid)
        bins[bid] = {
            'pos_3d': bpos.copy(),
            'rim_z': float(bpos[2] + spec['rim']),
            'kind': spec['kind'],
        }
    return {'nodes': nodes, 'bins': bins, 'edges': [], 'gripper_xyz': env.xyz.copy()}


def extract_bench_metrics(
    trace,
    *,
    approach_radius_mm: float = 35.0,
    lift_height_mm: float = 25.0,
    collision_robot_force_n: float = 5.0,
    collision_jaw_table_force_n: float = 8.0,
    wrong_placed: bool = False,
) -> dict:
    """Compute closed-loop manipulation progress & safety metrics from a quality.Trace."""
    if trace is None or not len(trace.tcp) or trace.target_pos is None:
        return {
            'min_tcp_to_target_mm': None,
            'approached': False,
            'grasped_and_lifted': False,
            'wrong_object_grasp': bool(wrong_placed),
            'collision': False,
            'max_robot_force_n': 0.0,
            'max_jaw_table_force_n': 0.0,
        }

    dists_mm = np.linalg.norm(trace.tcp - trace.target_pos, axis=1) * 1000.0
    min_dist_mm = float(np.min(dists_mm))
    approached = bool(min_dist_mm <= approach_radius_mm)

    target_z0 = float(trace.target_pos[0, 2])
    lifted = (trace.target_pos[:, 2] - target_z0) * 1000.0 >= lift_height_mm
    if trace.jaw_contacts is not None:
        grasped_and_lifted = bool(np.any(lifted & (trace.jaw_contacts >= 2)))
    else:
        grasped_and_lifted = bool(np.any(lifted))

    wrong_lifted = False
    if trace.others_pos is not None and trace.others_pos.size:
        dz_mm = (trace.others_pos[:, :, 2] - trace.others_pos[0:1, :, 2]) * 1000.0
        wrong_lifted = bool(np.any(dz_mm >= 20.0))

    max_rf = float(np.max(trace.robot_force)) if trace.robot_force is not None and len(trace.robot_force) else 0.0
    max_jtf = float(np.max(trace.jaw_table_force)) if trace.jaw_table_force is not None and len(trace.jaw_table_force) else 0.0
    collision = bool(max_rf >= collision_robot_force_n or max_jtf >= collision_jaw_table_force_n)

    return {
        'min_tcp_to_target_mm': min_dist_mm,
        'approached': approached,
        'grasped_and_lifted': grasped_and_lifted,
        'wrong_object_grasp': bool(wrong_placed or wrong_lifted),
        'collision': collision,
        'max_robot_force_n': max_rf,
        'max_jaw_table_force_n': max_jtf,
    }


def _episode_plan(eval_cfg: dict, *, include_stack: bool = True) -> list[dict]:
    plan = []
    for seed in eval_cfg['single_seeds']:
        plan.append({'scenario': 'single', 'seed': int(seed), 'slot': None})
    for seed in eval_cfg['counterfactual_seeds']:
        for slot in range(6):
            plan.append({'scenario': 'counterfactual', 'seed': int(seed), 'slot': slot})
    if include_stack:
        for seed in eval_cfg['stack_seeds']:
            plan.append({'scenario': 'stack', 'seed': int(seed), 'slot': None})
    return plan


def summarize_bench(rows: list[dict], *, model_name: str, checkpoint: str | None, peak_vram_mb: float | None) -> dict:
    """Aggregate overall and per-scenario metrics matching Section 4 of the benchmark spec."""
    def _agg(subset: list[dict]) -> dict:
        if not subset:
            return {'episodes': 0}
        times = [r['time_to_success_s'] for r in subset if r.get('time_to_success_s') is not None]
        dists = [r['min_tcp_to_target_mm'] for r in subset if r.get('min_tcp_to_target_mm') is not None]
        scores = [r['quality_score'] for r in subset if r.get('quality_score') is not None]
        lats = [ms for r in subset for ms in r.get('latencies_ms', [])]
        return {
            'episodes': len(subset),
            'success_rate': float(np.mean([r['success'] for r in subset])),
            'approach_rate': float(np.mean([r['approached'] for r in subset])),
            'grasp_lift_rate': float(np.mean([r['grasped_and_lifted'] for r in subset])),
            'wrong_object_rate': float(np.mean([r['wrong_object_grasp'] for r in subset])),
            'collision_rate': float(np.mean([r['collision'] for r in subset])),
            'fault_rate': float(np.mean([bool(r['fault']) for r in subset])),
            'min_tcp_to_target_mean_mm': float(np.mean(dists)) if dists else None,
            'min_tcp_to_target_median_mm': float(np.median(dists)) if dists else None,
            'median_time_to_success_s': float(np.median(times)) if times else None,
            'mean_quality_score': float(np.mean(scores)) if scores else None,
            'latency_p50_ms': float(np.percentile(lats, 50)) if lats else None,
            'latency_p95_ms': float(np.percentile(lats, 95)) if lats else None,
        }

    by_scenario: dict[str, list[dict]] = defaultdict(list)
    cf_scenes: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_scenario[r['scenario']].append(r)
        if r['scenario'] == 'counterfactual':
            cf_scenes[int(r['seed'])].append(r)

    pairs = []
    for scene in cf_scenes.values():
        ordered = sorted(scene, key=lambda x: int(x['slot']))
        for a, b in zip(ordered[::2], ordered[1::2]):
            pairs.append(bool(a['success'] and b['success']))

    overall = _agg(rows)
    return {
        'model': model_name,
        'checkpoint': checkpoint,
        'peak_vram_mb': peak_vram_mb,
        'pairs_success': int(sum(pairs)),
        'pairs_total': int(len(pairs)),
        **overall,
        'by_scenario': {sc: _agg(sub) for sc, sub in sorted(by_scenario.items())},
        'rows': rows,
    }


def benchmark_inference(
    checkpoint: str,
    *,
    bench_cfg: dict | None = None,
    device: str = 'cuda',
    executed_actions: int | None = None,
    warmup: int | None = None,
    iters: int | None = None,
    mixed_shapes: bool = False,
) -> dict:
    """Measure isolated p50/p95 inference latency (ms) and peak VRAM (MB)."""
    import torch
    from src.control.policy import PolicyRunner
    from src.perception.canonical_view import CanonicalView, PolicyConditioning
    from src.sim.env import SO101Env

    bcfg = bench_cfg or config('vla_bench.yaml')
    sim = bcfg['sim']
    ev = bcfg['eval']
    w = int(ev['inference_warmup'] if warmup is None else warmup)
    n = int(ev['inference_iters'] if iters is None else iters)

    cfg = config()
    for section, values in bench_env_overrides(bcfg, mixed_shapes=mixed_shapes).items():
        cfg.setdefault(section, {}).update(values)
    env = SO101Env(
        cfg=cfg,
        dr_profile=sim['profile'],
        telemetry_mode=sim['telemetry'],
        wrist_color_mode=sim['wrist_color_mode'],
        held_out=True,
        cameras=tuple(sim['cameras']),
    )
    try:
        obs, _ = env.reset(seed=int(ev['counterfactual_seeds'][0]), options={'task': 2, 'brick_count': 6})
        graph = build_oracle_graph(env)
        cond = PolicyConditioning(CanonicalView(**cfg['canonical_view']), wrist_color_mode=sim['wrist_color_mode'])
        cond.select(graph, 'b0', 'bin_good')
        prepared = cond.prepare(obs)
        prompt = bench_prompt('bin_good')
    finally:
        env.close()

    runner = PolicyRunner(checkpoint, device=device, seed=42, self_contained=True)
    if executed_actions is not None:
        runner.cfg.n_action_steps = int(executed_actions)
    use_cuda = torch.cuda.is_available() and str(device).startswith('cuda')

    for _ in range(w):
        runner.chunk(prepared, prompt)
    if use_cuda:
        torch.cuda.synchronize(device)
    runner.reset_peak_vram()

    latencies_ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        runner.chunk(prepared, prompt)
        if use_cuda:
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies_ms, 50))
    return {
        'checkpoint': str(checkpoint),
        'policy_type': runner.kind,
        'device': device,
        'iters': n,
        'latency_p50_ms': p50,
        'latency_p95_ms': float(np.percentile(latencies_ms, 95)),
        'latency_mean_ms': float(np.mean(latencies_ms)),
        'chunks_per_s': float(1000.0 / max(p50, 1e-6)),
        'peak_vram_mb': runner.peak_vram_mb(),
    }


def evaluate_bench(
    checkpoint: str | None = None,
    *,
    bench_cfg: dict | None = None,
    model_name: str | None = None,
    device: str = 'cuda',
    executed_actions: int | None = None,
    include_stack: bool = True,
    mixed_shapes: bool = False,
    gripper: str | None = None,
    video_dir: str | Path | None = None,
    video_seeds: set[int] | None = None,
) -> dict:
    from src.control.fsm import Decision, Phase
    from src.control.policy import PolicyRunner
    from src.control.run_sim import SimExecutor
    from src.control.safety_watchdog import SafetyFault
    from src.data.quality import SimTraceRecorder, config_from, judge, summary as quality_summary
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher

    bcfg = bench_cfg or config('vla_bench.yaml')
    sim = bcfg['sim']
    ev = bcfg['eval']
    horizon = int(ev['executed_actions'] if executed_actions is None else executed_actions)
    limit = int(ev['limit'])
    oracle_target = bool(ev.get('oracle_target', True))
    rec_seeds = set(int(s) for s in (ev.get('video_seeds', []) if video_seeds is None else video_seeds))

    cfg = config()
    for section, values in bench_env_overrides(bcfg, mixed_shapes=mixed_shapes, gripper=gripper).items():
        cfg.setdefault(section, {}).update(values)

    env = SO101Env(
        cfg=cfg,
        dr_profile=sim['profile'],
        telemetry_mode=sim['telemetry'],
        wrist_color_mode=sim['wrist_color_mode'],
        held_out=True,
        cameras=tuple(sim['cameras']),
    )
    runner = PolicyRunner(checkpoint, device=device, seed=42, self_contained=True) if checkpoint else None
    if runner is not None:
        runner.cfg.n_action_steps = horizon
        runner.reset_peak_vram()

    label = model_name or (runner.kind if runner is not None else 'classical_ik')
    plan = _episode_plan(ev, include_stack=include_stack)
    rows = []

    try:
        for item in plan:
            sc = item['scenario']
            seed = item['seed']
            slot = item['slot']
            t0 = time.perf_counter()

            reset_opts = {'task': 2, 'brick_count': 6} if sc == 'counterfactual' else {'task': 2, 'scenario': sc}
            obs, _ = env.reset(seed=seed, options=reset_opts)

            if sc == 'counterfactual':
                brick = next(b for b in env.rnd.bricks if env.rnd.scatter_slots[b.name] == slot)
            elif sc == 'stack':
                brick = env.rnd.bricks[-1]
            else:
                brick = env.rnd.bricks[0]

            tracer = SimTraceRecorder(env, brick.name, 'bin_good')
            video = None
            record_this = bool(video_dir and seed in rec_seeds and (slot in (None, 0)))
            if record_this:
                import cv2
                Path(video_dir).mkdir(parents=True, exist_ok=True)
                vpath = Path(video_dir) / f'{sc}_{seed}_s{slot if slot is not None else 0}.mp4'
                video = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*'mp4v'), 30, (512, 256))
                if not video.isOpened():
                    raise RuntimeError('video encoder unavailable')

            irrecoverable = {'reason': None}

            def on_tick():
                tracer.capture(env.target)
                # Early termination check for irrecoverable failure.
                bpos = env.brick_position(brick.name)
                if bpos[2] < -0.05:
                    irrecoverable['reason'] = 'target fell off table'
                else:
                    for other in env.rnd.bricks:
                        if other.name != brick.name and any(env.settled_in_bin(other.name, d) for d in env.rnd.bins):
                            irrecoverable['reason'] = f'wrong brick {other.name} placed in bin'
                            break
                if video is not None:
                    import cv2
                    raw = env.observe()
                    row = ex.prepare_policy(raw)
                    top = row['observation.images.top']
                    wrist = row['observation.images.wrist']
                    if wrist.shape[:2] != (256, 256):
                        wrist = cv2.resize(wrist, (256, 256), interpolation=cv2.INTER_AREA)
                    frame = np.concatenate([top, wrist], axis=1)
                    dist_mm = float(np.linalg.norm(env.xyz - bpos) * 1000.0)
                    cv2.putText(
                        frame,
                        f'{label} | {sc} #{seed} | t={env.frame} d={dist_mm:.0f}mm',
                        (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    video.write(frame[..., ::-1])

            ex = SimExecutor(
                env,
                'smolvla_multitask' if runner else 'classical_ik',
                runner,
                sort_limit=limit,
                on_policy_tick=on_tick,
                inference_horizon=horizon,
            )

            if oracle_target:
                graph = build_oracle_graph(env)
                # Keep oracle retracking clean during closed-loop execution without perception drops.
                def _oracle_refresh(top_capture=None):
                    g = build_oracle_graph(env)
                    nd = g['nodes'].get(ex.conditioning.target_brick_id)
                    carrying = bool(nd and np.linalg.norm(nd['pos_3d'] - env.xyz) < 0.035 and env.q[-1] < 0.3)
                    ex.carrying = carrying
                    return ex.conditioning.retrack(g, carrying=carrying)
                ex.refresh_conditioning = _oracle_refresh
            else:
                graph = ex.scan()

            target_key = next((k for k, nd in graph['nodes'].items() if nd['source_id'] == brick.name and not nd['missed']), None)

            if runner is not None:
                runner.rng.manual_seed(seed)
                candidates = {k: nd['pos_3d'] for k, nd in graph['nodes'].items() if not nd['missed'] and not nd.get('in_bin')}
                # Hook irrecoverable failure into policy_step early exit via guard.
                orig_tick = ex.on_policy_tick
                def _tick_with_early_stop():
                    orig_tick()
                    if irrecoverable['reason'] is not None:
                        raise SafetyFault(irrecoverable['reason'])
                ex.on_policy_tick = _tick_with_early_stop
                ok = bool(target_key in candidates and ex.execute(Decision(Phase.SORT, bench_prompt('bin_good'), target_key, 'bin_good'), graph))
                reason = irrecoverable['reason'] or ex.guard.fault
            else:
                teacher = Teacher(env)
                teacher.watchdog = ex.guard
                teacher.external_tracer = tracer
                try:
                    res = teacher.run(obs, record=False, task=2, brick=brick)
                    ok, reason = res.success, res.reason
                except SafetyFault as exc:
                    ok, reason = False, str(exc)

            if video is not None:
                video.release()

            wrong = [other.name for other in env.rnd.bricks if other.name != brick.name and any(env.settled_in_bin(other.name, d) for d in env.rnd.bins)]
            success = bool(ok and env.settled_in_bin(brick.name, 'bin_good') and not wrong and not ex.guard.fault)
            trace = tracer.trace() if tracer.rows['q'] else None
            quality = quality_summary(judge(trace, config_from(env.cfg.get('quality')), success=success)) if trace is not None else {}
            bm = extract_bench_metrics(
                trace,
                approach_radius_mm=float(ev['approach_radius_mm']),
                lift_height_mm=float(ev['lift_height_mm']),
                collision_robot_force_n=float(ev['collision_robot_force_n']),
                collision_jaw_table_force_n=float(ev['collision_jaw_table_force_n']),
                wrong_placed=bool(wrong),
            )
            row = {
                'scenario': sc,
                'seed': seed,
                'slot': slot,
                'brick': brick.name,
                'brick_kind': brick.kind,
                'success': success,
                'wrong': wrong,
                'fault': ex.guard.fault,
                'reason': reason,
                'steps': env.frame,
                'time_to_success_s': env.frame / env.fps if success else None,
                'wall_seconds': time.perf_counter() - t0,
                'latencies_ms': [v * 1000.0 for v in ex.policy_latencies],
                **bm,
                **quality,
            }
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'latencies_ms'}), flush=True)
    finally:
        env.close()

    peak_vram = runner.peak_vram_mb() if runner is not None else None
    return summarize_bench(rows, model_name=label, checkpoint=checkpoint, peak_vram_mb=peak_vram)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', help='pretrained_model directory; omit to run classical-IK oracle')
    p.add_argument('--model-name', help='display name in reports (default: policy type or classical_ik)')
    p.add_argument('--config', default='vla_bench.yaml')
    p.add_argument('--device', default='cuda')
    p.add_argument('--executed-actions', type=int)
    p.add_argument('--no-stack', action='store_true')
    p.add_argument('--mixed-shapes', action='store_true')
    p.add_argument('--gripper', choices=['rigid', 'flex'])
    p.add_argument('--video-dir')
    p.add_argument('--inference-only', action='store_true', help='run isolated latency/VRAM benchmark only')
    p.add_argument('--output', required=True)
    a = p.parse_args()

    bcfg = config(a.config)
    if a.inference_only:
        if not a.checkpoint:
            p.error('--inference-only requires --checkpoint')
        report = benchmark_inference(
            a.checkpoint,
            bench_cfg=bcfg,
            device=a.device,
            executed_actions=a.executed_actions,
            mixed_shapes=a.mixed_shapes,
        )
    else:
        report = evaluate_bench(
            a.checkpoint,
            bench_cfg=bcfg,
            model_name=a.model_name,
            device=a.device,
            executed_actions=a.executed_actions,
            include_stack=not a.no_stack,
            mixed_shapes=a.mixed_shapes,
            gripper=a.gripper,
            video_dir=a.video_dir,
        )

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
