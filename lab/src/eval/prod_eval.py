"""Closed-loop evaluation of the production checkpoints (Step 3 gates), run on the VM after training.

Candidates: the final checkpoint + the best two by offline TCP error (reports/offline_<step>.json). Each runs the
real runtime controller (`smolvla_phased`: PICK -> scripted inspection -> PLACE, COMBINED for bins known from the
top view, RECOVER) on held-out seeds (never used for training: shards use seeds >= 600000) with sim-only oracle
defect labels (`OracleFusion`), full_dr + flex, RGB wrist. Writes reports/closed_loop_<step>.json,
reports/closed_loop_summary.json (best checkpoint), compressed per-scene motion traces, and a few top-camera
videos of the best checkpoint (failed seeds first).

    python -m src.eval.prod_eval --root /content/prod --device cuda [--scenes 16]
"""
import argparse, gzip, json, time
from pathlib import Path
import numpy as np


def candidates(root: Path, k: int = 2) -> list[Path]:
    ck = root / 'train' / 'checkpoints'
    steps = sorted(p for p in ck.iterdir() if p.name.isdigit())
    off = []
    for p in steps:
        f = root / 'reports' / f'offline_{p.name}.json'
        if f.exists():
            r = json.loads(f.read_text())
            if 'tcp_mean_mm' in r: off.append((r['tcp_mean_mm'], p))
    best = [p for _, p in sorted(off)[:k]]
    # offline error does not predict closed loop -> also take the top-2 per-checkpoint quick case evals
    quick = []
    for p in steps:
        f = root / 'reports' / f'quick_closed_cases_{p.name}.json'
        if f.exists():
            s = json.loads(f.read_text()).get('summary', {})
            if 'sorted_correct' in s: quick.append((-(s['sorted_correct'] or 0), -(s.get('pick_rate') or 0), -int(p.name), p))
    top = [q[-1] for q in sorted(quick)[:2]]
    import os
    from src.eval.quick_eval import settings
    limit = settings().get('candidates') or int(os.environ.get('PROD_EVAL_CANDIDATES', 4))
    return list(dict.fromkeys([steps[-1], *top, *best]))[:int(limit)]


CASES = ('clean', 'top_defect', 'side_defect')   # good bin via inspection / reject bin direct (COMBINED) / reject via inspection


def brick_case(b) -> str:
    return 'top_defect' if b.defective and not b.side else ('side_defect' if b.defective else 'clean')


def case_scenes(per_case: int = 2, multi: int = 2, start: int = 92001, cache: Path | None = None) -> list[tuple[int, int, str]]:
    """Held-out scenes stratified by use case (the test must cover every route): `per_case` one-brick
    scenes per CASE plus `multi` 3-brick scenes. Seeds found by building scenes (no rendering) and reading the
    ground-truth defect labels; cached as JSON so every checkpoint sees the same scenes."""
    if cache and cache.exists(): return [tuple(x) for x in json.loads(cache.read_text())]
    from src.sim.env import SO101Env
    want = {c: per_case for c in CASES}; out = []; seed = start
    e = SO101Env(dr_profile='full_dr', gripper_model='flex', render=False)
    try:
        while any(want.values()) and seed < start + 2000:
            e.reset(seed=seed, options={'task': 0, 'brick_count': 1}); c = brick_case(e.rnd.bricks[0])
            if want[c]: want[c] -= 1; out.append((seed, 1, c))
            seed += 1
    finally: e.close()
    out += [(start + 5000 + i, 3, 'multi') for i in range(multi)]
    if cache: cache.write_text(json.dumps(out))
    return out


def trace_sample(env) -> dict:
    """Record robot and scene state without another camera render."""
    return {
        'frame': int(env.frame),
        'joints_rad': env.q.tolist(),
        'target_rad': env.target.tolist(),
        'applied_rad': env.applied.tolist(),
        'tcp_xyz_m': env.xyz.tolist(),
        'bricks': {b.name: env.brick_position(b.name).tolist() for b in env.rnd.bricks},
    }


def write_motion_trace(path: Path, seed: int, fps: int, samples: list[dict], decisions: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix('.tmp')
    with gzip.open(staged, 'wt', encoding='utf-8', compresslevel=3) as output:
        json.dump({'seed': seed, 'fps': fps, 'samples': samples, 'decisions': decisions}, output, separators=(',', ':'))
    staged.replace(path)


def run_scene(runner, seed: int, bricks: int, video=None, horizon: int = 25, oracle_scene: bool = True,
              motion_trace: Path | None = None):
    from src.sim.env import SO101Env
    from src.control.run_sim import SimExecutor
    from src.perception.anomaly import OracleFusion
    e = SO101Env(dr_profile='full_dr', wrist_color_mode='rgb', gripper_model='flex')
    samples, decisions = [], []
    try:
        e.reset(seed=seed, options={'task': 0, 'brick_count': bricks})
        if motion_trace is not None:
            samples.append(trace_sample(e))
            step = e.step

            def record_step(*args, **kwargs):
                result = step(*args, **kwargs)
                if e.frame % 5 == 0:
                    samples.append(trace_sample(e))
                return result

            e.step = record_step
        frames = []
        tick = (lambda: frames.append(e.camera('top')[0]) if e.frame % 3 == 0 else None) if video else None
        ex = SimExecutor(e, 'smolvla_phased', runner, fusion=OracleFusion(e), on_policy_tick=tick, sort_limit=600, pick_limit=360, inference_horizon=horizon, oracle_scene=oracle_scene)
        if motion_trace is not None:
            execute = ex.execute

            def record_decision(decision, graph):
                event = {'phase': decision.phase.value, 'target': decision.target,
                         'destination': decision.destination, 'start_frame': int(e.frame)}
                decisions.append(event)
                try:
                    success = execute(decision, graph)
                    event.update(success=bool(success), failure=ex.failure if not success else None)
                    return success
                finally:
                    event['end_frame'] = int(e.frame)

            ex.execute = record_decision
        t0 = time.time(); r = ex.run(max_cycles=3 * bricks + 3); r['wall_s'] = time.time() - t0; r['seed'] = seed; r['bricks'] = bricks
        if video and frames:
            import cv2
            h, w = frames[0].shape[:2]; vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))
            for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
        return r
    finally:
        try:
            if motion_trace is not None and samples:
                if samples[-1]['frame'] != e.frame:
                    samples.append(trace_sample(e))
                try:
                    write_motion_trace(motion_trace, seed, e.fps, samples, decisions)
                except OSError as exc:
                    print(f'motion trace failed for seed {seed}: {exc}', flush=True)
        finally:
            e.close()


def summarize(rows: list[dict]) -> dict:
    pick, place, combined, recovered = [0, 0], [0, 0], [0, 0], 0
    for r in rows:
        for d in r['decisions']:
            if d['phase'] == 'INSPECT':
                # Picked only if it got past the pick: success, or a later-stage failure. An aborted attempt
                # (fault, no failure text) is NOT a pick (that bug showed 23% picks when there were 0).
                picked = bool(d['success']) or d.get('failure') not in (None, 'pick did not reach contact + lift')
                pick[0] += picked; pick[1] += 1
                if picked and d.get('failure') not in ('brick lost during inspection', 'inspection pose unreachable'):
                    place[0] += bool(d['success']); place[1] += 1
            elif d['phase'] == 'SORT':
                combined[0] += bool(d['success']); combined[1] += 1
            recovered += 'recovered' in d
    sorts = [s for r in rows for s in r['sorts']]
    rate = lambda x: round(x[0] / x[1], 3) if x[1] else None
    return {'scenes': len(rows), 'bricks': len(sorts), 'sorted_correct': rate([sum(s['correct'] for s in sorts), len(sorts)]),
            'wrong_bin': sum(1 for s in sorts if s['actual'] and not s['correct']),
            'pick_rate': rate(pick), 'place_rate': rate(place), 'combined_rate': rate(combined),
            'attempts': {'pick': pick[1], 'place': place[1], 'combined': combined[1]}, 'recoveries': recovered,
            'faults': sum(1 for r in rows if r['fault']), 'fault_reasons': sorted({str(r['fault']) for r in rows if r['fault']}),
            'scene_minutes': round(float(np.mean([r['wall_s'] for r in rows])) / 60, 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--scenes', type=int, default=16, help='legacy random scenes when --random-scenes')
    p.add_argument('--random-scenes', action='store_true', help='old seeds 91001+ (random cases) instead of the case-stratified set'); p.add_argument('--videos', type=int, default=3)
    # training images are AV1 yuv420p video; raw renders are out of distribution (Gemini finding) -> yuv420p
    # round-trip; H25 covers the 11-18 tick close + lift (H10 re-chunks mid-close).
    p.add_argument('--image-codec', default='yuv420p', choices=['none', 'yuv420p', 'av1']); p.add_argument('--horizon', type=int, default=25)
    # Sim ground truth for brick poses / no height-outlier rejects, so perception errors are not blamed on the VLA.
    p.add_argument('--perception', action='store_true', help='use the real perception pipeline instead of oracle scene')
    a = p.parse_args(); rep = a.root / 'reports'; rep.mkdir(exist_ok=True); codec = None if a.image_codec == 'none' else a.image_codec
    def make_runner(path):
        r = PolicyRunner(path, device=a.device, image_codec=codec); r.cfg.n_action_steps = max(a.horizon, r.cfg.n_action_steps); return r
    from src.control.policy import PolicyRunner
    seeds = ([(91001 + i, 1 if i % 2 == 0 else 3) for i in range(a.scenes)] if a.random_scenes else
             [(sd, n) for sd, n, _ in case_scenes(4, 4, cache=rep / 'case_scenes.json')])
    from src.eval.quick_eval import settings, subset_scenes
    quick = settings()
    if quick and not a.random_scenes:
        seeds = [(sd, n) for sd, n, _ in subset_scenes(case_scenes(4, 4, cache=rep / 'case_scenes.json'), int(quick.get('per_case', 1)), int(quick.get('multi', 1)))]
    if 'videos' in quick: a.videos = int(quick['videos'])
    print('closed-loop scenes', len(seeds), 'videos', a.videos, 'quick' if quick else 'full', flush=True)
    results = {}
    for ck in candidates(a.root):
        out = rep / f'closed_loop_{ck.name}.json'
        if out.exists(): results[ck.name] = json.loads(out.read_text())['summary']; continue
        runner = make_runner(str(ck / 'pretrained_model'))
        rows = []
        for seed, n in seeds:
            trace = rep / 'motion_traces' / ck.name / f'{seed}.json.gz'
            try: rows.append(run_scene(runner, seed, n, horizon=a.horizon, oracle_scene=not a.perception, motion_trace=trace))
            except Exception as exc: rows.append({'seed': seed, 'bricks': n, 'decisions': [], 'sorts': [{'correct': False, 'actual': None}] * n, 'fault': f'crash: {exc!r}', 'wall_s': 0})
            if trace.exists(): rows[-1]['motion_trace'] = trace.relative_to(rep).as_posix()
            print(time.strftime('%H:%M:%S'), ck.name, seed, summarize(rows[-1:]), flush=True)
        s = summarize(rows); out.write_text(json.dumps({'checkpoint': ck.name, 'image_codec': a.image_codec, 'horizon': a.horizon, 'oracle_scene': not a.perception, 'summary': s, 'rows': rows}, indent=1, default=str))
        results[ck.name] = s; print('CLOSED LOOP', ck.name, json.dumps(s), flush=True)
    best = max(results, key=lambda k: (results[k]['sorted_correct'] or 0, results[k]['pick_rate'] or 0))
    (rep / 'closed_loop_summary.json').write_text(json.dumps({'best': best, 'results': results}, indent=1))
    print('BEST CHECKPOINT', best, json.dumps(results[best]), flush=True)
    runner = make_runner(str(a.root / 'train' / 'checkpoints' / best / 'pretrained_model'))
    best_rows = json.loads((rep / f'closed_loop_{best}.json').read_text())['rows']
    failure_seeds = {r['seed'] for r in best_rows if r['fault'] or any(not s['correct'] for s in r['sorts'])}
    video_seeds = sorted(seeds, key=lambda scene: scene[0] not in failure_seeds)
    for seed, n in video_seeds[:a.videos]:
        try: run_scene(runner, seed, n, video=rep / f'video_{best}_{seed}.mp4', horizon=a.horizon, oracle_scene=not a.perception)
        except Exception as exc: print('video failed', seed, exc, flush=True)


if __name__ == '__main__': main()
