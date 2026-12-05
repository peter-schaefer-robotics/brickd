"""Closed-loop sim eval for the tiny pick test (2026-12-05): can a 6-D m100 LeRobot policy pick the prompted brick?

Scenes mirror scripts/gen_tiny_pick.py (normal 2x2/2x4 bricks, plain-language colour prompt) but use held-out
geometry (held_out=True) and seeds disjoint from training. Success = the prompted brick is lifted >= 30 mm;
lifting any other brick >= 30 mm is a wrong pick.

  python -m src.eval.tiny_pick_eval --checkpoint <pretrained_model> --episodes 20 --out eval.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.control.lerobot_units import to_model, to_sim
from src.sim.brick_colors import prompt_for

NORMAL = {"brick_2x2": 1.0, "brick_2x4": 1.0}
SUCCESS_M = 0.03
MAX_FRAMES = 300


def scenes(env, seed, n, max_bricks=3, seeds=None):
    from src.sim.geometry import exposed, unsorted
    pool = iter(seeds) if seeds is not None else None
    while n:
        if pool is not None:
            seed = next(pool, None)
            if seed is None:
                return
        env.cfg["brick"]["kinds"] = dict(NORMAL)
        env.reset(seed=seed, options={"task": 2, "brick_count": 1 + seed % max_bricks})
        cands = [b for b in exposed(env, unsorted(env)) if b.kind in NORMAL]
        target = cands[int(np.random.default_rng(seed).integers(len(cands)))] if cands else None
        prompt = prompt_for(env, target) if target else None
        if prompt:
            yield seed, target, prompt
            n -= 1
        if pool is None:
            seed += 1


def evaluate(policy, env, *, episodes, seed, horizon, steps=None, video_dir=None, videos=2, max_frames=MAX_FRAMES,
             seeds=None, blank=()):
    import cv2
    results = []
    for i, (s, target, prompt) in enumerate(scenes(env, seed, episodes, seeds=seeds)):
        from src.sim.geometry import unsorted
        z0 = {b.name: float(env.brick_position(b.name)[2]) for b in unsorted(env)}  # table bricks only; prefilled bin bricks settle
        best = {k: 0.0 for k in z0}
        frames, lat, writer = 0, [], None
        if video_dir is not None and i < videos:
            Path(video_dir).mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(Path(video_dir) / f"ep{i:02d}_{s}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), env.fps, (env.w * 2, env.h))
        done = False
        while frames < max_frames and not done:
            imgs = {}
            for cam in ("top", "wrist"):
                env.renderer.update_scene(env.data, camera=cam)
                imgs[cam] = env.renderer.render().copy()
                if cam in blank:  # camera ablation: the policy sees a black frame for this camera
                    imgs[cam][:] = 0
            t0 = time.perf_counter()
            raw = policy(imgs, prompt, to_model(env.q, "m100"), steps)
            lat.append(time.perf_counter() - t0)
            for a in np.clip(to_sim(raw[:horizon], "m100"), *env.limits.T):
                env.step(a, observe=False)
                frames += 1
                for k, z in z0.items():
                    best[k] = max(best[k], float(env.brick_position(k)[2]) - z)
                if writer is not None and frames % 2 == 0:
                    row = []
                    for cam in ("top", "wrist"):
                        env.renderer.update_scene(env.data, camera=cam)
                        row.append(env.renderer.render() * (cam not in blank))
                    writer.write(cv2.cvtColor(np.concatenate(row, 1), cv2.COLOR_RGB2BGR))
                if best[target.name] >= SUCCESS_M or frames >= max_frames:
                    done = True
                    break
        if writer is not None:
            writer.release()
        wrong = [k for k, v in best.items() if k != target.name and v >= SUCCESS_M]
        r = {"seed": s, "prompt": prompt, "target_kind": target.kind, "success": best[target.name] >= SUCCESS_M and not wrong,
             "lift_mm": round(best[target.name] * 1000, 1), "wrong_pick": bool(wrong), "frames": frames,
             "latency_ms_median": round(float(np.median(lat)) * 1000, 1) if lat else None}
        print(json.dumps(r), flush=True)
        results.append(r)
    succ = [r["success"] for r in results]
    return {"episodes": len(results), "success_rate": float(np.mean(succ)) if succ else 0.0,
            "wrong_pick_rate": float(np.mean([r["wrong_pick"] for r in results])) if results else 0.0,
            "mean_lift_mm": float(np.mean([r["lift_mm"] for r in results])) if results else 0.0,
            "mean_frames": float(np.mean([r["frames"] for r in results])) if results else 0.0,
            "latency_ms_median": float(np.median([r["latency_ms_median"] for r in results])) if results else None,
            "per_episode": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=8_800_000)
    ap.add_argument("--horizon", type=int, help="actions executed per chunk (default chunk_size // 2)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument("--seeds-file", type=Path, help="jsonl with a 'seed' per line (e.g. the training episodes log)")
    ap.add_argument("--train-geometry", action="store_true", help="held_out=False, i.e. the training scene geometry")
    ap.add_argument("--blank", nargs="*", default=[], choices=["top", "wrist"], help="cameras fed as black frames")
    args = ap.parse_args()
    from src.demo.vla_playground import LeRobotPolicy
    from src.sim.env import SO101Env
    policy = LeRobotPolicy(args.checkpoint, args.device)
    horizon = args.horizon or max(1, policy.cfg.chunk_size // 2)
    env = SO101Env(dr_profile="nominal", held_out=not args.train_geometry, wrist_color_mode="rgb", cameras=("top", "wrist"))
    t0 = time.time()
    seeds = [json.loads(l)["seed"] for l in args.seeds_file.read_text().splitlines() if l.strip()] if args.seeds_file else None
    res = evaluate(policy, env, episodes=args.episodes, seed=args.seed, horizon=horizon, video_dir=args.video_dir,
                   seeds=seeds, blank=tuple(args.blank))
    res.update(checkpoint=str(args.checkpoint), horizon=horizon, eval_seconds=round(time.time() - t0, 1),
               train_geometry=args.train_geometry, seeds_file=str(args.seeds_file or ""), blank=args.blank)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print("SUMMARY", json.dumps({k: v for k, v in res.items() if k != "per_episode"}), flush=True)


if __name__ == "__main__":
    main()
