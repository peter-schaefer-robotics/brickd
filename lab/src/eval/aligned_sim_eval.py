"""Closed-loop sim evaluation in the real-aligned Build environment (top, side, hand).

Evaluates a Pi0.5 checkpoint on held-out seeds across 'Pick, Place' and 'Pick, Inspect, Place'
with white arm, 2026-12-05 follower calibration, wide camera DR, and background cutout.

Usage:
  python -m src.eval.aligned_sim_eval --checkpoint <pretrained_model> --episodes 20 --out sim_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from src.common import PROMPT_COMBINED
from src.eval.grasp_probe import MODES, GraspProbe
from src.eval.real_offline_eval import AlignedLeRobotPolicy
from src.sim.real_align import (
    TOPDOWN_SIZE,
    build_aligned_cfg,
    m100_from_rad,
    paint_real_appearance,
    rad_from_m100,
    render_aligned_cameras,
)

LIFT_SUCCESS_M = 0.03
CLAMP_FRAC = 0.8   # share of carried frames with both jaws on opposite side faces for a "secure" lift
MAX_FRAMES = 450


def evaluate_sim(
    policy: AlignedLeRobotPolicy,
    *,
    episodes: int = 20,
    seed: int = 9_900_000,
    bg_mode: str = "cutout",
    cam_mode: str = "wide",
    horizon: int = 25,
    video_dir: Path | None = None,
    videos: int = 2,
    held_out: bool = True,
    grip_remap: tuple[float, float] | None = None,
) -> dict:
    from src.sim.env import SO101Env
    from src.sim.geometry import exposed, unsorted

    results = []
    for i in range(episodes):
        s = seed + i
        task_choice = 2
        prompt = PROMPT_COMBINED
        cfg = build_aligned_cfg(bg_mode=bg_mode, cam_mode=cam_mode, seed=s)
        env = SO101Env(
            cfg=cfg,
            dr_profile="full_dr",
            held_out=held_out,
            wrist_color_mode="rgb",
            cameras=("top", "inspect", "wrist"),
            gripper_model="flex",
        )
        writer = None
        try:
            env.reset(seed=s, options={"task": task_choice, "brick_count": 2 + (s % 3)})
            paint_real_appearance(env, s)
            cands = exposed(env, unsorted(env))
            if not cands:
                continue
            target = cands[int(np.random.default_rng(s).integers(len(cands)))]
            dest_name = str(np.random.default_rng([int(env.seed_value), 61]).choice(sorted(env.rnd.bins)))
            src_xy = env.brick_position(target.name)[:2].copy()
            dst_xy = env.bin_position(dest_name)[:2].copy()

            z0_target = float(env.brick_position(target.name)[2])
            probe = GraspProbe(env, target.name)
            best_lift = 0.0
            placed = False

            if video_dir is not None and i < videos:
                video_dir.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(video_dir / f"ep{i:02d}_{s}.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    env.fps,
                    (TOPDOWN_SIZE + env.w * 2, env.h),
                )

            frames = 0
            lat_ms = []
            while frames < MAX_FRAMES and not placed:
                imgs = render_aligned_cameras(env, bg_mode=bg_mode, src_xy=src_xy, dst_xy=dst_xy)
                t0 = time.perf_counter()
                chunk = policy.predict_chunk(imgs, prompt, m100_from_rad(env.q))
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                actions_rad = np.clip(rad_from_m100(chunk[:horizon]), *env.limits.T)
                if grip_remap is not None:   # runtime squeeze: any close command below the threshold closes fully
                    actions_rad[:, 5] = np.where(actions_rad[:, 5] < grip_remap[0], grip_remap[1], actions_rad[:, 5])
                for a in actions_rad:
                    env.step(a, observe=False)
                    probe.step()
                    frames += 1
                    best_lift = max(best_lift, float(env.brick_position(target.name)[2]) - z0_target)
                    if env.settled_in_bin(target.name, dest_name):
                        placed = True
                    if writer is not None and frames % 3 == 0:
                        im = render_aligned_cameras(env, bg_mode=bg_mode, src_xy=src_xy, dst_xy=dst_xy)
                        row = np.concatenate([im["top"], im["side"], im["hand"]], axis=1)
                        writer.write(cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
                    if placed or frames >= MAX_FRAMES:
                        break

            max_lift_mm = round(best_lift * 1000.0, 1)
            grasp = probe.summary()
            lifted = max_lift_mm >= LIFT_SUCCESS_M * 1000.0
            r = {
                "seed": s,
                "task": prompt,
                "kind": target.kind,
                "lifted": lifted,
                # Lifted with both jaws on opposite side faces for most of the carry (not speared / wedged / one jaw).
                "secure_lift": bool(lifted and (grasp.get("clamp_frac") or 0.0) >= CLAMP_FRAC),
                "grasp": grasp,
                # Per-episode actuation error the policy has to cope with (sim: unobserved zero offset + backlash).
                "servo": {"offset_deg": np.round(np.rad2deg(env.offset), 2).tolist(), "backlash_deg": np.round(np.rad2deg(env.deadzone), 2).tolist(),
                          "latency_frames": len(env.commands) - 1},
                "grasp_raw": probe.raw(),
                "placed": placed,
                "max_lift_mm": max_lift_mm,
                "frames": frames,
                "latency_ms_median": round(float(np.median(lat_ms)), 1) if lat_ms else None,
            }
            print(json.dumps({k: v for k, v in r.items() if k != "grasp_raw"}), flush=True)
            results.append(r)
        finally:
            if writer is not None:
                writer.release()
            env.close()

    return {
        "episodes": len(results),
        "held_out": held_out,
        "lift_rate": round(float(np.mean([r["lifted"] for r in results])), 4) if results else 0.0,
        "secure_lift_rate": round(float(np.mean([r["secure_lift"] for r in results])), 4) if results else 0.0,
        "lift_modes": {m: sum(r["grasp"].get("mode") == m for r in results if r["lifted"]) for m in MODES},
        "place_rate": round(float(np.mean([r["placed"] for r in results])), 4) if results else 0.0,
        "mean_lift_mm": round(float(np.mean([r["max_lift_mm"] for r in results])), 1) if results else 0.0,
        "mean_frames": round(float(np.mean([r["frames"] for r in results])), 1) if results else 0.0,
        "latency_ms_median": round(float(np.median([r["latency_ms_median"] for r in results if r["latency_ms_median"]])), 1) if results else None,
        "per_episode": [{k: v for k, v in r.items() if k != "grasp_raw"} for r in results],
        "grasp_raw": {str(r["seed"]): r["grasp_raw"] for r in results},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=9_900_000)
    ap.add_argument("--bg-mode", choices=("cutout", "random_bg"), default="cutout")
    ap.add_argument("--cam-mode", choices=("wide", "tight"), default="wide")
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--train-palette", action="store_true",
                    help="held_out=False: training colours and sampled physics (default: held-out colours + pinned worst-case friction/mass)")
    ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--grip-remap", help="THRESHOLD:VALUE in rad, e.g. 0.3:-0.13 (gripper commands below THRESHOLD become VALUE)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video-dir", type=Path)
    args = ap.parse_args()

    t0 = time.time()
    policy = AlignedLeRobotPolicy(args.checkpoint, args.device)
    res = evaluate_sim(
        policy,
        episodes=args.episodes,
        seed=args.seed,
        bg_mode=args.bg_mode,
        cam_mode=args.cam_mode,
        horizon=args.horizon,
        video_dir=args.video_dir,
        videos=args.videos,
        held_out=not args.train_palette,
        grip_remap=tuple(float(x) for x in args.grip_remap.split(":")) if args.grip_remap else None,
    )
    res["checkpoint"] = str(args.checkpoint)
    res["grip_remap"] = args.grip_remap
    res["servo_dr"] = os.environ.get("SO101_SERVO_DR") or "aligned default"
    res["eval_seconds"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print("SIM_EVAL", json.dumps({k: v for k, v in res.items() if k not in ("per_episode", "grasp_raw")}), flush=True)


if __name__ == "__main__":
    main()
