"""Brick-position grid eval of the twin team's SmolVLA (forbesz Modal, run smolvla_twin_datasets__twin_pick_kin) in its
OWN training simulator, on the same cells and kinds as our s4 / GRAB+ grid (src/data/skill_eval.py grid_cells).

Why its own simulator: the model sees top 480x480 (green crosshair) + side + hand from Tomo's gen_twin_inventory
render (his real_align.py differs from ours), so it only gets its training frames in his code tree. The snapshot
(copied read-only from intel@intelhack-robot:~/so101-twin-modal/so101-lab, every sha equals the dataset's
review/quality.json sha) lives at $TWIN_LAB (default ~/so101-data-local/tomo-so101-lab-1ea4c980).

Per cell: one upright target brick at (x, y), random yaw, no distractors, the three plates at his "today" layout
(no shift), real servo profile, arm starts at his home pose (free start if the home path is blocked). The policy
runs the whole pick (approach + grasp + lift), horizon 25, at most 358 frames, ends after a 1 s hold >= 3 cm.
Success = his secure lift (>= 3 cm, clamped on the side faces >= 80 % of the carry). Nothing is placed.
Failure stage: never_near (TCP never within 4 cm xy) / no_touch / touched_no_lift / lift_not_clamped.

    MODAL_PROFILE=forbesz modal run so101-lab/scripts/modal_twin_grid_eval.py --steps 017500,020000 --shards 6
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

TWIN_LAB = Path(os.environ.get("TWIN_LAB", str(Path.home() / "so101-data-local/tomo-so101-lab-1ea4c980")))
REMOTE = "/opt/so101-lab"
RUN = "runs/smolvla_twin_datasets__twin_pick_kin"
DATASET = "datasets/twin_pick_kin"
VOL = modal.Volume.from_name("so101-twin-runs")
OUT_LOCAL = Path(__file__).resolve().parents[1] / "runs/twin_grid"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "procps", "ffmpeg", "libegl1", "libgl1", "libosmesa6")
    .pip_install(
        "torch==2.10.0", "torchvision==0.25.0", "lerobot[smolvla,pi,training,dataset]==0.7.0", "transformers==5.22.2",
        "peft>=0.18,<1", "accelerate>=1.14,<2", "mujoco==3.3.7", "av==15.1.0", "gymnasium>=1,<2",
        "opencv-python-headless>=4.9", "scipy>=1.12", "PyYAML>=6", "sentencepiece",
    )
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(TWIN_LAB, remote_path=REMOTE, ignore=modal.FilePatternMatcher(
        "checkpoints/", "runs/", "**/__pycache__/", "*.mp4", "*.zip", "*.log"))
)
app = modal.App("so101-twin-grid-eval")

# --- our grid (copy of src/data/skill_eval.py grid_cells, 2026-12-06) ------------------------------------------------
GRID_KINDS = ("brick_2x2", "brick_2x4", "brick_1x2", "brick_1x4", "brick_1x2_tall", "plate_2x4", "plate_2x2",
              "curved_2x3")


def grid_cells(step=.04, reach=(.14, .40), y_max=.24, x_min=.08, reps=2):
    import math   # no numpy in the local modal tool env; same values as np.arange (start + i * step)
    xs = [x_min + i * step for i in range(int(math.floor((reach[1] + 1e-9 - x_min) / step)) + 1)]
    ys = [-y_max + i * step for i in range(int(math.floor((2 * y_max + 1e-9) / step)) + 1)]
    cells, k = [], 0
    for x in xs:
        for y in ys:
            if reach[0] <= math.hypot(x, y) <= reach[1]:
                for _ in range(reps):
                    cells.append((round(float(x), 3), round(float(y), 3), GRID_KINDS[k % len(GRID_KINDS)], 9_900_000 + k))
                    k += 1
    return cells


def _shape(d, gen, kind):
    """(shape, twin colour) for one of our grid kinds in Tomo's duplo (no 1x4: his Shape has no slim width)."""
    if kind == "curved_2x3":
        return gen.brick_shape("rounded_2x3", "rounded_2x3"), "cyan"          # his cyan brick = the curved 2x3
    if kind == "brick_1x2":
        return gen.brick_shape("brick_1x2", "rounded_2x3"), "blue"
    if kind == "plate_2x2":
        return d.Shape("plate_2x2", "", 2 * d.PITCH, d.PLATE_H, 0.0042, d._grid(2), grasp_dz=0.0), None
    if kind == "brick_1x2_tall":
        return d.Shape("brick_1x2_tall", "", d.PITCH, 2 * d.BRICK_H, 0.0065, d._grid(1), grasp_dz=0.008), None
    if kind == "brick_1x4":
        return None, None
    return d.SHAPES[kind], {"brick_2x4": "green", "brick_2x2": "orange"}.get(kind)


@app.function(image=image, gpu="L4", cpu=6, memory=32768, timeout=3600, volumes={"/vol": VOL})
def eval_cells(step: str, cells: list, shard: int, horizon: int = 25, max_frames: int = 358, hold_frames: int = 30,
               plate_layout: str = "today") -> list:
    import sys
    os.chdir(REMOTE)
    for p in (REMOTE, f"{REMOTE}/scripts"):
        sys.path.insert(0, p)
    import numpy as np

    import eval_twin_pick as E
    gen = E.generator()
    gen.setup_gl("auto")
    from src.eval.grasp_probe import NEAR_M, GraspProbe
    from src.eval.real_offline_eval import AlignedLeRobotPolicy
    from src.sim import duplo as d
    from src.sim.real_align import m100_from_rad, rad_from_m100

    options, _ = E.dataset_options(Path("/vol") / DATASET)
    a = E.generator_args(gen, options)
    a.retry_start_share = 0.0
    prompt, _ = E.pick_prompt(gen)
    ckpt = f"/vol/{RUN}/train/checkpoints/{step}/pretrained_model"
    policy = AlignedLeRobotPolicy(ckpt, device="cuda")
    # "today": his rig layout; "ours": the plate spots of our s4/GRAB+ grid (skill_eval.prepare_grid), so the same
    # cells are skipped as there (his colours green/pink/blue on our green/pink/cyan spots)
    OURS = {"green": (.246, .219), "pink": (.236, -.246), "blue": (.40, -.029)}
    src = gen.PLATES_TODAY if plate_layout == "today" else OURS
    plates = [np.asarray(src[name], float) for name, _rgb, _real in gen.PLATES]
    plate_skip = gen.PLATE_OUTER + 0.03 if plate_layout == "today" else .09 + .03
    colors = [c for c, _k in gen.INVENTORY]
    rows = []
    for x, y, kind, seed in cells:
        t0 = time.time()
        row = {"x": x, "y": y, "kind": kind, "seed": seed, "step": step, "plates": plate_layout}
        shape, color = _shape(d, gen, kind)
        if shape is None:
            rows.append({**row, "skip": "kind not in twin sim"})
            continue
        if any(np.linalg.norm(np.array([x, y]) - p) < plate_skip for p in plates):
            rows.append({**row, "skip": "under a plate"})
            continue
        rng = np.random.default_rng(seed)
        color = color or colors[int(rng.integers(len(colors)))]
        if kind == "brick_2x2" and rng.random() < 0.5:
            color = "red"
        yaw = float(rng.uniform(-np.pi, np.pi))
        brick = {"color": color, "kind": shape.name, "xy": np.array([x, y]), "yaw": yaw, "attitude": "up", "plate": None,
                 "node": {"pos_3d": np.r_[x, y, 0.0], "size_3d": np.asarray(shape.size, float), "yaw": yaw},
                 "shape": shape, "side_sign": 1.0}
        scene = {"bricks": [brick], "plates": plates, "plate_reach": None, "plate_layout": "today"}
        gen.sample_scene = lambda _s, _a, _scene=scene: _scene
        ep = None
        for start in ("home", "free"):
            a.home_start_share = 1.0 if start == "home" else 0.0
            ep = gen.episode_start(seed, a)
            if "problem" not in ep or ep["problem"] not in ("home_path_blocked",):
                break
        if "problem" in ep:
            rows.append({**row, "skip": ep["problem"]})
            continue
        env, target, render = ep["env"], ep["target"], ep["render"]
        row["start_kind"] = (ep.get("rec") or {}).get("start_kind", start)
        try:
            z0 = float(env.brick_position(target)[2])
            xy0 = env.brick_position(target)[:2].copy()
            probe = GraspProbe(env, target)
            frames, lifts, run, held, lat = 0, [], 0, False, []
            while frames < max_frames and not held:
                imgs = render()
                t1 = time.perf_counter()
                chunk = policy.predict_chunk(imgs, prompt, m100_from_rad(env.q))
                lat.append((time.perf_counter() - t1) * 1000)
                for act in np.clip(rad_from_m100(chunk[:horizon]), *env.limits.T):
                    env.step(act, observe=False)
                    probe.step()
                    frames += 1
                    lift = float(env.brick_position(target)[2]) - z0
                    lifts.append(lift)
                    run = run + 1 if lift >= E.LIFT_SUCCESS_M else 0
                    held = run >= hold_frames
                    if held or frames >= max_frames:
                        break
            g = probe.summary()
            judged = E.pick_outcome(lifts, g.get("clamp_frac"), hold_frames)
            pr = probe.rows
            near = [i for i, r in enumerate(pr) if r["dist_xy"] <= NEAR_M]
            touch = [i for i, r in enumerate(pr) if r["jaws"]]
            lift_f = next((i for i, r in enumerate(pr) if r["lift"] >= 0.008), None)
            if judged["secure_lift"]:
                stage = "ok"
            elif judged["lifted"]:
                stage = "lift_not_clamped"
            elif touch:
                stage = "touched_no_lift"
            elif near:
                stage = "no_touch"
            else:
                stage = "never_near"
            row.update(judged, stage=stage, mode=g.get("mode"), bottom=g.get("bottom"), frames=frames,
                       first_near_frame=near[0] if near else None, first_touch_frame=touch[0] if touch else None,
                       lift_frame=lift_f, min_dist_xy_mm=round(1000 * min(r["dist_xy"] for r in pr), 1) if pr else None,
                       brick_pushed_mm=round(1000 * float(np.linalg.norm(env.brick_position(target)[:2] - xy0)), 1),
                       latency_ms=round(float(np.median(lat)), 1), seconds=round(time.time() - t0, 1), color=color)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            E.close_episode(ep)
        print(f"[grid {step} s{shard}] ({x:.2f},{y:+.2f}) {kind}: {row.get('stage', row.get('error'))} "
              f"lift {row.get('max_lift_mm')} mm {row.get('seconds')} s", flush=True)
        rows.append(row)
    return rows


@app.local_entrypoint()
def main(steps: str = "017500,020000", shards: int = 6, reps: int = 2, limit: int = 0, plates: str = "today"):
    cells = grid_cells(reps=reps)
    if limit:
        cells = cells[:: max(1, len(cells) // limit)][:limit]
    jobs = [(s, cells[i::shards], i, 25, 358, 30, plates) for s in steps.split(",") for i in range(shards)]
    print(f"{len(cells)} cells x {len(steps.split(','))} checkpoints on {len(jobs)} containers", flush=True)
    out = {s: [] for s in steps.split(",")}
    for rows in eval_cells.starmap(jobs, order_outputs=False):
        if rows:
            out[rows[0]["step"]].extend(rows)
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    for s, rows in out.items():
        f = OUT_LOCAL / f"twin_pick_kin_{s}_grid_{plates}_{stamp}.json"
        f.write_text(json.dumps({"step": s, "run": RUN, "plates": plates, "cells": len(cells), "rows": rows}, indent=1, default=str))
        ev = [r for r in rows if "stage" in r]
        print(f"{s}: {sum(r['secure_lift'] for r in ev)}/{len(ev)} secure lift, {sum(r['lifted'] for r in ev)} lifted -> {f}")
