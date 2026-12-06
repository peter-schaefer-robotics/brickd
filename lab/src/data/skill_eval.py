"""Closed-loop sim evaluation (and the runtime recipe) for the skill-segment SmolVLAs: s4, GRAB+ and XO.

The policy sees exactly what training stored (src/data/gen_skill_segments.py): hand 256x192 and canonical top-down
256x256 through the same functions (`top_view`, `encode_frame`: INTER_AREA + JPEG q90), then PolicyRunner's AV1
roundtrip (image_codec='av1', as LeRobot's training videos). State = joints in sim radians. 20 of the 50 actions
per chunk are executed. The X is drawn on the brick's start position during nav_pick/grasp, the O on the receptacle
during nav_place/release, one at a time, as in the data.

Modes:
  ik   s4 / GRAB+: IK does the approach to the s4 hover and the carry (as Peter's runtime), the policy grasps and releases
  vla  XO: the policy does all four pieces; between them only the scripted inspection runs (as in the data)

End-of-piece rules (the policies never learned "done"):
  nav_pick / nav_place  the commanded joints settle (max |delta| over the last 8 steps < 0.004 rad, after >= 15 steps)
                        or 240 steps
  grasp                 a closing command (gripper < grasp_open - 0.2 rad) counts once the gripper frame is within
                        2 cm of the brick's top (brick-relative: s4's absolute 2 cm gate rejects tall / side-lying
                        bricks); then hold still while the jaws shut, keep them shut, run on 60 steps; at most 300 steps
  release               jaws opened past grasp_open - 0.1 rad, or 150 steps; then scripted open over the receptacle
                        (counted separately)
Success: grasp = brick > 15 mm up and 2 jaw contacts; place = brick resting in the target receptacle.

    python -m src.data.skill_eval --ckpt /path/to/pretrained_model --mode ik --scene real --trials 4 --first-seed 9100000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.data import gen_skill_segments as G

SETTLE_EPS, SETTLE_N, MIN_NAV, MAX_NAV = .004, 8, 15, 240
MAX_GRASP, AFTER_CLOSE, MAX_RELEASE = 300, 60, 150
SEED_EVAL = {"real": 9_100_000, "lab": 9_600_000}   # held out: training used 8.1M / 8.3M (real) and 8.6M (lab)


class SkillPolicy:
    """A checkpoint plus the training-identical observation path."""

    def __init__(self, ckpt, device="cpu"):
        from src.control.policy import PolicyRunner
        self.runner = PolicyRunner(str(ckpt), device=device, image_codec="av1")
        self.horizon = int(getattr(self.runner.cfg, "n_action_steps", 20) or 20)
        self.uses_top = any("camera1" in k or k.endswith(".top") for k in self.runner.cfg.image_features)
        self.ms = []

    def obs(self, env, K, T, src_xy=None, dst_xy=None):
        top = G.top_view(G.render_raw(env, "top"), K, T, src_xy, dst_xy) if self.uses_top else np.zeros((480, 480, 3), np.uint8)
        f = G.encode_frame(G.render_raw(env, "wrist"), top)
        o = {"observation.state": env.q.astype(np.float32), "observation.images.wrist": G.decode_jpeg(f["wrist"])}
        if self.uses_top:
            o["observation.images.top"] = G.decode_jpeg(f["top"])
        return o

    def chunk(self, obs, prompt):
        t0 = time.perf_counter()
        a = np.asarray(self.runner.chunk(obs, prompt), float)
        self.ms.append(1000 * (time.perf_counter() - t0))
        return a.reshape(-1, a.shape[-1])[:self.horizon, :6]


def _settled(hist):
    return len(hist) >= max(MIN_NAV, SETTLE_N) and np.max(np.abs(np.diff(np.asarray(hist[-SETTLE_N:]), axis=0))) < SETTLE_EPS


def run_nav(env, t, pol, prompt, K, T, src=None, dst=None, grip=None):
    pol.runner.reset()
    hist, steps = [], 0
    while steps < MAX_NAV:
        for a in pol.chunk(pol.obs(env, K, T, src, dst), prompt):
            a = a.copy()
            if grip is not None:
                a[5] = grip
            t.tick(a)
            hist.append(t.command()[:5])
            steps += 1
            if _settled(hist):
                return steps
    return steps


def run_grasp(env, t, pol, brick, top_z, K, T, src):
    tc = env.cfg["teacher"]
    grasp_open, closed = float(tc["grasp_open"]), float(env.cfg["robot"]["closed"])
    pol.runner.reset()
    steps, closed_at, z_close = 0, None, None
    while steps < MAX_GRASP and not (closed_at is not None and steps - closed_at > AFTER_CLOSE):
        for a in pol.chunk(pol.obs(env, K, T, src, None), G.PROMPTS["grasp"]):
            a = a.copy()
            if closed_at is not None:
                a[5] = closed
            t.tick(a)
            steps += 1
            z = float(env.xyz[2])
            if closed_at is None and a[5] < grasp_open - .2 and z <= max(.02, top_z - .004):   # s4's 2 cm gate, brick-relative
                q = t.command(); q[5] = closed
                prev, still = None, 0
                for k in range(24):                       # hold still while the jaws shut
                    t.tick(q); steps += 1
                    g = float(env.q[5]); still = still + 1 if prev is not None and abs(g - prev) < .0096 else 0; prev = g
                    if still >= 3 and k >= 7:
                        break
                closed_at, z_close = steps, z
            if closed_at is not None and steps - closed_at > AFTER_CLOSE:
                break
    return steps, z_close


def run_release(env, t, pol, K, T, dst):
    grasp_open = float(env.cfg["teacher"]["grasp_open"])
    pol.runner.reset()
    steps = 0
    while steps < MAX_RELEASE:
        for a in pol.chunk(pol.obs(env, K, T, None, dst), G.PROMPTS["release"]):
            t.tick(np.asarray(a, float))
            steps += 1
            if env.q[5] > grasp_open - .1:
                return steps, True
    return steps, False


GRID_KINDS = ("brick_2x2", "brick_2x4", "brick_1x2", "brick_1x4", "brick_1x2_tall", "plate_2x4", "plate_2x2",
              "curved_2x3")


def grid_cells(step=.04, reach=(.14, .40), y_max=.24, x_min=.08, reps=2, shift=0.0):
    """Brick positions on a regular grid over the reachable table; each cell gets `reps` trials with different
    kinds (cycled) and yaws. shift (m, e.g. .02): the grid moved by half a cell in x and y with its own seeds
    (9,950,000+): a held-out grid for policies post-trained on the failed cells of the plain one."""
    cells, k = [], 0
    seed0 = 9_950_000 if shift else 9_900_000
    for x in np.arange(x_min + shift, reach[1] + 1e-9, step):
        for y in np.arange(-y_max + shift, y_max + 1e-9, step):
            if reach[0] <= np.hypot(x, y) <= reach[1]:
                for r_ in range(reps):
                    cells.append((round(float(x), 3), round(float(y), 3), GRID_KINDS[k % len(GRID_KINDS)], seed0 + k))
                    k += 1
    return cells


def prepare_grid(env, x, y, kind, seed, plates_on=True):
    """Real-rig look, one upright target brick at (x, y), the three real plates at today's spots (pink pulled 3 cm
    inward onto the sim table); release target = the nearest reachable plate. plates_on=False: the plates are
    'invisible' drop spots (no geometry, not drawn), so cells under a plate are evaluated too."""
    from src.sim.geometry import footprint
    from src.sim.ik_teacher import Teacher
    from src.sim.real_align import paint_real_appearance
    from src.sim.twin_render import TRAIN_COLORS, twin_cfg
    r = np.random.default_rng(seed)
    cfg = twin_cfg(seed, cam_mode="wide")
    cfg["table_markers"] = True
    cfg["background"] = {"random": True, "wall_probability": 0.7}
    cfg["bins"]["prefill_probability"] = 0.0
    plates = [((.236, -.246), (.93, .47, .66)), ((.40, -.029), (.25, .72, .85)), ((.246, .219), (.35, .74, .36))]
    bins = [{"kind": "plate" if plates_on else "invisible", "xy": list(xy), "radius": .09, "rim": .024, "color": list(c)}
            for xy, c in plates]
    col = list(TRAIN_COLORS)[int(r.integers(len(TRAIN_COLORS)))]
    cfg["scene_spec"] = {"bricks": [{"kind": kind, "color": list(TRAIN_COLORS[col]), "xy": [x, y],
                                     "yaw": float(r.uniform(-np.pi, np.pi))}], "bins": bins}
    env.cfg = cfg
    env.reset(seed=seed, options={"task": 4})
    paint_real_appearance(env, seed)
    t = Teacher(env)
    t.record = False
    info = {"seed": seed, "kind": kind, "pose": "upright", "x": x, "y": y}
    ctx = dict(r=r, real={"bins": ["kalas"] * 3}, poses={}, t=t, brick=None, info=info)
    b = env.rnd.bricks[0]
    pb = env.brick_position(b.name)
    if plates_on and any(np.linalg.norm(pb[:2] - np.asarray(xy)) < .09 + .03 for xy, _ in plates):
        info["fail"] = "under a plate"
        return ctx
    tz = float(pb[2] + footprint(env, b)["vertical_extent"])
    yw = jaw_yaw(env, t, b)
    g = G._hover_goal(t, pb, tz, yw)
    if g is None:
        info["fail"] = "hover unreachable"
        return ctx
    dest = min(sorted(env.rnd.bins), key=lambda n: np.linalg.norm(env.rnd.bins[n][:2] - pb[:2]))
    ctx.update(brick=b, p=pb, top_z=tz, yaw=yw, goal=g, dest=dest)
    info["dest"] = dest
    return ctx


def jaw_yaw(env, t, b):
    return G.jaw_yaw(env, t, b)


def eval_trial(env, pol, seed, scene, mode, ctx=None):
    from src.sim.ik_teacher import min_jerk
    ctx = ctx or G.prepare_trial(env, seed, scene)
    out = dict(ctx["info"], mode=mode, scene=scene)
    if ctx["brick"] is None:
        out["skip"] = True
        return out
    r, t = ctx["r"], ctx["t"]
    brick, p, top_z, yaw, goal, dest = (ctx[k] for k in ("brick", "p", "top_z", "yaw", "goal", "dest"))
    tc = env.cfg["teacher"]
    grasp_open, closed = float(tc["grasp_open"]), float(env.cfg["robot"]["closed"])
    K, T = env.camera_calibration("top")
    src = p[:2].copy()
    try:
        home = np.asarray(env.cfg["robot"]["home"], float)
        q0 = home + np.r_[r.normal(0, .04, 5), 0]
        q0[5] = grasp_open
        t.follow_joint_route(t.joint_route(env.q, q0))
        t.hold(q0, 4)
        # ---- to the brick
        if mode == "vla":
            out["nav_pick_steps"] = run_nav(env, t, pol, G.PROMPTS["nav_pick"], K, T, src=src)
        else:
            G._approach(t, p, top_z, goal, yaw, grasp_open)
        out["nav_pick_err_mm"] = round(1000 * float(np.linalg.norm(env.xyz[:2] - goal[:2])), 1)
        out["nav_pick_dz_mm"] = round(1000 * float(env.xyz[2] - goal[2]), 1)
        # ---- grasp
        z0 = float(env.brick_position(brick.name)[2])
        out["grasp_steps"], zc = run_grasp(env, t, pol, brick, top_z, K, T, src)
        out["close_z_mm"] = None if zc is None else round(1000 * zc, 1)
        lift = float(env.brick_position(brick.name)[2]) - z0
        out["grasp_ok"] = bool(lift > .015 and len(t.contacts(brick.name)) == 2)
        out["lift_mm"] = round(1000 * lift, 1)
        if not out["grasp_ok"]:
            return out
        # ---- scripted inspection (as recorded)
        insp = np.asarray(G.REAL_STATION if ctx["real"] is not None else tc.get("inspection_point", [.346, .025, .108]), float)
        speed = tc.get("joint_speed", 2.0)
        tc["joint_speed"] = 1.0
        try:
            t.follow_line(np.r_[env.xyz[:2], max(env.xyz[2], .12)], None, closed, vertical_weight=.008)
            arrived = t.move(insp, None, closed, vertical_weight=.1)
        finally:
            tc["joint_speed"] = speed
        if arrived:
            q = t.command(); q0r = float(q[4]); q[5] = closed
            for goal_roll in (q0r + .5, q0r - .5, q0r):
                a_, b_ = float(q[4]), float(np.clip(goal_roll, *env.limits[4]))
                for s_k in min_jerk(30):
                    q[4] = a_ + s_k * (b_ - a_); t.tick(q)
                t.hold(q, 8)
        if len(t.contacts(brick.name)) < 2:
            out["lost_in_inspection"] = True
            return out
        # ---- to the receptacle
        bxy = np.asarray(env.rnd.bins[dest][:2], float)
        carry = next((h for h in G.CARRIES if G._reachable(t, np.r_[bxy, h], None, .008, tol=.012)), None)
        if carry is None:
            out["skip_place"] = "unreachable"
            return out
        if mode == "vla":
            out["nav_place_steps"] = run_nav(env, t, pol, G.PROMPTS["nav_place"], K, T, dst=bxy, grip=closed)
        else:
            here = env.xyz.copy()
            t.follow_path([[here[0], here[1], carry], [G.VIA_X, here[1], carry], [*bxy, carry]], None, closed,
                          vertical_weight=.008, speed=.2)
        out["nav_place_err_mm"] = round(1000 * float(np.linalg.norm(env.xyz[:2] - bxy)), 1)
        out["held_after_carry"] = len(t.contacts(brick.name)) == 2
        # ---- release
        out["release_steps"], out["released_by_policy"] = run_release(env, t, pol, K, T, bxy)
        if not out["released_by_policy"]:
            q = t.command(); q[5] = .50
            t.hold(q, 15)
        t.hold(t.command(), 30)
        out["placed"] = bool(env.settled_in_bin(brick.name, dest))
        return out
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out


def summarize(rows):
    rows = [x for x in rows if not x.get("skip")]
    n = len(rows)
    if not n:
        return {"trials": 0}
    g = sum(bool(x.get("grasp_ok")) for x in rows)
    placed = sum(bool(x.get("placed")) for x in rows)
    pol_rel = sum(bool(x.get("released_by_policy")) for x in rows)
    nav = [x["nav_pick_err_mm"] for x in rows if "nav_pick_err_mm" in x]
    navp = [x["nav_place_err_mm"] for x in rows if "nav_place_err_mm" in x]
    by_kind = {}
    for x in rows:
        k = by_kind.setdefault(x.get("kind"), [0, 0]); k[0] += 1; k[1] += bool(x.get("grasp_ok"))
    return {"trials": n, "grasp": round(g / n, 3), "placed": round(placed / n, 3),
            "released_by_policy": pol_rel, "nav_pick_err_mm_median": float(np.median(nav)) if nav else None,
            "nav_place_err_mm_median": float(np.median(navp)) if navp else None,
            "grasp_by_kind": {k: f"{v[1]}/{v[0]}" for k, v in by_kind.items()},
            "errors": sum("error" in x for x in rows)}


def evaluate(ckpt, mode, scene, first_seed, trials, device="cpu", log=print):
    env = G.make_env()
    pol = SkillPolicy(ckpt, device)
    rows = []
    try:
        for k in range(trials):
            rows.append(eval_trial(env, pol, first_seed + k, scene, mode))
            x = rows[-1]
            log(f"seed {first_seed + k} {x.get('kind')}/{x.get('pose')}: grasp {x.get('grasp_ok')} placed {x.get('placed')} "
                f"nav {x.get('nav_pick_err_mm')}/{x.get('nav_place_err_mm')} mm {x.get('error', '')}")
    finally:
        env.close()
    s = summarize(rows)
    s["ms_per_chunk_median"] = float(np.median(pol.ms)) if pol.ms else None
    return rows, s


def evaluate_grid(ckpt, mode, cells, device="cpu", log=print, plates_on=True):
    env = G.make_env()
    pol = SkillPolicy(ckpt, device)
    rows = []
    try:
        for x, y, kind, seed in cells:
            ctx = prepare_grid(env, x, y, kind, seed, plates_on=plates_on)
            rows.append(eval_trial(env, pol, seed, "grid", mode, ctx=ctx))
            r_ = rows[-1]
            log(f"grid ({x:.2f},{y:+.2f}) {kind}: grasp {r_.get('grasp_ok')} placed {r_.get('placed')} {r_.get('fail', '')}{r_.get('error', '')}")
    finally:
        env.close()
    s = summarize(rows)
    s["ms_per_chunk_median"] = float(np.median(pol.ms)) if pol.ms else None
    return rows, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=("ik", "vla"), default="ik")
    ap.add_argument("--scene", choices=("real", "lab"), default="real")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows, s = evaluate(a.ckpt, a.mode, a.scene, a.first_seed or SEED_EVAL[a.scene], a.trials, a.device)
    print(json.dumps(s, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": s, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
