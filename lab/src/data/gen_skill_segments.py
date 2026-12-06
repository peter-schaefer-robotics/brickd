"""Peter's s4 recipe for our pick-X / put-O task: short skill segments recorded from the scripted teacher.

s4 (`IntelHack/so101-sorter-policies/grasp_release_smolvla_v4`) is a plain SmolVLA trained on ~2 s grasp and release
segments that start from a canonical pose (5.5 cm over the brick / carry height over the box), hand camera only, 6
joints in radians, nominal physics. It worked on the real arm with IK doing the approach and the carry. This
generator records the same two segments in OUR scenes (`SO101Env`, plates/bowls/boxes, our bricks) plus the two moves
IK did for s4, so a policy can be trained with or without the IK navigator:

  nav_pick   home (+-0.04 rad per joint) -> high over the X brick -> 5.5 cm over its top        'move above the brick at the green crosshair'
  grasp      start 5.5 cm over the top, offset N(0,6 mm) xy, U(-4,+6) mm z, yaw N(0,.05) (unrecorded; 25 %: N(0,12 mm)
             capped 2 cm, U(-4,+10) mm z, retry/correction demos);
             recorded: correct to the exact hover, descend, close, lift 5.6 cm                   'grasp the brick below the gripper'   (s4's prompt)
  (inspect)  scripted and UNRECORDED: in front of the inspect camera, wrist roll sweep
  nav_place  from the inspection pose: up to carry height, in to x 22.5 cm, over the O bin      'carry the brick above the blue-circled bin'
  release    start at carry height over the bin + N(0,6 mm) (end of nav_place);
             recorded: down to rim + 4.5 cm, open to grasp_open, back up                       'release the brick into the box'      (s4's prompt)

Every frame stores the hand camera (256x192 JPEG q90, RGB, as s4) and the canonical z=0 top-down view (256x256 JPEG,
docs/TOPDOWN_CONVENTION.md) with the green X on the brick during nav_pick/grasp and the blue O on the bin during
nav_place/release, so "hand only" vs "hand + top" is a training-time choice. State = measured joints, action = the
commanded joint target after that frame (radians, sim convention). A segment is kept only if it succeeded.

Scenes (--scene):
  lab   our randomized training scene (edge bins: plates/bowls/boxes), yellow Menagerie arm as in Peter's sim;
        inspection at the lab's inspect camera
Brick kinds (both scenes): TARGET_KINDS, with the 1x2, slim 1x4 and 2x2 plate s4 never saw (owner 2026-12-06).
  real  the owner's rig look (real camera poses with training jitter, white arm, light table, ArUco-like paper
        sheets, random room) with receptacles and bricks EVERYWHERE the arm reaches (owner 2026-12-06): 2-4
        receptacles (KALAS plates 30 %, flat plates 15 %, bowls 20 %, place spots = only the blue circle 25 %, boxes
        10 %; random colours) at 16-41 cm from the base over +-115 deg, 2-8 bricks studs up at 13-41 cm, 0-4 more
        lying beyond reach; 40 % of scenes with 1-3 bricks already in receptacles (half in the target one);
        random target and receptacle; scripted inspection at the real station pose (25.6, 30.2,
        11.8) cm

    python -m src.data.gen_skill_segments --trials 4 --out /tmp/segs            # local check (pickles)
    python -m src.data.gen_skill_segments --to-lerobot /tmp/segs /tmp/ds_segs     # LeRobot v3 dataset (needs lerobot)
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

HAND_SIZE = (256, 192)          # (w, h) as s4
TOP_SIZE = 256
PROMPTS = {
    "nav_pick": "move above the brick at the green crosshair",
    "grasp": "grasp the brick below the gripper",
    "nav_place": "carry the brick above the blue-circled bin",
    "release": "release the brick into the box",
}
SKILLS = tuple(PROMPTS)
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HOVER = 0.055                   # m over the brick top (s4's start)
CARRIES = (0.14, 0.12, 0.10, 0.08)
VIA_X = 0.225
KINDS_SKIP = ("novel",)


def _jpeg(img, size):
    return cv2.imencode(".jpg", cv2.resize(img, size, interpolation=cv2.INTER_AREA)[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def render_raw(env, cam):
    r = env.renderer
    r.update_scene(env.data, camera=cam)
    return r.render().copy()


def top_view(top_rgb, K, T, src_xy=None, dst_xy=None):
    """Canonical z=0 top-down view (480 px, docs/TOPDOWN_CONVENTION.md) with the green X / blue O at true xy."""
    from src.sim.real_align import annotate_top_source_goal, warp_top_down, world_to_topdown_pixel
    top = warp_top_down(top_rgb, K, T)
    return annotate_top_source_goal(top, src_uv=None if src_xy is None else world_to_topdown_pixel(src_xy),
                                    dst_uv=None if dst_xy is None else world_to_topdown_pixel(dst_xy))


def encode_frame(hand_rgb, top480, blur=0.0):
    """Training storage: hand 256x192 and top 256x256, INTER_AREA, JPEG q90 (then LeRobot AV1 at build time)."""
    if blur > 0:
        hand_rgb = cv2.GaussianBlur(hand_rgb, (0, 0), blur)
    return {"wrist": _jpeg(hand_rgb, HAND_SIZE), "top": _jpeg(top480, (TOP_SIZE, TOP_SIZE))}


def decode_jpeg(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()


class Recorder:
    """Wraps Teacher.tick: renders hand + top-down before each tick, stores the commanded target after it."""

    def __init__(self, env, teacher):
        self.e, self.t = env, teacher
        self.seg = None
        self.src_xy = self.dst_xy = None
        self._tick = teacher.tick
        teacher.tick = self.tick
        teacher.record = False
        self.top_K, self.top_T = env.camera_calibration("top")

    def render(self, cam):
        r = self.e.renderer
        r.update_scene(self.e.data, camera=cam)
        return r.render().copy()

    def frame(self):
        top = top_view(self.render("top"), self.top_K, self.top_T, self.src_xy, self.dst_xy)
        row = encode_frame(self.render("wrist"), top, float(self.e.cfg.get("hand_blur_sigma", 0.0)))
        row["state"] = self.e.q.astype(np.float32)
        return row

    def tick(self, q, local=False):
        if self.seg is None:
            return self._tick(q, local)
        row = self.frame()
        self._tick(q, local)
        self.seg["frames"].append(row)
        self.seg["actions"].append(self.t.last_command.astype(np.float32).copy())

    def start(self, skill):
        if REC_SKILLS is not None and skill not in REC_SKILLS:
            self.seg = None
            return
        self.seg = {"skill": skill, "prompt": PROMPTS[skill], "frames": [], "actions": []}

    def stop(self, ok, **meta):
        seg, self.seg = self.seg, None
        if not ok or seg is None or len(seg["frames"]) < 8:
            return None
        seg["actions"] = np.asarray(seg["actions"], np.float32)
        seg.update(meta)
        return seg


def _reachable(t, xyz, yaw, vertical, tol=.006):
    q, cost = t.solve(np.asarray(xyz, float), yaw, vertical_weight=vertical)
    return cost < .03 and t.position_error(q, xyz) < tol and not t.self_collides(q)


def _hover_goal(t, p, top_z, yaw):
    """s4's start: 5.5 cm over the top, up to 3 cm lower where the arm cannot reach that high (pipeline.py)."""
    for h in (HOVER, HOVER - .01, HOVER - .02, HOVER - .03):
        g = np.r_[p[:2], top_z + h]
        if _reachable(t, g, yaw, .025):
            return g
    return None


def _approach(t, p, top_z, goal, yaw, grip):
    """Peter's approach: high over the brick (clear of neighbours), then a straight line down to the hover."""
    r = max(float(np.linalg.norm(p[:2])), 1e-6)
    for clear, inward in ((.10, 0.), (.08, 0.), (.10, .06), (.08, .06), (.065, .06), (.065, .09)):
        above = np.r_[p[:2] * max(r - inward, .05) / r, top_z + clear]
        if clear > goal[2] - top_z and _reachable(t, above, yaw, .025):
            t.move(above, yaw, grip, vertical_weight=.025)
            return t.follow_line(goal, yaw, grip, vertical_weight=.025, speed=.2)
    return t.move(goal, yaw, grip, vertical_weight=.025)


REAL_STATION = (0.256, 0.302, 0.118)          # the real inspection station (station_capture 2026-12-05)
# Owner 2026-12-06: more 2x1, slim and 4x2 bricks (s4 never saw 1x2 / 1x4 / 2x2 plates; it missed the real blue 1x2)
TARGET_KINDS = (("brick_2x2", .19), ("brick_2x4", .19), ("brick_1x2", .14), ("brick_1x2_tall", .07), ("brick_1x4", .12),
                ("plate_2x4", .06), ("plate_2x2", .06), ("slope_2x2", .05), ("curved_2x2", .04), ("curved_2x3", .04),
                ("curved_2x4", .04))
CLUTTER_KINDS = tuple(k for k, _ in TARGET_KINDS)


RECEPTACLES = (  # kind, weight, (inner radius range m), rim height above the base m   (owner 2026-12-06: bowls, place spots,
                #  plates, everywhere the arm reaches)
    ("kalas", .30, (.088, .093), .024),        # IKEA KALAS plate (the real ones)
    ("plate", .15, (.050, .066), .006),        # flat plate
    ("bowl", .20, (.055, .063), .046),
    ("invisible", .25, (.050, .066), 0.),      # only the blue circle on the table
    ("box", .10, (.090, .090), .021),          # walled box (inner half from sim_env.yaml)
)
BIN_COLORS = ((0.93, 0.47, 0.66), (0.25, 0.72, 0.85), (0.35, 0.74, 0.36), (0.85, 0.85, 0.85), (0.95, 0.95, 0.93),
              (0.30, 0.40, 0.85), (0.95, 0.80, 0.30), (0.75, 0.30, 0.25))
REACH = (0.13, 0.41)                            # m from the base: bricks and receptacles anywhere in here
TABLE = ((0.0, 0.53), (-0.27, 0.27))            # table top (sim_env table box), keep everything on it


def load_focus(scene):
    """scene 'focus' or 'focus:<name>' -> configs/skill_focus/<name>.json (scripts/make_skill_focus.py), else None."""
    if not scene.startswith("focus"):
        return None
    import json
    name = scene.split(":", 1)[1] if ":" in scene else "grabplus_v1"
    return json.loads((Path(__file__).resolve().parents[2] / "configs" / "skill_focus" / f"{name}.json").read_text())


def real_scene(seed, focus=None):
    """(cfg, scene_spec, meta): the real rig's look with receptacles and bricks everywhere the arm reaches.
    focus (load_focus): the first target brick is a post-train focus brick, its kind drawn from focus['kinds'] and its
    spot near a failed grid cell (p_hot, N(0, sigma)) or anywhere in reach (p_far of it at r = focus['far']); the rest
    of the scene as usual. Without focus the random stream is untouched (scenes stay seed-identical)."""
    from src.sim.twin_render import TRAIN_COLORS, twin_cfg
    r = np.random.default_rng([seed, 4242])
    cfg = twin_cfg(seed, cam_mode="wide")
    cfg["table_markers"] = True
    cfg["background"] = {"random": True, "wall_probability": 0.7}   # the hand camera sees the room past the table
    cfg["bins"]["prefill_probability"] = 0.0

    def on_table(xy, margin):
        return TABLE[0][0] + margin < xy[0] < TABLE[0][1] - margin and abs(xy[1]) < TABLE[1][1] - margin

    def polar(lo, hi):
        rad, ang = r.uniform(lo, hi), r.uniform(-np.deg2rad(115), np.deg2rad(115))
        return np.r_[rad * np.cos(ang), rad * np.sin(ang)]

    bins, discs = [], []                         # discs: (xy, keep-out radius)
    kinds, w, radii, rims = zip(*RECEPTACLES)
    for _ in range(int(r.integers(2, 5))):
        k = int(r.choice(len(kinds), p=np.asarray(w) / sum(w)))
        rad = float(r.uniform(*radii[k]))
        for _try in range(80):
            xy = polar(REACH[0] + .03, REACH[1])
            if on_table(xy, rad * .6) and all(np.linalg.norm(xy - c) > rad + cr + .02 for c, cr in discs):
                kind = {"kalas": "plate"}.get(kinds[k], kinds[k])
                bins.append({"kind": kind, "xy": xy.tolist(), "radius": rad, "rim": rims[k],
                             "color": list(BIN_COLORS[int(r.integers(len(BIN_COLORS)))]), "type": kinds[k]})
                discs.append((xy, rad + (.03 if kinds[k] == "box" else 0.)))
                break
    cols = list(TRAIN_COLORS)
    ks, ps = zip(*TARGET_KINDS)
    bricks, targets = [], []

    def focus_xy():
        hot = focus["hot_cells"]
        if r.random() < focus["p_hot"]:
            w = np.asarray([h[2] for h in hot], float)
            h = hot[int(r.choice(len(hot), p=w / w.sum()))]
            return np.asarray(h[:2], float) + r.normal(0, focus["sigma"], 2)
        return polar(*focus["far"]) if r.random() < focus["p_far"] else polar(*REACH)

    def put(lo, hi, gap, target, focused=False):
        if focused:
            fk, fw = zip(*focus["kinds"].items())
            kind = str(r.choice(fk, p=np.asarray(fw) / sum(fw)))
        else:
            kind = str(r.choice(ks, p=np.asarray(ps) / sum(ps)))
        from src.sim.duplo import SHAPES
        half = float(np.linalg.norm(SHAPES[kind].size[:2]) / 2)
        tight = r.random() < (focus["p_tight"] if focused else .35)   # owner: close to the boxes / other bricks / obstacles
        gap = float(r.uniform(.004, .012)) if tight else gap
        for _try in range(150 if tight else 80):
            xy = focus_xy() if focused else polar(lo, hi)
            if tight and discs:                   # right next to a random receptacle or brick
                c, cr = discs[int(r.integers(len(discs)))]
                ang = r.uniform(0, 2 * np.pi)
                xy = c + (cr + half + gap + r.uniform(0, .006)) * np.r_[np.cos(ang), np.sin(ang)]
                if not lo <= np.linalg.norm(xy) <= hi:
                    continue
            if on_table(xy, .02) and all(np.linalg.norm(xy - c) > cr + half + gap for c, cr in discs):
                col = cols[int(r.integers(len(cols)))]
                if target:
                    targets.append(len(bricks))
                bricks.append({"kind": kind, "color": list(TRAIN_COLORS[col]), "color_name": col, "xy": xy.tolist(),
                               "yaw": float(r.uniform(-np.pi, np.pi)), "tight": bool(tight)})
                discs.append((xy, half))
                return True
        return False
    focus_idx = None
    if focus is not None:                        # the post-train target first, so it gets its spot
        focus_idx = 0 if put(*REACH, .02, True, focused=True) else None
    for _ in range(int(r.integers(2, 9))):       # bricks everywhere in reach
        put(*REACH, .02, True)
    for _ in range(int(r.integers(0, 5))):       # and some lying around beyond it
        put(REACH[1], .58, .02, False)
    fills = []
    if r.random() < P_FILLED and any(b["type"] != "invisible" for b in bins):
        for _ in range(int(r.integers(1, 4))):   # bricks that will be moved into receptacles after the reset
            n0 = len(bricks)
            put(REACH[1], .58, .02, False)
            if len(bricks) > n0:
                fills.append(n0)
    spec = {"bricks": [{k: b[k] for k in ("kind", "color", "xy", "yaw")} for b in bricks],
            "bins": [{k: b[k] for k in ("kind", "xy", "radius", "rim", "color")} for b in bins]}
    return cfg, spec, {"targets": targets, "colors": [b["color_name"] for b in bricks], "bins": [b["type"] for b in bins],
                       "tight": [b["tight"] for b in bricks], "fills": fills, "focus": focus_idx}



P_WIDE_START = .25                              # share of grasp demos with ~2x Peter's start offset (retries)
P_FILLED = .40                                  # share of real-rig scenes with 1-3 bricks already in receptacles


def fill_receptacles(env, r, real, prefer=None):
    """Move the scene's 'fill' bricks into random real receptacles (bowls, plates, boxes; not bare spots), half of
    them into `prefer` when given, then let them settle. Bricks in a receptacle are never targets (unsorted)."""
    import mujoco as mj
    m, d = env.model, env.data
    names = [n for n in sorted(env.rnd.bins) if real["bins"][int(n.split("_")[-1])] != "invisible"]
    if not real.get("fills") or not names:
        return 0
    for i in real["fills"]:
        name = f"brick_{i}"
        rb = prefer if prefer in names and r.random() < .5 else names[int(r.integers(len(names)))]
        spec = env.rnd.bin_specs[rb]
        c = env.bin_position(rb)[:2]
        inner = max(float(spec.get("radius", .05)) - .035, .005) if spec["kind"] == "bowl" else .03
        a, rad = r.uniform(0, 2 * np.pi), r.uniform(0, inner)
        adr = m.jnt_qposadr[m.joint(name + "_free").id]
        brick = next(b for b in env.rnd.bricks if b.name == name)
        d.qpos[adr:adr + 3] = [c[0] + rad * np.cos(a), c[1] + rad * np.sin(a), .004 + brick.size[2] / 2 + .004]
        d.qvel[m.jnt_dofadr[m.joint(name + "_free").id]:][:6] = 0
    mj.mj_forward(m, d)
    for _ in range(15):
        env.step(env.q, observe=False)
    return len(real["fills"])


# Grasp height. 'teacher' = the lab teacher's (TCP grasp_dz above the bounding-box centre: 17.5 mm on an upright
# 2x2, 6 mm under its top; GRAB+ trained on it closed ever higher and the bricks slipped out after the lift).
# 'low' (owner 2026-12-06) = like Peter's s4 demos: TCP 13 mm under the brick's top (s4 closes at ~11 mm on a 2x2),
# never below 7.8 mm (the teacher's plate height, jaws clear of the table).
GRASP_MODE = os.environ.get("SO101_GRASP_MODE", "teacher")
# 'calm' teacher (owner 2026-12-06, after GRAB+ on the real arm was "aggressive / fast / random moves in between",
# dropped "too low"): no 2 cm retry starts, the sag aim measured by an UNRECORDED probe so the recorded descent is one
# straight line at 0.10 m/s (no corrective hops), jaws closed on a 15-frame ramp, lift at 0.10 m/s, release at rim + 8 cm
# (was 4.5). SO101_SKILLS
# limits which pieces are recorded (the others still run, unrecorded and unrendered).
CALM = os.environ.get("SO101_CALM") == "1"
REC_SKILLS = set(filter(None, os.environ.get("SO101_SKILLS", "").split(","))) or None


def grasp_point(p, top_z, kind):
    from src.sim.duplo import grasp_dz
    if GRASP_MODE == "low":
        # top_z is the STUD top (body + 4.7 mm), so top - 13 mm closed at ~10.8 mm on a standard brick, about s4's own
        # height (owner 2026-12-06 09:xx "s4-low doesn't grab low enough"). Env overrides for the deeper variant.
        return np.r_[p[:2], max(top_z - float(os.environ.get("SO101_LOW_DZ", .013)),
                                float(os.environ.get("SO101_LOW_FLOOR", .0078)))]
    return p + [0, 0, grasp_dz(kind)]


P_SIDE, P_FLIP = .25, .08                       # owner 2026-12-06: bricks lying on their side (and upside down)


def lay_bricks(env, r, p_side=P_SIDE, p_flip=P_FLIP):
    """Turn some bricks onto a side (studs sideways) or upside down, then let them settle. Returns {name: pose}."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    m, d, poses = env.model, env.data, {}
    for b in env.rnd.bricks:
        u = r.random()
        if u >= p_side + p_flip:
            continue
        adr = m.jnt_qposadr[m.joint(b.name + "_free").id]
        w, x, y, z = d.qpos[adr + 3:adr + 7]
        side = u < p_side
        turn = Rotation.from_euler("x", (90 if r.random() < .5 else -90) if side else 180, degrees=True)
        q = (Rotation.from_quat([x, y, z, w]) * turn).as_quat()
        d.qpos[adr + 2] = (b.size[1] if side else b.size[2]) / 2 + .003
        d.qpos[adr + 3:adr + 7] = [q[3], q[0], q[1], q[2]]
        d.qvel[m.jnt_dofadr[m.joint(b.name + "_free").id]:][:6] = 0
        poses[b.name] = "side" if side else "upside_down"
    if poses:
        mj.mj_forward(m, d)
        for _ in range(12):
            env.step(env.q, observe=False)
    return poses


def jaw_yaw(env, t, brick):
    """Yaw of the brick's long horizontal axis (the jaws close across the short side, Peter's true_node rule);
    profiled bricks (slopes, curves) keep the teacher's rule; square footprints may flip by 90 deg to clear obstacles."""
    if brick.kind.startswith(("slope", "curved")):
        yaw = float(t.grasp_target_yaw(brick))
    else:
        R = env.data.body(brick.name).xmat.reshape(3, 3)
        flat = sorted((k for k in range(3) if abs(R[2, k]) < .5), key=lambda k: -brick.size[k])
        k = flat[0] if flat else 0
        yaw = float(np.arctan2(R[1, k], R[0, k]))
    try:
        p = env.brick_position(brick.name)
        yaw = float(t.grasp_yaw(brick, p, yaw, float(env.cfg["teacher"]["grasp_open"]), HOVER))
    except Exception:
        pass
    return yaw


def prepare_trial(env, seed, scene="lab"):
    """Scene `seed` reset and the trial's target chosen exactly as for recording. Returns a dict with r (the trial's
    RNG, to be consumed further by the caller), t (Teacher), brick, p, top_z, yaw, goal (s4 hover), dest, info, poses,
    real; on failure info["fail"] is set and brick is None."""
    from src.sim.geometry import footprint, safe_on_table, unsorted
    from src.sim.ik_teacher import Teacher

    r = np.random.default_rng(seed + 7_000_001)
    real = None
    focus = load_focus(scene)
    if scene == "real" or focus is not None:
        from src.sim.real_align import paint_real_appearance
        cfg, spec, real = real_scene(seed, focus)
        cfg["scene_spec"] = spec
        env.cfg = cfg
        env.reset(seed=seed, options={"task": 4})
        paint_real_appearance(env, seed)
    else:
        env.reset(seed=seed, options={"task": 4, "brick_count": int(r.integers(2, 6))})
    poses = lay_bricks(env, r)
    t = Teacher(env)
    t.record = False                           # frames are taken by Recorder / the evaluator, not the teacher
    ctx = dict(r=r, real=real, poses=poses, t=t, brick=None, info={"seed": seed})
    info = ctx["info"]
    cands = [b for b in unsorted(env) if safe_on_table(env, b) and not b.prefill
             and not any(k in b.kind for k in KINDS_SKIP) and b.kind != "duplo"]
    if not cands or not env.rnd.bins:
        info["fail"] = "no candidate brick or bin"
        return ctx
    if real is not None:                       # targets: the bricks within reach
        cands = [b for b in cands if int(b.name.split("_")[-1]) in real["targets"]]
        if not cands:
            info["fail"] = "no target in the grasp area"
            return ctx
    order = [cands[k] for k in r.permutation(len(cands))]
    if real is not None and real.get("focus") is not None:     # post-train scenes: the focus brick first
        order.sort(key=lambda b: int(b.name.split("_")[-1]) != real["focus"])
    for b in order:   # the first target whose s4 start the arm can reach
        pb = env.brick_position(b.name)
        tz = float(pb[2] + footprint(env, b)["vertical_extent"])
        yw = jaw_yaw(env, t, b)
        g = _hover_goal(t, pb, tz, yw)
        if g is not None:
            ctx.update(brick=b, p=pb, top_z=tz, yaw=yw, goal=g)
            break
    if ctx["brick"] is None:
        info["fail"] = "hover unreachable"
        return ctx
    brick = ctx["brick"]
    dest = str(r.choice(sorted(env.rnd.bins)))
    ctx["dest"] = dest
    if real is not None:
        info["filled"] = fill_receptacles(env, r, real, prefer=dest)
        info["bin_type"] = real["bins"][int(dest.split("_")[-1])]
        info["tight"] = real["tight"][int(brick.name.split("_")[-1])]
    if real is not None and real.get("focus") is not None:
        info["focus_target"] = int(brick.name.split("_")[-1]) == real["focus"]
    info.update(kind=brick.kind, pose=poses.get(brick.name, "upright"), dest=dest,
                spec=env.rnd.bin_specs.get(dest, {}).get("kind"))
    return ctx


def record_trial(env, seed, *, inspect=True, scene="lab"):
    """One pick-X/put-O trial on scene `seed`; returns (segments, info). Segments that failed are not returned."""
    from src.sim.duplo import grasp_dz

    ctx = prepare_trial(env, seed, scene)
    r, t, info, poses = ctx["r"], ctx["t"], ctx["info"], ctx["poses"]
    rec = Recorder(env, t)
    c, tc = env.cfg, env.cfg["teacher"]
    grasp_open, closed = float(tc["grasp_open"]), float(c["robot"]["closed"])
    segs = []
    if ctx["brick"] is None:
        return segs, info
    brick, p, top_z, yaw, goal, dest, real = (ctx[k] for k in ("brick", "p", "top_z", "yaw", "goal", "dest", "real"))
    try:
        meta = dict(seed=seed, kind=brick.kind, pose=poses.get(brick.name, "upright"), dest=dest, scene=scene)
        rec.src_xy, rec.dst_xy = p[:2].copy(), None

        # ---- nav_pick: from a varied parked pose to the exact hover -------------------------------------------
        home = np.asarray(c["robot"]["home"], float)
        q0 = home + np.r_[r.normal(0, .04, 5), 0]
        q0[5] = grasp_open
        t.follow_joint_route(t.joint_route(env.q, q0))
        t.hold(q0, 4)
        rec.start("nav_pick")
        ok = _approach(t, p, top_z, goal, yaw, grasp_open)
        ok = ok and np.linalg.norm(env.xyz[:2] - goal[:2]) < .012
        s = rec.stop(ok, **meta)
        if s:
            segs.append(s)
        if not ok:                                 # the approach got lost: go to the hover unrecorded, still record the grasp
            t.move(goal, yaw, grasp_open, vertical_weight=.025)

        # ---- grasp: Peter's recipe -----------------------------------------------------------------------------
        if not CALM and r.random() < P_WIDE_START:   # owner 2026-12-06: retry/correction demos, starts up to ~2 cm off
            off = np.r_[np.clip(r.normal(0, .012, 2), -.02, .02), r.uniform(-.004, .010)]
            info["wide_start"] = True
        else:                                      # Peter's s4 starts
            off = np.r_[r.normal(0, .006, 2), r.uniform(-.004, .006)]
        t.follow_line(goal + off, yaw + r.normal(0, .05), grasp_open, vertical_weight=.025, speed=.1)   # varied start, unrecorded
        if np.linalg.norm(env.xyz - goal) > .03:
            info["fail"] = f"start: hand {1000 * np.linalg.norm(env.xyz - goal):.0f} mm from the hover"
            return segs, info
        gp = grasp_point(p, top_z, brick.kind)
        weight = .055
        for w in (.055, .035, .020):
            q, _ = t.solve(gp, yaw, vertical_weight=w, iterations=50)
            if t.position_error(q, gp) < .006 and not t.arm_collides(q, env.model.body(brick.name).id):
                weight = w
                break
        if CALM:                                   # unrecorded probe: the loaded arm's sag 3 cm above the grasp point
            start_xyz = env.xyz.copy()
            pre = gp + [0, 0, .03]
            t.follow_line(pre, yaw, grasp_open, vertical_weight=weight, speed=.1, tolerance=.012)
            sag = env.xyz[:2] - pre[:2]
            if np.linalg.norm(sag) > .012:
                sag = sag / np.linalg.norm(sag) * .012
            t.follow_line(start_xyz, yaw + 0., grasp_open, vertical_weight=.025, speed=.1, tolerance=.012)
        rec.start("grasp")
        t.move(goal, yaw, grasp_open, vertical_weight=.025)                                 # correct
        # Sag servo (as Peter's sorter): 3 cm above the grasp point and again at it, aim past it by the remaining
        # horizontal error (the loaded arm hangs up to ~1 cm short far out, which closed the jaws beside the brick).
        # Each correction is capped; the sag shrinks lower down, so the offset found above is halved for the descent.
        def servo(target, cap, n=2):
            aim = target.copy()
            for _ in range(n):
                err = env.xyz[:2] - target[:2]
                if np.linalg.norm(err) < .002:
                    break
                step = -err if np.linalg.norm(err) < cap else -err / np.linalg.norm(err) * cap
                aim[:2] += step
                t.follow_line(aim, yaw, grasp_open, vertical_weight=weight, speed=.1, tolerance=.012)
            return aim
        if CALM:                                   # one straight recorded descent to the sag-corrected grasp point
            low = gp.copy()
            low[:2] -= sag * .5
            ok = t.follow_line(low, yaw, grasp_open, vertical_weight=weight, speed=.10, tolerance=.012)
        else:
            pre = gp + [0, 0, .03]
            t.follow_line(pre, yaw, grasp_open, vertical_weight=weight, speed=tc.get("descent_speed"), tolerance=.012)
            aim = servo(pre, .012)
            low = gp.copy()
            low[:2] += (aim[:2] - pre[:2]) * .5
            ok = t.follow_line(low, yaw, grasp_open, vertical_weight=weight, speed=tc.get("descent_speed"), tolerance=.012)
            low = servo(np.r_[gp[:2], low[2]], .006)
        ok = ok or float(np.linalg.norm(env.xyz - gp)) < .012
        info["descent"] = bool(ok)
        info["sag_mm"] = round(1000 * float(np.linalg.norm(low[:2] - gp[:2])), 1)
        if ok:
            if CALM:                               # ramped close over 15 frames (0.5 s) instead of one step to `closed`
                q = t.command(); g0 = float(q[5])  # (a learned one-frame close made the real STS3215 slam shut)
                for k in range(1, 16):
                    q[5] = g0 + (closed - g0) * k / 15
                    t.tick(q)
            t.close_on(brick, closed)
            ok = len(t.contacts(brick.name)) == 2
        z0 = float(env.brick_position(brick.name)[2])
        if ok:
            t.follow_line(env.xyz + [0, 0, .056], None, closed, vertical_weight=.012, speed=.10 if CALM else None)
            q = t.command(); q[5] = closed
            t.hold(q, 6)
            ok = len(t.contacts(brick.name)) == 2 and env.brick_position(brick.name)[2] > z0 + .04
        s = rec.stop(ok, **meta)
        if s:
            segs.append(s)
        if not ok:
            info["fail"] = (f"grasp: contacts {len(t.contacts(brick.name))}, jaw {float(env.q[5]):+.2f}, brick up "
                            f"{1000 * (float(env.brick_position(brick.name)[2]) - z0):.0f} mm, tcp {np.round(100 * env.xyz, 1)} cm, "
                            f"brick at {np.round(100 * p[:2], 1)} cm r {100 * np.linalg.norm(p[:2]):.0f}")
            return segs, info

        # ---- scripted inspection, unrecorded --------------------------------------------------------------------
        if inspect and not CALM:                   # calm data: grasp + release only, no station (it only drops bricks)
            insp = np.asarray(REAL_STATION if real is not None else tc.get("inspection_point", [.346, .025, .108]), float) + \
                r.uniform(-1, 1, 3) * np.asarray(tc.get("inspection_jitter_m", [.02, .02, .008]))
            from src.sim.ik_teacher import min_jerk
            speed = tc.get("joint_speed", 2.0)
            tc["joint_speed"] = 1.0                       # a gentle transfer: light 1x2s slipped out at 2 rad/s
            try:
                t.follow_line(np.r_[env.xyz[:2], max(env.xyz[2], .12)], None, closed, vertical_weight=.008)
                arrived = t.move(insp, None, closed, vertical_weight=.1)    # tool kept near vertical: tilted, bricks slid out
            finally:
                tc["joint_speed"] = speed
            if arrived:                                   # wrist roll sweep, min-jerk (the real station turns in steps)
                q = t.command(); q0r = float(q[4]); q[5] = closed
                for goal_roll in (q0r + .5, q0r - .5, q0r + r.uniform(-.4, .4)):   # +-.9 slid bricks out (sim)
                    a, b = float(q[4]), float(np.clip(goal_roll, *env.limits[4]))
                    for s_k in min_jerk(30):
                        q[4] = a + s_k * (b - a); t.tick(q)
                    t.hold(q, 8)
            if len(t.contacts(brick.name)) < 2:
                info["fail"] = "lost during inspection"
                return segs, info

        # ---- nav_place: carry to the O ---------------------------------------------------------------------------
        bxy = np.asarray(env.rnd.bins[dest][:2], float)
        rec.src_xy, rec.dst_xy = None, bxy.copy()
        carry = next((h for h in CARRIES if _reachable(t, np.r_[bxy, h], None, .008, tol=.012)), None)
        if carry is None:
            info["fail"] = "bin unreachable"
            return segs, info
        roff = r.normal(0, .006, 2)
        here = env.xyz.copy()
        rec.start("nav_place")
        path = [[here[0], here[1], carry], [VIA_X, here[1], carry], [*(bxy + roff), carry]]
        ok = t.follow_path(path, None, closed, vertical_weight=.008, speed=.2)
        ok = ok and len(t.contacts(brick.name)) == 2 and np.linalg.norm(env.xyz[:2] - bxy) < .02
        s = rec.stop(ok, **meta, carry=carry)
        if s:
            segs.append(s)
        if not ok:
            info["fail"] = (f"carry: contacts {len(t.contacts(brick.name))}, {1000 * np.linalg.norm(env.xyz[:2] - bxy):.0f} mm "
                            f"off the bin at {np.round(100 * bxy, 1)} cm, carry {100 * carry:.0f} cm")
            return segs, info

        # ---- release: Peter's recipe ----------------------------------------------------------------------------
        rim = float(env.rnd.bin_specs.get(dest, {}).get("rim", .014))
        rec.start("release")
        ok = t.follow_line([*bxy, rim + (.08 if CALM else .045)], None, closed, vertical_weight=.008,
                           speed=.10 if CALM else None)
        q = t.command()
        if CALM:                                   # open on a 10-frame ramp, then hold
            g0 = float(q[5])
            for k in range(1, 11):
                q[5] = g0 + (grasp_open - g0) * k / 10
                t.tick(q)
        q[5] = grasp_open
        t.hold(q, 15)
        t.follow_line([*bxy, carry], None, grasp_open, vertical_weight=.008)
        t.hold(t.command(), 10)
        seg = rec.seg; rec.seg = None                      # settle unrecorded, then judge
        for _ in range(30):
            if env.settled_in_bin(brick.name, dest):
                break
            t.tick(t.command())
        rec.seg = seg
        ok = bool(env.settled_in_bin(brick.name, dest))
        s = rec.stop(ok, **meta, carry=carry)
        if s:
            segs.append(s)
        info["placed"] = ok
        if not ok:
            info["fail"] = "release"
        return segs, info
    except Exception as exc:                               # an IK/physics failure ends the trial, never the worker
        rec.seg = None
        import traceback
        info["fail"] = f"error: {type(exc).__name__}: {exc}"[:200]
        info["trace"] = "".join(traceback.format_exception(exc, limit=-6))[-1500:]
        return segs, info


def make_env():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from src.sim.env import SO101Env
    from src.common import config
    cfg = config()
    cfg["brick"]["kinds"] = dict(TARGET_KINDS)
    return SO101Env(cfg=cfg, dr_profile="nominal", wrist_color_mode="rgb", cameras=("top", "wrist"), gripper_model="rigid")


def record_range(first_seed, trials, out_path=None, log=print, scene="lab"):
    env = make_env()
    segs, infos, t0 = [], [], time.time()
    try:
        for k in range(trials):
            s, info = record_trial(env, first_seed + k, scene=scene)
            segs += s
            info["segments"] = [x["skill"] for x in s]
            infos.append(info)
            log(f"seed {first_seed + k}: {info.get('kind')} -> {info.get('dest')}: {info['segments']} {info.get('fail', 'ok')} "
                f"({time.time() - t0:.0f}s, {sum(len(x['frames']) for x in segs)} frames)")
    finally:
        env.close()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(pickle.dumps({"segments": segs, "infos": infos}))
    return segs, infos


def to_lerobot(segments, root, repo_id, cameras=("wrist", "top")):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES},
                "action": {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}}
    shapes = {"wrist": (3, HAND_SIZE[1], HAND_SIZE[0]), "top": (3, TOP_SIZE, TOP_SIZE)}
    for cam in cameras:
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": shapes[cam], "names": ["channels", "height", "width"]}
    ds = LeRobotDataset.create(repo_id=repo_id, root=root, fps=30, robot_type="so101", features=features,
                               use_videos=True, image_writer_threads=4)
    for seg in segments:
        for f, a in zip(seg["frames"], seg["actions"]):
            row = {"observation.state": f["state"], "action": a, "task": seg["prompt"]}
            for cam in cameras:
                row[f"observation.images.{cam}"] = cv2.imdecode(np.frombuffer(f[cam], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            ds.add_frame(row)
        ds.save_episode()
    ds.finalize()
    return ds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=7_100_000)
    ap.add_argument("--out", default="/tmp/segs")
    ap.add_argument("--to-lerobot", nargs=2, metavar=("PICKLES", "ROOT"))
    ap.add_argument("--skills", default=",".join(SKILLS), help="skills to convert (--to-lerobot)")
    ap.add_argument("--cameras", default="wrist,top")
    ap.add_argument("--scene", default="lab", help="lab | real | focus[:<name>] (configs/skill_focus/<name>.json)")
    a = ap.parse_args()
    if a.to_lerobot:
        keep = set(a.skills.split(","))
        segs = [s for f in sorted(Path(a.to_lerobot[0]).glob("*.pkl")) for s in pickle.loads(f.read_bytes())["segments"]
                if s["skill"] in keep]
        to_lerobot(segs, a.to_lerobot[1], "local/so101_skill_segments", tuple(a.cameras.split(",")))
        print(f"{len(segs)} segments -> {a.to_lerobot[1]}")
        return
    segs, infos = record_range(a.first_seed, a.trials, Path(a.out) / f"segs_{a.scene}_{a.first_seed}.pkl", scene=a.scene)
    from collections import Counter
    print("segments:", Counter(s["skill"] for s in segs), "frames:", sum(len(s["frames"]) for s in segs))
    print("fails:", Counter(i.get("fail", "ok") for i in infos))


if __name__ == "__main__":
    main()
