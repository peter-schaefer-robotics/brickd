"""Peter's path A on the rig: detection and IK around a learned grasp, then IK carry and release.

Ported from `origin/peter-dev` `so101-lab/src/sorter/pipeline.py` (Sorter.survey / approach / demo_start / grasp /
carry / drop_point, Skill.run) without the inspection station, the defect models and the recovery logic:

  survey   top camera: instance masks (YOLO11n-seg; ground-truth masks in sim) minus the arm's own pixels (mirror
           render at the calibrated camera), D415 depth -> SceneGraph (3D position, yaw, top) for bricks; plate rims
           -> centre/size/yaw for the receptacles. A depth-free estimate (blob centroid on the plane z = 9.6 mm,
           docs/TOPDOWN_CONVENTION.md) is kept next to it as a cross-check.
  approach IK to 5.5 cm above the brick top with the jaws across its yaw: high first, then straight down (Peter: the
           direct move from the parked pose swept the jaws through bricks).
  grasp    the VLA from there (its demonstrations start at this stop) until the jaws stand on the brick and it is
           45 mm up; stopped early when the gripper leaves 6 cm around the brick or goes below 4 mm. Then the jaws
           close fully and the gripper angle says whether a brick is held. Retry from a fresh approach, then optionally
           the scripted grasp.
  carry    IK at 14 cm via x = 0.225 to a free spot of the chosen plate, lower, open, back up; then the ready pose
           and the rest pose the arm started in.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from src.deploy.rig import EStop
from src.perception.detector import Detection
from src.perception.scene_graph import SceneGraph, unproject
from src.sim.ik_teacher import Teacher, min_jerk

HOVER = 0.055            # m above the brick top where the learned grasp starts (Peter's demo start)
CARRY_HEIGHT = 0.14      # m, above bowl rims with a hanging brick
VLA_RADIUS = 0.06        # m: a learned skill that moves the gripper farther than this from the brick is stopped
VLA_MIN_Z = 0.004        # m: and below this
LIFTED = 0.045           # m above the brick centre with the jaws on it: the grasp is done
GRASP_LIMIT = 150        # control ticks for one learned grasp (5 s at 30 Hz)
GRASP_BELOW_TOP = 0.016  # m under the stud tops for the scripted grasp
BASE_CLEAR = 0.08        # m around the base axis where no brick can lie
MAX_REACH = 0.36         # m: bricks farther out are listed but not offered
BLOB_PLANE_Z = 0.0096    # m: a brick blob's centroid ~ the point at half its body height
READY = (0.0, -0.75, 0.95, 0.45, 0.0, 0.0)  # rad: above the table, out of the top camera's way over the base
PLATE_ROLE = {"green": "bin_good", "blue": "bin_reject", "pink": "bin_structural"}  # DECISIONS.md: real plate colours
ROLE_LABEL = {"bin_good": "green plate (good)", "bin_reject": "blue plate (reject)", "bin_structural": "pink plate (circle)"}
HUES = {"bin_good": 125, "bin_reject": 220, "bin_structural": 330}
COLOURS = {"red": 0, "orange": 25, "yellow": 55, "green": 125, "cyan": 185, "blue": 220, "purple": 275, "pink": 330}


def colour_name(rgb, mask) -> str:
    if mask.sum() < 10:
        return "?"
    hsv = cv2.cvtColor(rgb[mask][None].astype(np.uint8), cv2.COLOR_RGB2HSV_FULL)[0].astype(float)
    sat = hsv[:, 1] > 60
    if sat.mean() < 0.3:
        return "grey"
    h = hsv[sat, 0] * 360 / 256
    ang = np.angle(np.mean(np.exp(1j * np.deg2rad(h))), deg=True) % 360
    return min(COLOURS, key=lambda k: min(abs(ang - COLOURS[k]), 360 - abs(ang - COLOURS[k])))


def plane_point(uv, K, T, z) -> np.ndarray:
    """Pixel -> the point on the horizontal plane at height z (camera K, T base_from_optical)."""
    ray = T[:3, :3] @ (np.linalg.inv(K) @ np.r_[uv[0], uv[1], 1.0])
    C = T[:3, 3]
    return C + ray * (z - C[2]) / ray[2]


def project(K, T, p):
    q = np.linalg.inv(T) @ np.r_[p, 1.0]
    if q[2] <= 1e-6:
        return None
    uv = K @ (q[:3] / q[2])
    return uv[:2]


def window_centre(opening):
    """Where the middle of the open jaws lies from the gripper frame along the jaw axis (Peter, measured on the model)."""
    return float(np.interp(opening, [0, .17, .45, .6, .85], [-.012, -.0058, .003, .0074, .0171]))


# ---------------------------------------------------------------------------------------------------- detection
class Detector:
    """Instance masks of bricks and plates as (role, colour, score, mask). role: 'brick' or a bin id."""

    def __init__(self, kind: str = "yolo", weights: str | None = None, conf: float = 0.15, device: str = "cpu",
                 model=None):
        self.kind, self.conf = kind, conf
        if kind == "yolo":
            from src.perception.detector import YOLODetector
            if weights is None:
                from huggingface_hub import hf_hub_download
                weights = hf_hub_download("IntelHack/so101-brick-seg-real", "best.pt")
            self.impl, self.weights = YOLODetector(weights, device=device, threshold=conf), str(weights)
        elif kind == "gt":
            from src.perception.detector import GTDetector
            self.impl, self.weights = GTDetector(model), "ground truth (sim segmentation)"
        else:
            raise ValueError(kind)

    def __call__(self, rgb, seg=None):
        out = []
        if self.kind == "gt":
            for d in self.impl.detect(seg):
                role = d.label if d.label.startswith("bin_") else "brick"
                out.append((role, colour_name(rgb, d.mask), 1.0, d.mask, d.label))
            return out
        for d in self.impl.detect(rgb):
            kind, _, colour = d.label.partition(":")
            if kind == "brick":
                out.append(("brick", colour or colour_name(rgb, d.mask), d.score, d.mask, d.label))
            elif kind == "plate" and PLATE_ROLE.get(colour):
                out.append((PLATE_ROLE[colour], colour, d.score, d.mask, d.label))
        return out


def survey(env, cams, detector, *, height_reject: float = 0.036, median_depth: bool = True):
    """Peter's Sorter.survey on our rig. -> dict(bricks=[...], bins={role: ...}, rgb, arm_mask, dets, ms)."""
    t0 = time.perf_counter()
    if median_depth and hasattr(cams, "top_median_depth"):
        rgb, depth, seg = cams.top_median_depth()
    else:
        rgb, depth, seg = cams.top()
    h, w = rgb.shape[:2]
    K = env.top_K * (w / env.top_size[0])
    K[2, 2] = 1.0
    T = env.top_T
    arm = env.arm_mask((w, h))
    t1 = time.perf_counter()
    raw = detector(rgb, seg)
    t2 = time.perf_counter()
    dets, meta = [], {}
    for i, (role, colour, score, mask, label) in enumerate(raw):
        mask = mask & ~arm
        if mask.sum() < 20:
            continue
        sid = f"{label}#{i}"
        meta[sid] = (colour, score, label)
        dets.append(Detection(role, mask, score, sid))
    graph = SceneGraph(height_reject)
    graph.update(dets, depth, K, T)
    bins = {}
    for d in dets:  # Peter: the rim ring gives height, centre, size and yaw of a receptacle
        if d.label not in graph.bins:
            continue
        b = graph.bins[d.label]
        pts = unproject(d.mask, depth, K, T)
        if len(pts) >= 30:
            rim = float(np.percentile(pts[:, 2], 98))
            ring = pts[pts[:, 2] > rim - .006, :2].astype(np.float32)
            b["rim_z"] = max(b["rim_z"], rim)
            if len(ring) >= 30:
                (cx, cy), (bw, bh), angle = cv2.minAreaRect(ring)
                b["pos_3d"] = np.r_[cx, cy, b["pos_3d"][2]]
                b["size_3d"] = np.r_[bw, bh, b["size_3d"][2]]
                b["yaw"] = float(np.deg2rad(angle))
                b["round"] = bool(max(bw, bh) < 1.15 * min(bw, bh))
        b["colour"] = meta[d.source_id][0]
        bins[d.label] = b
    bricks = []
    for key, n in graph.nodes.items():
        xy = n["pos_3d"][:2]
        if np.linalg.norm(xy) < BASE_CLEAR:
            continue
        colour, score, label = meta.get(n.get("source_id"), ("?", 0.0, "?"))
        ys, xs = np.nonzero(n["mask"])
        uv = np.array([xs.mean(), ys.mean()])
        plane = plane_point(uv, K, T, BLOB_PLANE_Z)[:2]
        in_bin = any(np.all(np.abs(xy - b["pos_3d"][:2]) < np.maximum(b["size_3d"][:2] / 2 - .006, .015)) for b in bins.values())
        bricks.append(dict(
            id=f"B{len(bricks) + 1}", key=key, label=label, colour=colour, score=round(float(score), 3),
            pos_3d=n["pos_3d"], size_3d=n["size_3d"], yaw=float(n["yaw"]), top_z=float(n["top_z"]),
            mask=n["mask"], uv=uv, box=np.array([xs.min(), ys.min(), xs.max(), ys.max()], float),
            xy_plane=plane, depth_vs_plane_mm=float(np.linalg.norm(plane - xy) * 1000),
            reach=float(np.linalg.norm(xy)), in_bin=bool(in_bin or n.get("in_bin")),
            pickable=bool(np.linalg.norm(xy) <= MAX_REACH and not in_bin),
        ))
    t3 = time.perf_counter()
    return dict(bricks=bricks, bins=bins, rgb=rgb, depth=depth, arm_mask=arm, n_raw=len(raw), K=K, T=T,
                ms=dict(capture=round((t1 - t0) * 1000), detect=round((t2 - t1) * 1000), graph=round((t3 - t2) * 1000)))


# ---------------------------------------------------------------------------------------------------- the VLA
class GraspSkill:
    """A LeRobot checkpoint (SmolVLA, pi0.5, ACT) run in closed loop on the mirror, Peter's Skill.run with explicit
    units: state_units 'rad' (Peter's sim skills: 6 joint radians) or 'm100' (real Studio recordings, in the follower
    calibration the arm holds now). Cameras: the hand camera as 'wrist' (-> camera2), the raw top image as 'top'
    (-> camera1) when the checkpoint has one."""

    def __init__(self, checkpoint: str, prompt: str, *, device: str = "cpu", state_units: str = "rad",
                 ir: str | None = None, ov_device: str = "CPU", image_codec: str | None = None, jmap=None):
        from src.control.policy import PolicyRunner
        if state_units not in ("rad", "m100"):
            raise ValueError(state_units)
        if state_units == "m100" and jmap is None:
            raise ValueError("m100 units need the joint map")
        self.runner = PolicyRunner(str(checkpoint), device=device, ir=ir, ov_device=ov_device, image_codec=image_codec)
        self.checkpoint, self.prompt, self.state_units, self.jmap = str(checkpoint), prompt, state_units, jmap
        feats = list(self.runner.cfg.image_features)
        self.top = any(k.endswith(("top", "camera1")) for k in feats)
        self.backend = f"openvino {ov_device}" if ir else f"pytorch {device}"
        self.stopped, self.chunk_ms = None, []

    def state(self, q):
        return np.asarray(q, np.float32) if self.state_units == "rad" else self.jmap.m100_from_rad(q)

    def to_rad(self, a):
        return np.asarray(a, float) if self.state_units == "rad" else self.jmap.rad_from_m100(a)

    def run(self, seq, done, limit, guard=None, prompt=None) -> bool:
        e, ticks, self.stopped = seq.env, 0, None
        self.runner.reset()
        while ticks < limit:
            obs = {"observation.state": self.state(e.q), "observation.images.wrist": seq.cams.wrist()}
            if self.top:
                obs["observation.images.top"] = seq.cams.top()[0]
            t0 = time.perf_counter()
            chunk = self.runner.chunk(obs, prompt or self.prompt)
            self.chunk_ms.append(round((time.perf_counter() - t0) * 1000))
            seq.note(policy_ms=self.chunk_ms[-1])
            for action in chunk:
                seq.arm.tick(self.to_rad(action), True)
                ticks += 1
                if done():
                    return True
                if guard is not None and (why := guard()):
                    self.stopped = why
                    return False
                if ticks >= limit:
                    break
        self.stopped = "time limit"
        return False


# ---------------------------------------------------------------------------------------------------- IK
class Arm(Teacher):
    """The lab's IK teacher on the mirror, with Peter's additions (joint moves at a speed, the half-turn wrist retry)."""

    def __init__(self, env, speed: float = 1.0):
        super().__init__(env)
        self.record, self.collect_quality, self.compensate_actuation = False, False, False
        self.speed = float(speed)
        c = env.cfg["teacher"]
        base = env.cfg.setdefault("_teacher_base_speeds", {k: c[k] for k in
                                                           ("joint_speed", "cartesian_speed", "descent_speed", "approach_joint_speed")})
        for k, v in base.items():  # from the stored base: a second Arm on the same mirror does not compound
            c[k] = v * self.speed

    def move_joints(self, q, speed=1.5):
        for a, b in self.joint_route(self.command(), np.asarray(q, float)):
            n = max(6, int(np.ceil(1.875 * np.max(abs(b - a)[:5]) / (speed * self.speed) * self.e.fps)))
            for s in min_jerk(n):
                self.tick(a + s * (b - a))
        self.hold(q, 8)

    def route_min_z(self, q) -> float:
        zs = [self.e.fk(a + s * (b - a))[2] for a, b in self.joint_route(self.command(), np.asarray(q, float))
              for s in np.linspace(0, 1, 21)]
        return float(min(zs))

    def solve(self, xyz, yaw=None, **kw):
        q, cost = super().solve(xyz, yaw, **kw)
        if yaw is not None and kw.get("iterations", 100) >= 100 and not kw.get("lock_roll") and self.self_collides(q):
            for turn in (np.pi, -np.pi):
                seed = q.copy()
                seed[4] += turn
                if self.e.limits[4][0] < seed[4] < self.e.limits[4][1]:
                    alt, c = super().solve(xyz, yaw, **{**kw, "seed": seed})
                    if c < .03 and not self.self_collides(alt):
                        return alt, c
        return q, cost

    def reachable(self, xyz, yaw, vertical, tol=.006):
        q, cost = self.solve(xyz, yaw, vertical_weight=vertical)
        return cost < .03 and self.position_error(q, xyz) < tol and not self.self_collides(q)


# ---------------------------------------------------------------------------------------------------- the sequence
class PathA:
    """One pick: approach (IK) -> grasp (VLA, retries, optional scripted fallback) -> carry + release (IK) -> park.

    gate(stage, info) is called before every stage that moves the arm (the web page's step mode waits there);
    note(**kw) reports progress. Both may raise EStop."""

    def __init__(self, env, cams, *, grasp: GraspSkill | None, speed: float = 1.0, vla_tries: int = 2,
                 scripted_fallback: bool = False, grasp_limit: int = GRASP_LIMIT, gate=None, note=None, log=print,
                 relocate=None):
        self.env, self.cams, self.skill = env, cams, grasp
        self.arm = Arm(env, speed)
        cfg = env.cfg
        self.open, self.closed, self.grasp_open = cfg["robot"]["open"], cfg["robot"]["closed"], cfg["teacher"]["grasp_open"]
        self.vla_tries, self.scripted_fallback, self.grasp_limit = int(vla_tries), bool(scripted_fallback), int(grasp_limit)
        self.gate = gate or (lambda stage, info=None: None)
        self.note = note or (lambda **kw: None)
        self.log = log
        self.relocate = relocate  # callable(node) -> the same brick from a fresh survey, or None (it is gone)
        self.empty = None
        self.events = []
        self.rest = env.q.copy()
        self.held = (.024, .012)

    # -- helpers (Peter)
    def event(self, what, detail=""):
        self.events.append((round(time.time(), 2), what, detail))
        self.log(f"[path-a] {what}: {detail}")
        self.note(event=f"{what}: {detail}")

    def close_jaws(self, q, cap=150):
        still = 0
        for _ in range(cap):
            self.arm.tick(q, True)
            still = still + 1 if abs(self.env.data.qvel[self.env.vidx[-1]]) < .05 else 0
            if still >= 4:
                return

    def holding(self, margin=.06):
        empty = self.closed if self.empty is None else self.empty
        return bool(self.env.q[5] > empty + margin)

    def gripping(self):
        return self.arm.command()[5] < self.grasp_open - .2 and self.holding()

    def calibrate_gripper(self):
        """Close the empty gripper once: where it stalls is the 'holding nothing' reference."""
        q = self.arm.command()
        q[-1] = self.closed
        self.close_jaws(q)  # until the jaw stops (the sim's position servo closes at ~0.4 rad/s under the tick clamp)
        self.empty = float(self.env.q[5])
        q[-1] = self.open
        self.arm.hold(q, 15)
        self.event("gripper", f"empty stop at {self.empty:.3f} rad")

    def go(self, q, label, min_z=0.02, speed=1.5):
        """Joint move with a forward-kinematics check of the whole route: it must stay above min_z, or above where it
        starts or ends when that is lower (leaving a low pose), less 5 mm."""
        z = self.arm.route_min_z(q)
        floor = min(min_z, self.env.xyz[2] - .005, self.env.fk(np.asarray(q, float))[2] - .005)
        if z < floor:
            raise RuntimeError(f"joint route to {label} dips to {z * 100:.1f} cm (< {min_z * 100:.0f} cm): not moving")
        self.arm.move_joints(q, speed)

    def ready(self):
        q = np.r_[READY[:5], self.arm.command()[5]]
        self.go(q, "ready")

    def approach(self, node, height, grip, vertical=.1):
        """Peter's approach: above the brick at `height` over its top, high first then straight down; up to 3 cm lower
        where a tool pointing down does not reach that high."""
        p, yaw = node["pos_3d"], node["yaw"]
        r = max(float(np.linalg.norm(p[:2])), 1e-6)
        goal = next((np.r_[p[:2], node["top_z"] + h] for h in (height, height - .01, height - .02, height - .03)
                     if self.arm.reachable(np.r_[p[:2], node["top_z"] + h], yaw, vertical)), np.r_[p[:2], node["top_z"] + height])
        for clear, inward in ((.10, 0.), (.08, 0.), (.10, .06), (.08, .06), (.065, .06), (.065, .09)):
            above = np.r_[p[:2] * max(r - inward, .05) / r, node["top_z"] + clear]
            if clear > goal[2] - node["top_z"] and self.arm.reachable(above, yaw, .025):
                self.arm.move(above, yaw, grip, vertical_weight=.025)
                return self.arm.follow_line(goal, yaw, grip, vertical_weight=vertical, speed=.2 * self.arm.speed)
        return self.arm.move(goal, yaw, grip, vertical_weight=vertical)

    # -- stages
    def vla_grasp(self, node) -> bool:
        p = node["pos_3d"]

        def guard():
            if np.linalg.norm(self.env.xyz[:2] - p[:2]) > VLA_RADIUS:
                return "left the brick"
            if self.env.xyz[2] < VLA_MIN_Z:
                return "too low"
            return None

        ok = self.skill.run(self, lambda: self.gripping() and self.env.xyz[2] > p[2] + LIFTED, self.grasp_limit, guard=guard)
        q = self.arm.command()  # close fully: a policy's half-closed command would stop an empty jaw mid-way
        q[-1] = self.closed
        self.close_jaws(q)
        held = self.holding()
        self.event("vla grasp", ("held" if held else "not holding") + ("" if ok else f" ({self.skill.stopped})"))
        return held

    def scripted_grasp(self, node) -> bool:
        """Peter's scripted top grasp from the hover pose (without the neighbour-clearance search)."""
        p = node["pos_3d"]
        bottom = p[2] - node["size_3d"][2] / 2 + .007
        z = max(node["top_z"] - GRASP_BELOW_TOP, bottom)
        self.held = (node["top_z"] - (p[2] - node["size_3d"][2] / 2), node["top_z"] - z)
        R = self.env.data.site_xmat[self.env.site].reshape(3, 3)
        jaw = R[:2, 2] / max(np.linalg.norm(R[:2, 2]), 1e-9)
        opening = self.grasp_open
        target = np.r_[p[:2] - window_centre(opening) * jaw, z]
        self.arm.follow_line(target + [0, 0, .03], node["yaw"], opening, vertical_weight=.055, speed=.2 * self.arm.speed)
        self.arm.follow_line(target, node["yaw"], opening, vertical_weight=.055, speed=.1 * self.arm.speed)
        q = self.arm.command()
        q[-1] = self.closed
        self.close_jaws(q)
        self.arm.follow_line(self.env.xyz + [0, 0, .056], None, self.closed, vertical_weight=.012, speed=.2 * self.arm.speed)
        self.close_jaws(self.arm.command())
        held = self.holding()
        self.event("scripted grasp", "held" if held else "not holding")
        return held

    def drop_point(self, b, others=()):
        """Peter: of a 3x3 grid 4 cm inside the outline, the free cell farthest from bricks already in it."""
        centre, half = b["pos_3d"][:2], np.maximum(b["size_3d"][:2] / 2 - .04, 0)
        c, s_ = np.cos(b["yaw"]), np.sin(b["yaw"])
        cells = [centre + np.array([[c, -s_], [s_, c]]) @ [x, y] for x in np.linspace(-half[0], half[0], 3)
                 for y in np.linspace(-half[1], half[1], 3)]
        if b.get("round"):
            cells = [q for q in cells if np.linalg.norm(q - centre) <= min(half) + 1e-6]
        inside = [n["pos_3d"][:2] for n in others if np.linalg.norm(n["pos_3d"][:2] - centre) < max(b["size_3d"][:2]) / 2]
        if not inside or not cells:
            return centre
        return max(cells, key=lambda q: (round(min(np.linalg.norm(q - o) for o in inside), 3), -np.linalg.norm(q - centre)))

    def carry(self, b, others=()):
        xy = self.drop_point(b, others)
        path = [[*self.env.xyz[:2], CARRY_HEIGHT], [.225, self.env.xyz[1], CARRY_HEIGHT], [*xy, CARRY_HEIGHT]]
        if not self.arm.follow_path(path, None, self.closed, vertical_weight=.008, speed=.2 * self.arm.speed):
            self.event("carry", "path to the plate not reached within tolerance (continuing)")
        self.gate("release", {"drop_xy": np.round(xy, 3).tolist()})
        low = b["rim_z"] + .012 + self.held[0] - self.held[1]
        self.arm.follow_line([*xy, max(low, .03)], None, self.closed, vertical_weight=.008, speed=.15 * self.arm.speed)
        q = self.arm.command()
        q[-1] = self.grasp_open
        self.arm.hold(q, 15)
        self.arm.follow_line([*xy, CARRY_HEIGHT], None, self.grasp_open, vertical_weight=.008, speed=.2 * self.arm.speed)
        self.event("released", f"over {b.get('colour', '?')} plate at {np.round(xy, 3).tolist()}")

    def find_again(self, node):
        """After a failed grasp the brick has often been pushed (sim: 2-3 cm): look again from the ready pose."""
        if self.relocate is None:
            return node
        self.gate("survey", {"why": "after a failed grasp"})
        self.ready()
        new = self.relocate(node)
        if new is None:
            self.event("lost", f"{node['id']} not found again near {np.round(node['pos_3d'][:2], 3).tolist()}")
            return None
        moved = float(np.linalg.norm(new["pos_3d"][:2] - node["pos_3d"][:2]) * 1000)
        self.event("found again", f"{node['id']} moved {moved:.0f} mm")
        return new

    def park(self):
        self.ready()
        rest = self.rest.copy()
        rest[5] = self.arm.command()[5]
        self.go(rest, "rest", min_z=0.0)

    def pick(self, node, bin_spec, others=()) -> dict:
        """The whole pick of one surveyed brick into one plate. -> result dict."""
        t0 = time.time()
        res = dict(brick=node["id"], colour=node["colour"], plate=bin_spec.get("colour"), grasp=None, attempts=[],
                   placed=False, floor_hits_start=self.env.floor_hits)
        self.gate("ready", {"brick": node["id"], "pos_mm": np.round(node["pos_3d"] * 1000).tolist(),
                            "yaw_deg": round(float(np.rad2deg(node["yaw"])), 1)})
        self.ready()
        if self.empty is None:
            self.calibrate_gripper()
        held = False
        tries = self.vla_tries if self.skill is not None else 0
        for attempt in range(1, tries + 1):
            self.gate("approach", {"attempt": attempt})
            self.approach(node, HOVER, self.grasp_open, vertical=.025)
            self.event("hover", f"attempt {attempt}: gripper at {np.round(self.env.xyz * 1000).tolist()} mm")
            self.gate("grasp", {"attempt": attempt, "skill": self.skill.checkpoint})
            held = self.vla_grasp(node)
            res["attempts"].append(dict(kind="vla", held=held, stopped=self.skill.stopped))
            if held:
                res["grasp"] = "vla"
                break
            q = self.arm.command()
            q[-1] = self.grasp_open
            self.arm.hold(q, 10)
            self.arm.follow_line(self.env.xyz + [0, 0, .04], None, self.grasp_open, vertical_weight=.012,
                                 speed=.2 * self.arm.speed)
            if attempt < tries or self.scripted_fallback:
                node = self.find_again(node)
                if node is None:
                    break
        if not held and node is not None and (self.scripted_fallback or self.skill is None):
            self.gate("approach", {"attempt": "scripted"})
            self.approach(node, HOVER, self.grasp_open, vertical=.025)
            self.gate("grasp", {"attempt": "scripted"})
            held = self.scripted_grasp(node)
            res["attempts"].append(dict(kind="scripted", held=held))
            res["grasp"] = "scripted" if held else None
        if held:
            self.gate("carry", {"plate": bin_spec.get("colour")})
            self.carry(bin_spec, others)
            res["placed"] = True
        else:
            self.event("gave up", "no grasp held; opening and parking")
            q = self.arm.command()
            q[-1] = self.grasp_open
            self.arm.hold(q, 10)
            self.arm.follow_line(self.env.xyz + [0, 0, .04], None, self.grasp_open, vertical_weight=.012,
                                 speed=.2 * self.arm.speed)
        self.gate("park", {})
        self.park()
        res.update(seconds=round(time.time() - t0, 1), floor_hits=self.env.floor_hits - res.pop("floor_hits_start"),
                   policy_ms=list(self.skill.chunk_ms[-20:]) if self.skill else [])
        return res
