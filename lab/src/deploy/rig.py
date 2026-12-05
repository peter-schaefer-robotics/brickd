"""Who plays the arm and the cameras for the path-A deploy, and the mirror the IK plans on.

Backends (all give the same `MirrorEnv` to the sequence in src/deploy/path_a.py):
  sim   a physics SO101Env plays the arm and the cameras (top at the calibrated rig pose, depth, wrist). No hardware.
  dry   real cameras and one real joint read at the start; commands go nowhere and the mirror follows them
        (kinematic). Torque is never switched on. Shows the whole plan on the real images.
  real  the follower over the runner's SafeSTS3215 (torque cap) plus a per-tick slew clamp, the calibrated tick range
        and a forward-kinematics floor guard; real cameras (top D415 colour + aligned depth, Innomaker hand camera).

The mirror (Peter's RealEnv idea, src/sorter/real.py on peter-dev) is a MuJoCo SO101Env that is never stepped: every
control tick the measured joints go into it, so IK, FK and the arm mask in the top image come from the same model as the
training sim. Joint units follow docs/TOPDOWN_CONVENTION.md: ticks -> radians with the follower calibration the arm
holds now and the per-calibration joint zero offsets (top_camera_studio_2026-12-05.json).
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOP_CAMERA_JSON = ROOT / "configs/calibration/top_camera_studio_2026-12-05.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class EStop(Exception):
    """The operator stopped the run (soft stop or e-stop)."""


# ---------------------------------------------------------------------------------------------------- units
class JointMap:
    """Servo ticks <-> MuJoCo joint radians <-> LeRobot normalised units (m100) for one follower calibration.

    rad = (ticks - 2047) * 2pi / 4096 + zero offset (arm joints; the offsets are the fitted joint zero error of that
    calibration). m100 is computed from the raw ticks (no offsets), as Studio recorded it."""

    def __init__(self, cal_path: str | Path, zero_offsets_deg=(0, 0, 0, 0, 0)):
        cal = json.loads(Path(cal_path).read_text())
        self.cal_path = str(cal_path)
        self.lo = np.array([float(cal[j]["range_min"]) for j in JOINTS])
        self.hi = np.array([float(cal[j]["range_max"]) for j in JOINTS])
        self.off = np.deg2rad(np.r_[np.asarray(zero_offsets_deg, float)[:5], 0.0])

    def rad(self, ticks) -> np.ndarray:
        return np.deg2rad((np.asarray(ticks, float) - 2047.0) * 360.0 / 4096.0) + self.off

    def ticks(self, q) -> np.ndarray:
        t = np.rad2deg(np.asarray(q, float) - self.off) * 4096.0 / 360.0 + 2047.0
        return np.clip(t, self.lo, self.hi)

    def m100(self, ticks) -> np.ndarray:
        t = np.asarray(ticks, float)
        u = (t - self.lo) / (self.hi - self.lo)
        return np.r_[u[:5] * 200.0 - 100.0, u[5] * 100.0].astype(np.float32)

    def ticks_from_m100(self, a) -> np.ndarray:
        a = np.asarray(a, float)
        u = np.r_[(a[:5] + 100.0) / 200.0, a[5] / 100.0]
        return np.clip(self.lo + u * (self.hi - self.lo), self.lo, self.hi)

    def m100_from_rad(self, q) -> np.ndarray:
        # without the range clamp of ticks(): the policy sees what the arm reports
        t = np.rad2deg(np.asarray(q, float) - self.off) * 4096.0 / 360.0 + 2047.0
        return self.m100(t)

    def rad_from_m100(self, a) -> np.ndarray:
        return self.rad(self.ticks_from_m100(a))


def load_top_camera(path: str | Path = TOP_CAMERA_JSON, size: tuple[int, int] | None = None):
    """(K, T base_from_optical, (w, h)) of the calibrated top camera; K scaled to `size` (w, h) when given."""
    c = json.loads(Path(path).read_text())
    K = np.array(c["K"], float)
    w0, h0 = c["size"]
    if size is not None and tuple(size) != (w0, h0):
        s = size[0] / w0
        K = K.copy()
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * s - 0.5
        w0, h0 = size
    R, t = np.array(c["R_world_to_cam"], float), np.array(c["t_world_to_cam"], float)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ t
    return K, T, (int(w0), int(h0)), c


def set_camera(model, name: str, T, K, height: int, data=None):
    """Put a model camera at a calibrated pose (base_from_optical) and focal length (Peter's real.py). Pass `data` to
    refresh cam_xpos/cam_xmat at once: the renderer reads those, not cam_pos (a render before the next mj_forward
    still shows the old pose)."""
    cam = model.camera(name).id
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, (np.asarray(T)[:3, :3] @ np.diag([1, -1, -1])).ravel())  # optical -> MuJoCo camera frame
    model.cam_pos[cam], model.cam_quat[cam] = np.asarray(T)[:3, 3], quat
    model.cam_fovy[cam] = np.degrees(2 * np.arctan(height / 2 / K[1, 1]))
    if data is not None:
        mj.mj_kinematics(model, data)
        mj.mj_camlight(model, data)


def robot_mask(model, seg) -> np.ndarray:
    """Pixels of the arm itself, from a segmentation render (Peter's vision/approach.py)."""
    robot = model.body_rootid[model.geom_bodyid] == model.body("base").id
    valid = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    return valid & robot[np.where(valid, seg[..., 0], 0)]


def _grow_offscreen(model, w: int, h: int):
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, int(w))
    model.vis.global_.offheight = max(model.vis.global_.offheight, int(h))


# ---------------------------------------------------------------------------------------------------- arms
class SimArm:
    """A physics SO101Env as the arm: send() runs one control tick of its physics."""

    torque = True

    def __init__(self, world):
        self.world = world

    def read(self) -> np.ndarray:
        return self.world.q.astype(float)

    def send(self, q):
        self.world.step(np.asarray(q, np.float32), observe=False)

    def torque_on(self):
        pass

    def torque_off(self):
        pass

    def close(self):
        pass


class KinematicArm:
    """Dry run: the commanded joints become the reading of the next tick. Nothing is sent anywhere."""

    torque = False

    def __init__(self, q0):
        self.q = np.asarray(q0, float).copy()

    def read(self) -> np.ndarray:
        return self.q.copy()

    def send(self, q):
        self.q = np.asarray(q, float).copy()

    def torque_on(self):
        pass

    def torque_off(self):
        pass

    def close(self):
        pass


class RealArm:
    """The follower over the lab runner's SafeSTS3215 (scripts/so101_real_deploy.py): radians in and out.

    Torque goes on with the goal at the present position (no jump); torque_off() is the e-stop and is safe to call
    from any thread. UNTESTED here (built on the owner laptop without the rig)."""

    def __init__(self, jmap: JointMap, torque_pct: int = 40, port: str | None = None):
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from so101_real_deploy import FOLLOWER_SERIAL, SafeSTS3215, find_serial_port
        self.jmap, self.torque_pct, self.torque = jmap, int(torque_pct), False
        self.bus = SafeSTS3215(port or find_serial_port(FOLLOWER_SERIAL, "/dev/ttyACM1"))
        self.bus.disable_torque_all()
        self.bus.set_torque_limit_pct(self.torque_pct)
        self.last_ticks = self.bus.read_positions_ticks()

    def read(self) -> np.ndarray:
        self.last_ticks = self.bus.read_positions_ticks()
        return self.jmap.rad(self.last_ticks)

    def send(self, q):
        if not self.torque:
            raise EStop("torque is off")
        self.bus.write_goal_positions_ticks(self.jmap.ticks(q))

    def torque_on(self):
        cur = self.bus.read_positions_ticks()
        self.bus.set_torque_limit_pct(self.torque_pct)
        self.bus.write_goal_positions_ticks(cur)
        for sid in range(1, 7):
            self.bus._txrx(sid, 0x03, [40, 1], 0)  # Torque_Enable
        self.torque = True

    def torque_off(self):
        self.torque = False
        for _ in range(2):
            try:
                self.bus.disable_torque_all()
            except Exception:
                pass

    def close(self):
        self.torque_off()
        try:
            self.bus.ser.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------- cameras
class SimCameras:
    """The physics world's cameras: top at the calibrated rig pose (with depth), wrist. Renders on demand."""

    def __init__(self, world, top_K, top_T, size=(640, 360)):
        self.world, self.K, self.T, self.size = world, top_K, top_T, tuple(size)
        m = world.model
        set_camera(m, "top", top_T, top_K, self.size[1], world.data)
        _grow_offscreen(m, *self.size)
        self.r_top = mj.Renderer(m, height=self.size[1], width=self.size[0])
        self.r_wrist = mj.Renderer(m, height=480, width=640)
        self.lock = threading.Lock()

    def top(self):
        """(rgb, depth metres, segmentation) of the top camera; segmentation only exists in sim."""
        with self.lock:
            r, d = self.r_top, self.world.data
            r.update_scene(d, camera="top")
            rgb = r.render().copy()
            r.enable_depth_rendering()
            try:
                depth = r.render().copy()
            finally:
                r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            try:
                seg = r.render().copy()
            finally:
                r.disable_segmentation_rendering()
        return rgb, depth, seg

    def wrist(self):
        with self.lock:
            self.r_wrist.update_scene(self.world.data, camera="wrist")
            return self.r_wrist.render().copy()

    def close(self):
        self.r_top.close()
        self.r_wrist.close()


class RealCameras:
    """Top D415 (colour + depth aligned to colour, 1280x720 as calibrated) and the Innomaker hand camera, each read by
    its own thread so a frame is always fresh. UNTESTED here (no pyrealsense2 / no rig on the owner laptop)."""

    def __init__(self, size=(1280, 720), fps: int = 15, top_serial: str | None = None):
        import sys
        import pyrealsense2 as rs
        sys.path.insert(0, str(ROOT / "scripts"))
        from so101_real_deploy import TOP_CAM_SERIAL, find_hand_video
        self.size, self.lock, self.running = tuple(size), threading.Lock(), True
        self.frames = {"top": None, "depth": None, "wrist": None}
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(top_serial or TOP_CAM_SERIAL)
        cfg.enable_stream(rs.stream.color, size[0], size[1], rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, size[0], size[1], rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.hand = cv2.VideoCapture(find_hand_video(), cv2.CAP_V4L2)
        self.hand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.hand.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.hand.set(cv2.CAP_PROP_FPS, 30)
        if not self.hand.isOpened():
            raise RuntimeError("hand camera does not open")
        for fn in (self._loop_top, self._loop_hand):
            threading.Thread(target=fn, daemon=True).start()
        t0 = time.time()
        while (self.frames["top"] is None or self.frames["wrist"] is None) and time.time() - t0 < 10:
            time.sleep(0.05)
        if self.frames["top"] is None or self.frames["wrist"] is None:
            raise RuntimeError("cameras give no pictures within 10 s")

    def _loop_top(self):
        while self.running:
            try:
                fs = self.align.process(self.pipe.wait_for_frames(2000))
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if c and d:
                    rgb = np.asanyarray(c.get_data()).copy()
                    depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
                    with self.lock:
                        self.frames["top"], self.frames["depth"] = rgb, depth
            except Exception:
                time.sleep(0.03)

    def _loop_hand(self):
        while self.running:
            ok, bgr = self.hand.read()
            if ok:
                with self.lock:
                    self.frames["wrist"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                time.sleep(0.03)

    def top(self):
        with self.lock:
            return self.frames["top"].copy(), self.frames["depth"].copy(), None

    def top_median_depth(self, n: int = 9):
        """Colour of now plus the per-pixel median of n depth frames (D415 depth flickers at brick edges)."""
        stack, rgb, last = [], None, None
        t0 = time.time()
        while len(stack) < n and time.time() - t0 < 5:
            with self.lock:
                d = self.frames["depth"]
                if d is not None and d is not last:
                    stack.append(d)
                    rgb, last = self.frames["top"].copy(), d
            time.sleep(0.02)
        depth = np.median(np.stack(stack), axis=0).astype(np.float32)
        return rgb, depth, None

    def wrist(self):
        with self.lock:
            return self.frames["wrist"].copy()

    def close(self):
        self.running = False
        try:
            self.pipe.stop()
        except Exception:
            pass
        self.hand.release()


# ---------------------------------------------------------------------------------------------------- mirror
def hide_scene_objects(env):
    """Move every free body (bricks, bins, novel objects) far below the table: the mirror shows only the arm."""
    m, d = env.model, env.data
    for j in range(m.njnt):
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            a = m.jnt_qposadr[j]
            d.qpos[a:a + 3] = (5.0 + j * 0.3, 5.0, -2.0)
    for b in range(m.nbody):  # bins/plates are mocap or welded bodies: send them away too
        name = m.body(b).name
        if name.startswith(("bin_", "brick_", "plate_")) and m.body_jntnum[b] == 0:
            far = (5.0, -5.0 - b * 0.3, -2.0)
            if m.body_mocapid[b] >= 0:
                d.mocap_pos[m.body_mocapid[b]] = far
            else:
                m.body_pos[b] = far
    mj.mj_forward(m, d)


class MirrorEnv:
    """The SO101Env interface the lab's IK teacher needs (q, xyz, model, data, site, limits, cfg, fps, step), on any
    arm. step() puts the command through the safety filter, sends it, keeps the control rate and reads the arm back.

    Safety per tick: the joint limits of the model, `max_step_rad` relative to the last sent command, and a forward
    kinematics floor guard: a command whose gripper frame would go below `floor_z` keeps the arm joints where they
    are (the gripper still moves) and counts a floor hit."""

    offset = deadzone = applied = None  # no simulated servo errors to compensate (IK teacher)
    task = 0

    def __init__(self, arm, cameras, top_K, top_T, top_size, *, realtime: bool, max_step_rad: float = np.deg2rad(2.5),
                 floor_z: float = 0.005, cfg=None, home=None):
        from src.sim.env import SO101Env
        self.arm, self.cameras, self.realtime = arm, cameras, realtime
        self.top_K, self.top_T, self.top_size = np.asarray(top_K, float), np.asarray(top_T, float), tuple(top_size)
        self.max_step_rad, self.floor_z = float(max_step_rad), float(floor_z)
        self.sim = SO101Env(cfg=copy.deepcopy(cfg) if cfg else None, dr_profile="nominal", wrist_color_mode="rgb",
                            render=False, cameras=("top", "wrist"))
        self.sim.reset(seed=0, options={"task": 0, "brick_count": 1})
        if home is not None:
            self.sim.cfg["robot"]["home"] = list(map(float, home))
        hide_scene_objects(self.sim)
        m = self.sim.model
        self._fk = mj.MjData(m)
        set_camera(m, "top", self.top_T, self.top_K, self.top_size[1], self.sim.data)
        _grow_offscreen(m, *self.top_size)
        self.mask_renderer = None
        self.view_renderer = None
        self.render_lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.floor_hits = 0
        self.ticks = 0
        self.on_tick = None  # callable(env) after every control tick (UI, watch)
        self.last_sent = np.asarray(self.arm.read(), float)
        self._put(self.last_sent, first=True)
        self.next_tick = time.monotonic()

    # -- what the IK teacher reads
    def __getattr__(self, name):  # model, data, site, qidx, vidx, limits, cfg, fps, jaw_bodies, ...
        if name == "sim":
            raise AttributeError(name)
        return getattr(self.sim, name)

    @property
    def q(self):
        return self.sim.q

    @property
    def xyz(self):
        return self.sim.xyz

    def fk(self, q) -> np.ndarray:
        d = self._fk
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.sim.qidx] = q
        mj.mj_kinematics(self.sim.model, d)
        return d.site_xpos[self.sim.site].copy()

    def _put(self, q, first=False):
        d = self.sim.data
        before = d.qpos[self.sim.qidx].copy()
        d.qpos[self.sim.qidx] = q
        d.qvel[:] = 0
        if not first:
            d.qvel[self.sim.vidx] = (np.asarray(q) - before) * self.sim.fps
        mj.mj_forward(self.sim.model, d)

    def safe(self, action) -> tuple[np.ndarray, bool]:
        lo, hi = self.sim.limits.T
        target = np.clip(np.asarray(action, float), lo, hi)
        step = np.clip(target - self.last_sent, -self.max_step_rad, self.max_step_rad)
        step[5] = np.clip(target[5] - self.last_sent[5], -3 * self.max_step_rad, 3 * self.max_step_rad)
        cmd = self.last_sent + step
        if self.fk(cmd)[2] < self.floor_z:
            held = self.last_sent.copy()
            held[5] = cmd[5]
            return held, True
        return cmd, False

    def step(self, action, *, observe=False):
        if self.stop_flag.is_set():
            raise EStop("stopped by the operator")
        cmd, floor = self.safe(action)
        self.floor_hits += int(floor)
        self.arm.send(cmd)
        self.last_sent = cmd
        if self.realtime:
            self.next_tick += 1 / self.sim.fps
            wait = self.next_tick - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                self.next_tick = time.monotonic()
        self._put(np.asarray(self.arm.read(), float))
        self.sim.frame += 1
        self.ticks += 1
        if self.on_tick is not None:
            self.on_tick(self)
        return {}, 0.0, False, False, {"xyz": self.xyz, "floor": floor}

    def sync(self):
        """Read the arm into the mirror without commanding (e.g. after the e-stop, or before torque on)."""
        q = np.asarray(self.arm.read(), float)
        self._put(q)
        self.last_sent = q
        self.next_tick = time.monotonic()

    # -- images
    def arm_mask(self, size=None) -> np.ndarray:
        """Where the mirror arm is in the top image (calibrated camera), at `size` (w, h)."""
        w, h = size or self.top_size
        with self.render_lock:
            if self.mask_renderer is None or (self.mask_renderer.width, self.mask_renderer.height) != (w, h):
                if self.mask_renderer is not None:
                    self.mask_renderer.close()
                self.mask_renderer = mj.Renderer(self.sim.model, height=h, width=w)
            r = self.mask_renderer
            r.update_scene(self.sim.data, camera="top")
            r.enable_segmentation_rendering()
            try:
                seg = r.render().copy()
            finally:
                r.disable_segmentation_rendering()
        mask = robot_mask(self.sim.model, seg)
        K = self.top_K * (w / self.top_size[0])
        dx, dy = int(round(K[0, 2] - (w - 1) / 2)), int(round(K[1, 2] - (h - 1) / 2))
        if dx or dy:  # MuJoCo renders about the image centre; the calibrated principal point may sit a few px off
            out = np.zeros_like(mask)
            ys, xs = slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0))
            out[ys, xs] = mask[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
            mask = out
        return mask

    def view(self, size=(480, 360)) -> np.ndarray:
        """A free-camera render of the mirror (the plan as the IK sees it) for the page."""
        with self.render_lock:
            if self.view_renderer is None:
                _grow_offscreen(self.sim.model, *size)
                self.view_renderer = mj.Renderer(self.sim.model, height=size[1], width=size[0])
                cam = mj.MjvCamera()
                cam.lookat[:] = (0.2, 0.0, 0.05)
                cam.distance, cam.azimuth, cam.elevation = 0.75, 145.0, -28.0
                self._view_cam = cam
            self.view_renderer.update_scene(self.sim.data, camera=self._view_cam)
            return self.view_renderer.render().copy()

    def close(self):
        for r in (self.mask_renderer, self.view_renderer):
            if r is not None:
                r.close()
        self.sim.close()


# ---------------------------------------------------------------------------------------------------- factory
def make_sim_world(seed: int, bricks: int = 3, cfg=None):
    """The physics scene that plays the real rig (realistic servo errors per the standing rule SO101_SERVO_DR=real)."""
    os.environ.setdefault("SO101_SERVO_DR", "real")
    os.environ.setdefault("MUJOCO_GL", "egl")
    from src.sim.env import SO101Env
    world = SO101Env(cfg=cfg, dr_profile="full_dr", wrist_color_mode="rgb", render=True, cameras=("top", "wrist"))
    world.reset(seed=seed, options={"task": 0, "brick_count": bricks})
    return world


def build(backend: str, *, seed: int = 0, bricks: int = 3, cal_path=None, top_json=TOP_CAMERA_JSON,
          torque_pct: int = 40, max_step_deg: float = 2.5, floor_z: float = 0.005, sim_size=(640, 360)):
    """-> (MirrorEnv, cameras, JointMap, world or None). The caller owns closing them."""
    cam_json = json.loads(Path(top_json).read_text())
    cal_path = Path(cal_path or (ROOT / cam_json["follower_calibration"]))
    jmap = JointMap(cal_path, cam_json.get("joint_zero_offsets_deg", (0, 0, 0, 0, 0)))
    world = None
    if backend == "sim":
        world = make_sim_world(seed, bricks)
        K, T, size, _ = load_top_camera(top_json, sim_size)
        cams = SimCameras(world, K, T, size)
        arm, realtime = SimArm(world), False
    elif backend in ("dry", "real"):
        K, T, size, _ = load_top_camera(top_json)
        cams = RealCameras(size)
        if backend == "real":
            arm, realtime = RealArm(jmap, torque_pct), True
        else:
            probe = RealArm(jmap, torque_pct)  # one read for the start pose, torque stays off
            q0 = probe.read()
            probe.close()
            arm, realtime = KinematicArm(q0), True
    else:
        raise ValueError(f"unknown backend {backend!r}")
    env = MirrorEnv(arm, cams, K, T, size, realtime=realtime, max_step_rad=np.deg2rad(max_step_deg), floor_z=floor_z)
    return env, cams, jmap, world
