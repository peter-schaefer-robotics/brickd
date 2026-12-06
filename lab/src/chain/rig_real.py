"""The real rig behind the chain page: cameras -> world -> policy inputs -> Pi0.5 -> safety -> SO-101 arm.

It implements the same contract as the simulator stand-in (README.md), built for the policy that is being trained on
the real recordings (`pi05_real_v3`, its deploy_contract.json):

  * PICK and PLACE are separate tasks with their own prompt; no combined prompt.
  * top view  = raw top frame -> canonical 480x480 top-down (z=0) + crosshair (PICK only) / circle (PLACE only)
  * side view = centre crop 4:3 -> 640x480 -> stateless above-table cutout; hand view unchanged
  * state/action = RANGE_M100_100 under the 14:12 follower calibration; 50-step chunks, 25 executed at 30 Hz
  * every PICK starts from the recorded PICK start pose, every PLACE from the recorded PLACE start pose (leaving the
    inspection station); PICK has no trained hold and PLACE no trained retreat, so the rig stops PICK at the lift and
    retreats by itself after the release.

Policies, switchable at run time from the page: any LeRobot checkpoint (Pi0.5, SmolVLA; split PICK/PLACE prompts
when the checkpoint ships a deploy_contract.json without a combined prompt, else the combined prompt), the real-arm
IK teacher (`RealIKTeacher`: scripted grasp from the tracked brick pose), recorded actions (replay) or hold.

Four sources, one code path:
  replay  a recorded Studio session plays "reality": its camera frames, its joint states, and (ReplayPolicy) its
          recorded actions. No hardware. This is how the pipeline is tested offline on real images.
  dry     live cameras, the arm is read but never written (DRY RUN), any policy.
  live    live cameras and the arm with torque. NOT tested on hardware yet (2026-12-05): start in `dry`.
  mock    a recorded frame as the cameras and a simulated arm that follows every command (gripper blocks on a brick):
          exercises the IK teacher and any VLA end to end with no hardware. The world does not change in mock.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import logging
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.chain.perception import BrickDetector, TopGeometry, TopPerception, scene_from_world
from src.chain.watchdog import Obs
from src.common import PROMPT_COMBINED, PROMPT_PICK, PROMPT_PLACE, ROOT
from src.sim.real_align import JOINTS_SHORT, annotate_top_source_goal, rad_from_m100, world_to_topdown_pixel

log = logging.getLogger("chain.rig")
CALIB_1412 = ROOT / "configs/calibration/follower_arm_2026-12-05_1412.json"
CALIB_OLD = ROOT / "configs/calibration/follower_arm_2026-12-05.json"      # 01:52: sim training + Build-68
LEADER_1412 = ROOT / "configs/calibration/leader_arm_2026-12-05_1412.json"
RIG_CAMERA = ROOT / "configs/calibration/top_camera_studio_2026-12-05.json"
PREP_DIR = ROOT / "configs/real_v3"
FPS = 30


class RigError(RuntimeError):
    pass


class Halted(Exception):
    """STOP / E-STOP pressed while the rig was moving: the chain treats it like its own stop."""


# ---------------------------------------------------------------------------------------------- kinematics
class Kinematics:
    """m100 <-> ticks <-> radians for one follower calibration, FK with that calibration's joint zero offsets."""

    def __init__(self, calib: Path = CALIB_1412, rig_camera: Path = RIG_CAMERA):
        import mujoco as mj

        self.calib = Path(calib)
        cal = json.loads(self.calib.read_text())
        self.lo = np.array([float(cal[j]["range_min"]) for j in JOINTS_SHORT])
        self.hi = np.array([float(cal[j]["range_max"]) for j in JOINTS_SHORT])
        self.zero = np.zeros(6)
        rig = json.loads(Path(rig_camera).read_text()) if Path(rig_camera).is_file() else {}
        if Path(rig.get("follower_calibration", "")).name == self.calib.name:
            self.zero[:5] = np.deg2rad(rig["joint_zero_offsets_deg"])
        self._mj = mj
        self.model = mj.MjModel.from_xml_path(str(ROOT / "assets/so101/menagerie/so101.xml"))
        self.data = mj.MjData(self.model)
        self.qidx = np.array([self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS_SHORT])
        self.site = self.model.site("gripperframe").id

    def m100_from_ticks(self, ticks) -> np.ndarray:
        t = np.asarray(ticks, float)
        body = (t[:5] - self.lo[:5]) / (self.hi[:5] - self.lo[:5]) * 200.0 - 100.0
        return np.append(body, (t[5] - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100.0).astype(np.float32)

    def ticks_from_m100(self, m100) -> np.ndarray:
        a = np.asarray(m100, float)
        body = (a[:5] + 100.0) / 200.0 * (self.hi[:5] - self.lo[:5]) + self.lo[:5]
        return np.clip(np.append(body, a[5] / 100.0 * (self.hi[5] - self.lo[5]) + self.lo[5]), self.lo, self.hi)

    def units_per_deg(self) -> np.ndarray:
        span = (self.hi - self.lo) * 360.0 / 4096.0
        return np.append(200.0 / span[:5], 100.0 / span[5])

    def q_from_m100(self, m100) -> np.ndarray:
        """m100 (this calibration) -> true model radians (calibration zero offsets applied)."""
        return rad_from_m100(np.asarray(m100, float), self.calib) + self.zero

    def m100_from_q(self, q) -> np.ndarray:
        q = np.asarray(q, float) - self.zero
        return self.m100_from_ticks(np.rad2deg(q) * 4096.0 / 360.0 + 2047.0)

    def solve(self, xyz, yaw=None, seed_m100=None, iterations: int = 200, vertical_weight: float = 0.10):
        """Damped-least-squares IK for the gripperframe site, tool pointing down, jaws opening across `yaw` + 90°
        (the same objective as the sim teacher, src/sim/ik_teacher.py::IK). -> (m100 of the 5 arm joints, position error in m)."""
        mj, m, d = self._mj, self.model, self.data
        q = self.q_from_m100(seed_m100 if seed_m100 is not None else np.zeros(6))
        vidx = np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS_SHORT[:5]])
        lim = np.array([m.jnt_range[m.joint(j).id] for j in JOINTS_SHORT[:5]])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        target, fwd = np.asarray(xyz, float), np.array([0.0, 0.0, -1.0])
        jaw = None if yaw is None else np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        best = (np.inf, q.copy(), np.inf)
        for _ in range(iterations):
            d.qpos[self.qidx] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            R = d.site_xmat[self.site].reshape(3, 3)
            e_p = target - d.site_xpos[self.site]
            mj.mj_jacSite(m, d, jp, jr, self.site)
            f = R[:, 0]
            rows, errs = [jp[:, vidx], vertical_weight * np.cross(jr[:, vidx].T, f).T], [e_p, vertical_weight * (fwd - f)]
            if jaw is not None:
                z = R[:, 2]
                j = jaw if z @ jaw >= 0 else -jaw
                rows.append(0.055 * np.cross(jr[:, vidx].T, z).T)
                errs.append(0.055 * (j - z))
            J, err = np.vstack(rows), np.concatenate(errs)
            cost = float(np.linalg.norm(err))
            if cost < best[0]:
                best = (cost, q.copy(), float(np.linalg.norm(e_p)))
            if np.linalg.norm(e_p) < 0.002 and cost < 0.012:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + 0.008 ** 2 * np.eye(len(err)), err)
            q[:5] = np.clip(q[:5] + np.clip(dq, -0.14, 0.14), lim[:, 0] + 0.02, lim[:, 1] - 0.02)
        return self.m100_from_q(best[1])[:5], best[2]      # position error (m) of the best solution

    def reach(self, xyz, yaw=None, seed_m100=None, vertical_weight: float = 0.10, tol: float = 0.004):
        """`solve`, relaxing the tool-down weight until the position is reached within `tol` (the 5-joint arm can't
        keep the tool vertical and the jaws at a given yaw everywhere; position wins). -> (arm m100, error, weight)."""
        for vw in (vertical_weight, vertical_weight / 2, vertical_weight / 4, 0.01, 0.0):
            arm, err = self.solve(xyz, yaw, seed_m100, vertical_weight=vw)
            if err <= tol:
                break
        return arm, err, vw

    def tcp(self, m100) -> np.ndarray:
        self.data.qpos[self.qidx] = rad_from_m100(np.asarray(m100, float), self.calib) + self.zero
        self._mj.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy()


# ------------------------------------------------------------------------------------------------- sources
class ReplaySession:
    """One episode of a recorded Studio session (LeRobot v3 layout) as cameras and arm. Time advances by one frame
    per control step; `read` decodes forward, so reading in order is cheap."""

    CAMS = {"top": "observation.images.top", "hand": "observation.images.hand", "side": "observation.images.sided"}

    def __init__(self, root: Path, episode: int = 0):
        import pandas as pd

        self.root = Path(root)
        self.meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(self.root / "meta/episodes/*/*.parquet")))]
                              ).set_index("episode_index")
        self._data = pd.concat([pd.read_parquet(f, columns=["episode_index", "observation.state", "action"])
                                for f in sorted(glob.glob(str(self.root / "data/*/*.parquet")))])
        self._dec: dict[str, tuple] = {}
        self.load(episode)

    def episodes_with_video(self) -> list[int]:
        return [int(e) for e in self.meta.index if self._video(int(e), "top").is_file()]

    def _video(self, ep, cam) -> Path:
        key = self.CAMS[cam]
        col = f"videos/{key}/file_index"
        if col not in self.meta.columns:
            return Path("/nonexistent")
        return self.root / "videos" / key / f"chunk-{int(self.meta.loc[ep][f'videos/{key}/chunk_index']):03d}" / \
            f"file-{int(self.meta.loc[ep][col]):03d}.mp4"

    def load(self, episode: int):
        d = self._data[self._data.episode_index == episode]
        if not len(d) or not self._video(episode, "top").is_file():
            raise RigError(f"episode {episode} has no local top video in {self.root} "
                           f"(available: {self.episodes_with_video()[:12]}…)")
        self.episode = int(episode)
        self.states = np.stack(d["observation.state"].to_numpy()).astype(np.float32)
        self.actions = np.stack(d["action"].to_numpy()).astype(np.float32)
        self.n, self.k = len(self.states), 0
        for c, *_ in self._dec.values():
            c.close()
        self._dec = {}

    def read(self, cam: str, k: int | None = None) -> np.ndarray | None:
        import av

        k = self.k if k is None else int(np.clip(k, 0, self.n - 1))
        path = self._video(self.episode, cam)
        if not path.is_file():
            return None
        t0 = float(self.meta.loc[self.episode][f"videos/{self.CAMS[cam]}/from_timestamp"])
        dec = self._dec.get(cam)
        if dec is None or k < dec[2]:
            if dec is not None:
                dec[0].close()
            c = av.open(str(path))
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            c.seek(max(int((t0 + k / FPS - 1.0) / s.time_base), 0), stream=s, backward=True)
            dec = [c, c.decode(s), -1, None, s]
        while dec[2] < k:
            try:
                f = next(dec[1])
            except StopIteration:
                break
            kk = int(round((float(f.pts * dec[4].time_base) - t0) * FPS))
            if kk >= 0:
                dec[2], dec[3] = kk, f
        self._dec[cam] = dec
        return None if dec[3] is None else dec[3].to_ndarray(format="rgb24")


class LiveCameras:
    """Top and side RealSense D415 (1280x720 colour, as Studio recorded them) and the hand UVC camera, each grabbed
    in its own thread; `read` returns the newest frame. Only one program may hold the cameras: stop Studio first."""

    TOP, SIDE = "349222060289", "243722064945"

    def __init__(self):
        import pyrealsense2 as rs

        self.frames: dict[str, np.ndarray | None] = {"top": None, "side": None, "hand": None}
        self.stamp = {"top": 0.0, "side": 0.0, "hand": 0.0}
        self.lock, self.running = threading.Lock(), True
        self.pipes = {}
        for name, serial in (("top", self.TOP), ("side", self.SIDE)):
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
            pipe.start(cfg)
            self.pipes[name] = pipe
            threading.Thread(target=self._rs_loop, args=(name,), daemon=True, name=f"cam-{name}").start()
        dev = next(iter(sorted(glob.glob("/dev/v4l/by-id/*Innomaker*index0"))), 16)
        self.hand = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.hand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.hand.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.hand.set(cv2.CAP_PROP_FPS, 30)
        if not self.hand.isOpened():
            raise RigError(f"could not open the hand camera {dev}")
        threading.Thread(target=self._hand_loop, daemon=True, name="cam-hand").start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 10.0 and any(self.frames[c] is None for c in ("top", "side", "hand")):
            time.sleep(0.1)
        missing = [c for c in ("top", "side", "hand") if self.frames[c] is None]
        if "top" in missing:
            self.close()
            raise RigError("top camera gives no frames (is Studio or another program holding the cameras?)")
        if missing:
            log.warning("cameras without frames after 10 s: %s", missing)

    def _put(self, name, rgb):
        with self.lock:
            self.frames[name], self.stamp[name] = rgb, time.monotonic()

    def _rs_loop(self, name):
        while self.running:
            try:
                cf = self.pipes[name].wait_for_frames(timeout_ms=2000).get_color_frame()
                if cf:
                    self._put(name, np.asanyarray(cf.get_data()).copy())
            except Exception:
                time.sleep(0.03)

    def _hand_loop(self):
        while self.running:
            ok, bgr = self.hand.read()
            if ok:
                self._put("hand", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                time.sleep(0.03)

    def read(self, cam: str) -> np.ndarray | None:
        with self.lock:
            v = self.frames.get(cam)
            return None if v is None else v.copy()

    def age(self, cam: str) -> float:
        return time.monotonic() - self.stamp[cam] if self.stamp[cam] else float("inf")

    def close(self):
        self.running = False
        for p in self.pipes.values():
            try:
                p.stop()
            except Exception:
                pass
        self.hand.release()


class ServoArm:
    """The follower over the runner's STS3215 driver. `armed=False` (DRY RUN) reads but never writes."""

    FOLLOWER_SERIAL = "5C94084974"

    def __init__(self, kin: Kinematics, armed: bool = False, torque_pct: int = 50):
        spec = importlib.util.spec_from_file_location("so101_real_deploy", ROOT / "scripts/so101_real_deploy.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.kin, self.armed = kin, armed
        self.bus = mod.SafeSTS3215(mod.find_serial_port(self.FOLLOWER_SERIAL, "/dev/ttyACM0"))
        self.bus.disable_torque_all()
        self.bus.set_torque_limit_pct(torque_pct)
        self.last_cmd = self.read()

    def read(self) -> np.ndarray:
        return self.kin.m100_from_ticks(self.bus.read_positions_ticks())

    def write(self, m100):
        self.last_cmd = np.asarray(m100, np.float32)
        if self.armed:
            self.bus.write_goal_positions_ticks(self.kin.ticks_from_m100(m100))

    def torque_off(self):
        self.armed = False
        self.bus.disable_torque_all()


class ReplayArm:
    """The recorded joint states as the arm. Commands are compared with the recorded command, never executed."""

    def __init__(self, session: ReplaySession):
        self.s, self.armed = session, False
        self.last_cmd = session.states[0].copy()
        self.cmd_err: list[float] = []

    def read(self) -> np.ndarray:
        return self.s.states[min(self.s.k, self.s.n - 1)]

    def write(self, m100):
        self.last_cmd = np.asarray(m100, np.float32)
        self.cmd_err.append(float(np.abs(self.last_cmd[:5] - self.s.actions[min(self.s.k, self.s.n - 1)][:5]).max()))
        self.s.k = min(self.s.k + 1, self.s.n - 1)

    def torque_off(self):
        pass


class MockArm:
    """A perfect arm in software: it reaches every command at once. The gripper stops at the brick's width (12.8 units,
    as recorded) when it closes near the brick the rig is after, so grasp detection, lift and release work."""

    def __init__(self, kin: Kinematics, start, near_brick):
        self.kin, self.armed, self.near = kin, False, near_brick
        self.state = np.asarray(start, np.float32).copy()
        self.last_cmd = self.state.copy()
        self.blocked = False

    def read(self) -> np.ndarray:
        return self.state.copy()

    def write(self, m100):
        cmd = np.asarray(m100, np.float32)
        self.last_cmd = cmd.copy()
        s = cmd.copy()
        closing = cmd[5] < 12.8
        if closing and (self.blocked or (self.state[5] >= 12.8 and self.near(cmd))):
            self.blocked, s[5] = True, 12.8
        elif not closing or cmd[5] > 14:
            self.blocked = False
        self.state = s

    def torque_off(self):
        pass


# ------------------------------------------------------------------------------------------------ policies
class ReplayPolicy:
    """The recorded commands as the policy's chunk: a perfect imitation, to exercise the loop without a model."""
    label = "recorded actions (replay)"

    def __init__(self, session: ReplaySession):
        self.s, self.last_ms = session, 0

    def predict_chunk(self, images, task, state) -> np.ndarray:
        a = self.s.actions[self.s.k:self.s.k + 50]
        return a if len(a) else self.s.actions[-1:]


class HoldPolicy:
    """Commands the current pose. For dry runs before a checkpoint exists: nothing moves, the watchdog must act."""
    label = "hold still (no checkpoint)"
    last_ms = 0

    def predict_chunk(self, images, task, state) -> np.ndarray:
        return np.repeat(np.asarray(state, np.float32)[None], 50, 0)


class RealIKTeacher:
    """Scripted pick and place on the real arm from the tracked brick pose (no learning): min-jerk joint move to a
    hover pose 6 cm above the brick, straight descent to the recorded grasp height, close, lift; for PLACE: carry at
    12 cm, lower over the drop point, open. Grasp height and opening come from the recordings: the gripperframe sits at
    z ~ -10 mm at a recorded grasp (14:12 calibration with its zero offsets), the gripper opens to ~30 units."""
    label = "IK teacher (real arm, scripted)"
    last_ms = 0
    OPEN, CLOSE = 35.0, 0.0
    GRASP_Z, HOVER_DZ, CARRY_Z, RELEASE_Z = -0.008, 0.06, 0.12, 0.07

    def __init__(self, rig):
        self.rig, self.kin = rig, rig.kin

    def _line(self, a, b, yaw, grip, speed=0.06, seed=None, vw=0.10, tol=0.006):
        """Cartesian straight line a -> b at `speed` m/s, IK every step (seeded with the previous solution). `vw` is
        how hard the tool is kept pointing down (the 5-joint arm cannot do that everywhere), `tol` the allowed
        position error: tight for the descent and grasp, loose for transport."""
        n = max(2, int(np.linalg.norm(np.asarray(b) - np.asarray(a)) / speed * FPS))
        q = seed if seed is not None else self.rig.arm.last_cmd
        for i in range(1, n + 1):
            p = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * (i / n)
            arm, err, _ = self.kin.reach(p, yaw, q, vertical_weight=vw, tol=min(tol, 0.004))
            if err > tol:
                raise RigError(f"IK teacher: pose {np.round(p * 1000).tolist()} mm unreachable (off by {err * 1000:.0f} mm)")
            q = np.append(arm, grip).astype(np.float32)
            self.rig._tick(q)
        return q

    def _joint(self, target, seconds=1.5):
        a, b = self.rig.arm.last_cmd.astype(np.float64), np.asarray(target, np.float64)
        n = max(int(seconds * FPS), int(np.abs(b[:5] - a[:5]).max() / 1.2))
        for i in range(1, n + 1):
            s = i / n
            self.rig._tick(a + (10 * s**3 - 15 * s**4 + 6 * s**5) * (b - a))

    def _grip(self, value, frames=20):
        q = self.rig.arm.last_cmd.copy()
        for k in range(1, frames + 1):
            q[5] = q[5] + (value - q[5]) * (k / frames)
            self.rig._tick(q)

    def pick(self, xy, yaw) -> None:
        hover = np.array([xy[0], xy[1], self.GRASP_Z + self.HOVER_DZ])
        arm, err, _ = self.kin.reach(hover, yaw, self.rig.arm.last_cmd, vertical_weight=0.06)
        if err > 0.006:
            raise RigError(f"IK teacher: hover above {np.round(np.asarray(xy) * 1000).tolist()} mm unreachable")
        self._joint(np.append(arm, self.OPEN))
        self._line(hover, [xy[0], xy[1], self.GRASP_Z], yaw, self.OPEN, speed=0.04, vw=0.06)
        self._grip(self.CLOSE, 25)
        self._line([xy[0], xy[1], self.GRASP_Z], [xy[0], xy[1], self.GRASP_Z + 0.07], yaw, self.CLOSE, speed=0.05,
                   vw=0.03, tol=0.015)

    def place(self, xy) -> None:
        now = self.kin.tcp(self.rig.arm.last_cmd)
        up = [now[0], now[1], max(now[2], self.CARRY_Z)]
        q = self._line(now, up, None, self.CLOSE, vw=0.015, tol=0.025)
        q = self._line(up, [xy[0], xy[1], self.CARRY_Z], None, self.CLOSE, speed=0.10, seed=q, vw=0.015, tol=0.025)
        self._line([xy[0], xy[1], self.CARRY_Z], [xy[0], xy[1], self.RELEASE_Z], None, self.CLOSE, speed=0.05, seed=q,
                   vw=0.015, tol=0.02)
        self._grip(self.OPEN, 15)
        for _ in range(15):
            self.rig._tick(self.rig.arm.last_cmd)


class LeRobotChunkPolicy:
    """A LeRobot 0.7 checkpoint (Pi0.5 / SmolVLA) with its own pre/post-processors; bf16 autocast on xpu/cuda."""

    def __init__(self, path: str, device: str = "xpu"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.device, self.bf16 = torch, device, device in ("xpu", "cuda")
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        self.policy = get_policy_class(self.cfg.type).from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.cfg, pretrained_path=path,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.keys = list(self.cfg.image_features)
        self.label, self.last_ms = f"{self.cfg.type} {Path(path).parent.name} on {device}", 0
        # Every checkpoint before real v3: combined prompt, state/actions in the 01:52 follower calibration
        # (sim training and the Build-68 recordings). A deploy_contract.json (real v3) overrides both.
        self.prompts, self.calib = "combined", CALIB_OLD
        for c in (Path(path) / "deploy_contract.json", Path(path).parent / "deploy_contract.json",
                  Path(path).parent.parent / "deploy_contract.json"):
            if c.is_file():
                con = json.loads(c.read_text())
                pr = con.get("prompts", {})
                self.prompts = "split" if pr.get("combined") is None and pr.get("pick") else "combined"
                fc = con.get("follower_calibration")
                fc = next(iter(fc.values())) if isinstance(fc, dict) and fc else fc
                if fc:
                    self.calib = ROOT / fc if not Path(fc).is_absolute() else Path(fc)
                break
        self.label += f" [{self.prompts} prompts, {Path(self.calib).name}]"
        self.predict_chunk({k.split(".")[-1]: np.zeros((*self.cfg.image_features[k].shape[1:], 3), np.uint8) for k in self.keys},
                           PROMPT_PICK, np.zeros(6, np.float32))      # warm-up

    def predict_chunk(self, images, task, state) -> np.ndarray:
        torch = self.torch
        batch = {"observation.state": torch.as_tensor(np.asarray(state), dtype=torch.float32), "task": task}
        for key in self.keys:
            im = images[key.split(".")[-1]]
            shape = self.cfg.image_features[key].shape
            if im.shape[:2] != (shape[1], shape[2]):
                im = cv2.resize(im, (shape[2], shape[1]), interpolation=cv2.INTER_AREA)
            batch[key] = torch.as_tensor(im).permute(2, 0, 1).float() / 255.0
        t0 = time.perf_counter()
        batch = self.pre(batch)
        with torch.inference_mode():
            if self.bf16:
                with torch.autocast(self.device, dtype=torch.bfloat16):
                    out = self.policy.predict_action_chunk(batch)
            else:
                out = self.policy.predict_action_chunk(batch)
        out = self.post(out)
        self.last_ms = round((time.perf_counter() - t0) * 1000)
        arr = out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out, np.float32)
        return arr.reshape(-1, arr.shape[-1])[:, :6]


# ------------------------------------------------------------------------------------------ policy inputs
class ObservationBuilder:
    """Camera frames -> the three policy images, as the v3 dataset builder made them (deploy_contract.json)."""

    def __init__(self, geom: TopGeometry, side_cutout: bool = True, device: str | None = None):
        self.geom, self.want_cutout, self.device = geom, side_cutout, device
        self._cutout, self.cutout_note = None, ""

    def top(self, raw_top, mode: str, src_xy=None, dst_xy=None) -> np.ndarray:
        img = self.geom.warp(raw_top)
        src = world_to_topdown_pixel(np.asarray(src_xy, float)[:2]) if mode in ("pick", "combined") and src_xy is not None else None
        dst = world_to_topdown_pixel(np.asarray(dst_xy, float)[:2]) if mode in ("place", "combined") and dst_xy is not None else None
        return annotate_top_source_goal(img, src_uv=src, dst_uv=dst)

    def side(self, raw_side) -> np.ndarray:
        h, w = raw_side.shape[:2]
        cw = int(round(h * 4 / 3))
        sd = cv2.resize(raw_side[:, (w - cw) // 2:(w - cw) // 2 + cw], (640, 480), interpolation=cv2.INTER_AREA)
        if self.want_cutout and self._cutout is None and not self.cutout_note:
            try:
                from src.chain.perception import PYLIB
                import sys
                if PYLIB.is_dir() and str(PYLIB) not in sys.path:
                    sys.path.append(str(PYLIB))
                from src.vision.above_table_cutout import AboveTableCutout
                self._cutout = AboveTableCutout(weights=str(Path.home() / ".cache/so101-yoloe/yoloe-11s-seg.pt"),
                                                device=self.device, mask_ema=1.0)      # stateless, as in the v3 build
            except Exception as exc:
                self.cutout_note = f"side cutout unavailable ({type(exc).__name__}: {exc}); raw side image used"
                log.warning(self.cutout_note)
        return self._cutout.apply(sd) if self._cutout is not None else sd

    @staticmethod
    def hand(raw_hand) -> np.ndarray:
        return raw_hand if raw_hand.shape[:2] == (480, 640) else cv2.resize(raw_hand, (640, 480), interpolation=cv2.INTER_AREA)

    def build(self, frames: dict, mode: str, src_xy, dst_xy) -> dict:
        black = np.zeros((480, 640, 3), np.uint8)
        return {"top": self.top(frames["top"], mode, src_xy, dst_xy),
                "side": self.side(frames["side"]) if frames.get("side") is not None else black,
                "hand": self.hand(frames["hand"]) if frames.get("hand") is not None else black}


# ----------------------------------------------------------------------------------------------------- rig
class RealRig:
    ladder = ("policy", "policy", "policy")       # the PICK policy is the pick-only policy; no scripted grasp here
    horizon = 25
    pick_budget = 420        # recorded PICKs take 190-370 frames from first motion to the lift (pauses included)
    fuse_pick_place = False  # PICK and PLACE are separate prompts
    stage_backends = None                         # filled in __init__

    def __init__(self, on_step, *, source: str = "replay", session: str | None = None, episode: int = 0,
                 checkpoint: str | None = None, policy: str = "auto", device: str = "xpu", geometry: str = "prep",
                 detector_device: str = "cpu", side_cutout: bool = True, armed: bool = False, max_step_deg: float = 6.0,
                 torque_pct: int = 50, force_calib: bool = False):
        self.on_step, self.source, self.max_step_deg = on_step, source, max_step_deg
        self.kin = Kinematics()
        try:
            self.geom = TopGeometry.from_prep(PREP_DIR / "calib.json") if geometry == "prep" else TopGeometry.from_rig()
            self.geom.load_3d()          # physical camera + drift reference (configs/calibration/top_camera_3d_*.json)
        except (ValueError, OSError) as exc:
            log.warning("training geometry not usable (%s); using the rig camera calibration", exc)
            self.geom = TopGeometry.from_rig()
        self.perception = TopPerception(self.geom, BrickDetector(device=detector_device))
        self.obs_builder = ObservationBuilder(self.geom, side_cutout, None if device == "xpu" else device)
        summ = json.loads((PREP_DIR / "summary.json").read_text()) if (PREP_DIR / "summary.json").is_file() else {}
        canon = summ.get("canonical_start_pose", {})
        self.pose = {m: np.array(canon[m]["joints_m100"], np.float32) for m in ("pick", "place") if m in canon}
        self.replay, self.device = None, device
        if source in ("replay", "mock"):
            self.replay = ReplaySession(Path(session or "/tmp/so101-rec100/NoDepth_1705"), episode)
        if source == "replay":
            self.cams, self.arm = self.replay, ReplayArm(self.replay)
        elif source == "mock":
            self.cams = self.replay                       # frozen frame k=0: the scene before the arm moves
            self.arm = MockArm(self.kin, self.pose.get("pick", self.replay.states[0]), self._near_target)
            self.replay = None                            # behaves like a live rig from here on
            self._mock_session = self.cams
        else:
            from src.chain.follower import Calibration, FollowerArm
            self.arm = FollowerArm(Calibration.load(self.kin.calib), torque_pct=torque_pct)   # DRY RUN until armed
            log.warning("follower on %s: %s", self.arm.bus.port, self.arm.calibration_report)
            self.cams = LiveCameras()
            if armed and source == "live":
                self.arm.arm(force=force_calib)
        self.checkpoints = find_checkpoints()
        if checkpoint:
            self.checkpoints = {Path(checkpoint).parent.name: Path(checkpoint), **self.checkpoints}
        if policy == "replay" or (policy == "auto" and source == "replay" and not checkpoint):
            self.policy = ReplayPolicy(self.replay)
        elif checkpoint:
            self.policy = LeRobotChunkPolicy(checkpoint, device)
        elif policy == "ik" or (policy == "auto" and source == "mock"):
            self.policy = RealIKTeacher(self)
        else:
            self.policy = HoldPolicy()
        self.fps, self.steps = FPS, 0
        self.t0 = time.monotonic()
        self.ids = self.overlay = None
        self.inputs: dict[str, np.ndarray] = {}
        self._world: dict = {}
        self._task, self._held, self._z_grasp, self._opened = None, False, None, False
        self._g = deque(maxlen=8)
        self._halt = False
        self._bg, self._bg_img, self._bg_hl = None, None, None
        self._teleop = None
        # IK + VLA fusion (src/chain/fusion.py): the chain attaches its Fusion (twin, page callbacks) here
        self.fusion, self.fusion_on, self.fusion_ckpt = None, False, None
        self.peter = None                 # Peter's pipeline (src/chain/peter.py) when fusion runs his s4 checkpoint
        self.live_frames = source in ("dry", "live")      # the chain refreshes the page's frames while idle
        self.mode = {"replay": "replay of a real recording", "dry": "real rig, DRY RUN", "live": "REAL RIG, torque on",
                     "mock": "mock arm on a real frame"}[source] if not (source == "live" and not armed) else "real rig, DRY RUN"
        if source == "live" and getattr(self.arm, "armed", False):
            self.mode = "REAL RIG, torque ON"                       # kept from before a restart
        if source in ("dry", "live", "mock"):
            self.ladder = ("policy", "policy", "scripted_ik")      # last rung: the IK teacher
        self.stage_backends = {
            "world": ("top-camera", f"top camera + brick detector ({'recorded' if self.replay else 'live'})"),
            "render": ("reprojection", "top-down reprojection + marker, side cutout, hand"),
            "policy": (self.policy_id(), self.policy.label),
            "arm": ("arm", "recorded joint states (replay)" if self.replay else "software arm (mock)" if source == "mock" else
                    ("SO-101 follower, torque ON" if getattr(self.arm, "armed", False) else "SO-101 follower, DRY RUN (read only)")),
        }
        self.refresh(None)

    # ---- policies -------------------------------------------------------------------------------------------
    @property
    def fuse_pick_place(self) -> bool:
        if self.fusion_on:          # fusion rehearses the pick and the place separately
            return False
        return getattr(self.policy, "prompts", "split") == "combined"

    def policy_id(self) -> str:
        if self.fusion_on:
            return "fusion:" + (self.fusion_ckpt or "ik")
        p = self.policy
        if isinstance(p, LeRobotChunkPolicy):
            return "ckpt:" + next((k for k, v in self.checkpoints.items() if str(v) in p.label or k in p.label), p.label)
        return {ReplayPolicy: "replay", HoldPolicy: "hold", RealIKTeacher: "ik-teacher"}.get(type(p), "policy")

    def policy_options(self) -> list[tuple[str, str, bool, str]]:
        """(id, label, ready, what is missing) for the page's Policy card."""
        opts = [("ik-teacher", RealIKTeacher.label, self.replay is None,
                 "" if self.replay is None else "needs an arm that follows commands (mock, dry or live)"),
                ("hold", HoldPolicy.label, True, "")]
        if self.replay is not None:
            opts.insert(0, ("replay", ReplayPolicy.label, True, ""))
        for name, path in self.checkpoints.items():
            opts.append((f"ckpt:{name}", f"VLA {name}", True, ""))
        # IK + VLA fusion: the move is rehearsed in the physics twin first; only an attempt that reached its goal
        # there is played on the arm (src/chain/fusion.py)
        needs = "" if self.replay is None else "needs an arm that follows commands (mock, dry or live)"
        opts.append(("fusion:ik", "fusion: IK, checked in the twin", self.replay is None, needs))
        for name in self.checkpoints:
            opts.append((f"fusion:{name}", f"fusion: VLA {name} in the twin, IK fallback", self.replay is None, needs))
        return opts

    def set_policy(self, pid: str) -> str:
        """Switch the policy (loads a checkpoint, which can take a minute). One model in memory at a time."""
        if pid.startswith("fusion:"):
            name = pid[7:]
            if self.replay is not None:
                raise RigError("fusion plays rehearsed moves: it needs an arm that follows commands (mock, dry or live)")
            if name != "ik" and name not in self.checkpoints:
                raise RigError(f"unknown checkpoint {name}")
            from src.chain.peter import S4, Peter
            if name != S4:
                self.peter = None
            if name == "ik":
                self.policy = RealIKTeacher(self)
            elif name == S4:                 # IK -> s4 grasp -> IK carry -> s4 release, rehearsed in the twin
                self.policy = RealIKTeacher(self)
                if self.peter is None:
                    self.peter = Peter(str(self.checkpoints[name]), self.device)
            elif not (isinstance(self.policy, LeRobotChunkPolicy) and self.fusion_ckpt == name):
                old, self.policy = self.policy, HoldPolicy()
                del old
                import gc
                gc.collect()
                self.policy = LeRobotChunkPolicy(str(self.checkpoints[name]), self.device)
            self.fusion_on, self.fusion_ckpt = True, None if name == "ik" else name
            if name == S4:
                return f"fusion: {self.peter.label}, rehearsed in the twin, the winner played on the arm"
            return ("fusion: IK rehearsed in the twin, then played on the arm" if name == "ik" else
                    f"fusion: {name} rehearsed in the twin ({self.fusion.samples if self.fusion else 3} tries), "
                    "IK fallback, the winner played on the arm")
        self.fusion_on, self.fusion_ckpt, self.peter = False, None, None
        if pid == "replay":
            if self.replay is None:
                raise RigError("recorded actions need the replay source")
            new = ReplayPolicy(self.replay)
        elif pid == "hold":
            new = HoldPolicy()
        elif pid == "ik-teacher":
            if self.replay is not None:
                raise RigError("the IK teacher needs an arm that follows commands (mock, dry or live)")
            new = RealIKTeacher(self)
        elif pid.startswith("ckpt:") and pid[5:] in self.checkpoints:
            old, self.policy = self.policy, HoldPolicy()
            del old
            import gc
            gc.collect()
            new = LeRobotChunkPolicy(str(self.checkpoints[pid[5:]]), self.device)
        else:
            raise RigError(f"unknown policy {pid}")
        self.policy = new
        return f"{new.label}" + (f" ({new.prompts} prompts)" if hasattr(new, "prompts") else "")

    def _near_target(self, cmd) -> bool:
        """Mock arm: is the gripper at grasp height within 2.5 cm of the brick the current task is after?"""
        if not self._task or not self._task.get("brick_xyz"):
            return False
        p = self.kin.tcp(cmd)
        return p[2] < 0.01 and float(np.hypot(*(p[:2] - np.asarray(self._task["brick_xyz"][:2])))) < 0.025

    # ---- time, frames, world --------------------------------------------------------------------------------
    def now(self) -> float:
        return self.replay.k / FPS if self.replay else time.monotonic() - self.t0

    def raw(self) -> dict:
        """Camera frames; the top frame aligned to the map's reference view (TopGeometry.align: the camera drifts)."""
        out = {c: self.cams.read(c) for c in ("top", "side", "hand")}
        out["top"] = self.geom.align(out["top"])
        return out

    def random_seed(self) -> int:
        s = self.replay or getattr(self, "_mock_session", None)
        return int(np.random.choice(s.episodes_with_video())) if s else 0

    def reset(self, seed: int, count: int = 0, shapes=None, colors=None):
        """Replay: `seed` is the episode to play. Live: forget the tracks and look again."""
        if self.source == "mock":
            self._mock_session.load(seed)
            self.arm = MockArm(self.kin, self.pose.get("pick", self._mock_session.states[0]), self._near_target)
        if self.replay:
            self.replay.load(seed)
            self.arm = ReplayArm(self.replay)
            if isinstance(self.policy, ReplayPolicy):
                self.policy = ReplayPolicy(self.replay)
        self.perception = TopPerception(self.geom, self.perception.detector)
        self._task, self._held, self._z_grasp, self._opened = None, False, None, False
        self.steps = 0
        self.ids = None
        self.refresh(None)

    def refresh(self, ids):
        """Look at the table again. IDs are stable: a brick keeps its B# through moves (matched by its track), new
        bricks get the next free number; `scene_from_world` alone would renumber by position."""
        top = self.geom.align(self.cams.read("top"), force=True)
        if top is None:
            raise RigError("no top camera frame")
        self._look(top)
        fresh = scene_from_world(self._world)
        if self.ids is None:
            self.ids = fresh
        else:
            goal_src = {g.id: g.source_id for g in fresh.goals}
            mine = {g.source_id: g for g in self.ids.goals}
            for g in fresh.goals:
                if g.source_id in mine:
                    mine[g.source_id].xyz, mine[g.source_id].radius, mine[g.source_id].quadrant = g.xyz, g.radius, g.quadrant
                else:
                    g.id = f"G{max([int(x.id[1:]) for x in self.ids.goals] + [0]) + 1}"
                    self.ids.goals.append(g)
                    mine[g.source_id] = g
            seen = {b.source_id: b for b in fresh.bricks}
            for b in self.ids.bricks:
                f = seen.pop(b.source_id, None)
                if f is None:
                    b.visible = False
                    continue
                b.xyz, b.quadrant, b.visible, b.kind, b.color = f.xyz, f.quadrant, f.visible, f.kind, f.color
                b.in_goal = mine[goal_src[f.in_goal]].id if f.in_goal else None
            for f in seen.values():
                f.id = f"B{max([int(x.id[1:]) for x in self.ids.bricks] + [0]) + 1}"
                f.in_goal = mine[goal_src[f.in_goal]].id if f.in_goal else None
                self.ids.bricks.append(f)
        self.overlay = self.perception.planner_image(top, self.ids)

    def _look(self, top):
        """One perception update (detector ~40-50 ms on a CPU): world and, through the tracks, the IDs' positions."""
        state = self.arm.read()
        if self._held:
            self.perception.hold(self.perception.held_id, self.kin.tcp(state)[:2])
        self._world = self.perception.update(top, self.now(), dict(zip(JOINTS_SHORT, np.round(state, 2).tolist())),
                                             {"gripper_m100": float(state[5]), "tcp": np.round(self.kin.tcp(state), 4).tolist(),
                                              "units": "joints in m100 (14:12 calibration)"})

    def _cached_overlay(self, top, highlight):
        """Live: the detector must not run in the 30 Hz control thread; a background thread keeps world and picture."""
        if self._bg is None:
            def work():
                while True:
                    t = self.geom.align(self.cams.read("top"))
                    if t is not None:
                        try:
                            self._look(t)
                            self._bg_img = (self.perception.planner_image(t, self.ids, self._bg_hl), time.monotonic())
                        except Exception:
                            log.exception("perception thread")
                    time.sleep(0.15)
            self._bg = threading.Thread(target=work, daemon=True, name="perception")
            self._bg.start()
        self._bg_hl = highlight
        return self._bg_img[0] if self._bg_img else self.overlay

    def world(self) -> dict:
        return self._world

    def frames(self, highlight=None) -> dict:
        raw = self.raw()
        out = {}
        if raw["top"] is not None:
            out["top"] = cv2.resize(raw["top"], (640, 360), interpolation=cv2.INTER_AREA)
            if self.replay:        # replay is not real-time: look again on every published frame
                self._look(raw["top"])
            out["overlay"] = self.perception.planner_image(raw["top"], self.ids, highlight) if self.replay else \
                self._cached_overlay(raw["top"], highlight)
        if raw["hand"] is not None:
            out["wrist"] = raw["hand"]
        if raw["side"] is not None:
            out["inspect"] = cv2.resize(raw["side"], (640, 360), interpolation=cv2.INTER_AREA)
        for k, v in self.inputs.items():
            out["p_" + k] = v
        return out

    # ---- signals for the watchdog ---------------------------------------------------------------------------
    def _signals(self) -> tuple[float, bool, float]:
        """(gripper opening 0..1, brick held, lift in mm) from the gripper and FK, as the recordings define them:
        the gripper rests closed (~2), opens to 23-50, and stays blocked at ~10-20 on a brick while commanded shut."""
        state = self.arm.read()
        g, cmd = float(state[5]), float(self.arm.last_cmd[5])
        self._g.append(g)
        if g > 18:
            self._opened = True
        steady = len(self._g) >= 6 and (max(self._g) - min(self._g)) < 2.5
        held = self._opened and cmd < 6.0 and 6.5 < g < 26.0 and steady
        z = float(self.kin.tcp(state)[2])
        if held and not self._held:
            self._z_grasp = z
        if not held and g > 18:
            self._z_grasp = None if not self._held else self._z_grasp
        self._held = held
        lift = 1000 * (z - self._z_grasp) if held and self._z_grasp is not None else 0.0
        return float(np.clip(g / 30.0, 0, 1)), held, lift

    def obs(self, task, step) -> Obs:
        g, held, lift = self._signals()
        goal = task.get("goal_xyz")
        tcp = self.kin.tcp(self.arm.read())
        dist = None if goal is None else 1000 * float(np.hypot(*(tcp[:2] - np.asarray(goal[:2], float))))
        radius = next((1000 * gg.radius for gg in self.ids.goals if gg.id == task.get("goal")), 95.0)
        return Obs(step, g, held, lift, dist, radius + 20)

    # ---- motion ---------------------------------------------------------------------------------------------
    def _safe(self, target) -> np.ndarray:
        """Per-step clamp: joint limits, slew limit, and no command that puts the gripper frame under the table."""
        cur = self.arm.last_cmd.astype(np.float64)
        lim = self.max_step_deg * self.kin.units_per_deg()
        t = cur + np.clip(np.asarray(target, np.float64) - cur, -lim, lim)
        t[:5], t[5] = np.clip(t[:5], -100, 100), np.clip(t[5], 0, 100)
        if self.kin.tcp(t)[2] < -0.02 and self.kin.tcp(t)[2] < self.kin.tcp(cur)[2]:
            t[:5] = cur[:5]            # hold the arm, let the gripper move
        return t.astype(np.float32)

    def _tick(self, target):
        t1 = time.monotonic()
        self.arm.write(self._safe(target))
        self.steps += 1
        self.on_step()
        if self._halt:
            raise Halted()
        if not self.replay:
            time.sleep(max(0.0, 1.0 / FPS - (time.monotonic() - t1)))

    def move_to(self, pose_name: str, seconds: float = 2.0, keep_gripper: bool = True):
        """Joint-space min-jerk move to a recorded start pose. Replay: the recording moves by itself, nothing to do."""
        if self.replay or pose_name not in self.pose:
            return
        a, b = self.arm.read().astype(np.float64), self.pose[pose_name].astype(np.float64)
        if keep_gripper:
            b[5] = self.arm.last_cmd[5]
        n = max(int(seconds * FPS), int(np.abs(b[:5] - a[:5]).max() / 1.2))      # at most ~36 units/s
        for i in range(1, n + 1):
            s = i / n
            self._tick(a + (10 * s**3 - 15 * s**4 + 6 * s**5) * (b - a))

    def _run(self, mode: str, prompt: str, src_xy, dst_xy, done, limit: int) -> str:
        """Chunks until `done()` says so. -> reason it stopped."""
        n = 0
        while n < limit:
            frames = self.raw()
            if frames["top"] is None:
                raise RigError("no top camera frame")
            self.inputs = self.obs_builder.build(frames, mode, src_xy, dst_xy)
            units = self._units()
            chunk = units.to_arm(self.policy.predict_chunk(self.inputs, prompt, units.to_policy(self.arm.read())))
            for a in chunk[:self.horizon]:
                self._tick(a)
                n += 1
                why = done()
                if why:
                    return why
                if self.replay and self.replay.k >= self.replay.n - 1:
                    return "recording ended"
        return "step limit"

    # ---- skills ---------------------------------------------------------------------------------------------
    def _brick_track(self, task):
        return next((b for b in self._world.get("bricks", []) if b.get("name") == task.get("brick_source")), None)

    def _require_torque(self):
        if self.source == "live" and not getattr(self.arm, "armed", False):
            raise RigError("torque is off: press Torque ON (commands would not move the arm)")

    def aim(self, xy, yaw=None, height: float = 0.03) -> dict:
        """IK check: hover the gripper `height` above a point and report where FK says the tool is. The operator sees
        the real offset between jaws and brick; nothing closes."""
        self._require_torque()
        self._halt = False
        t = RealIKTeacher(self)
        target = np.array([xy[0], xy[1], t.GRASP_Z + height])
        arm, err, vw = self.kin.reach(target, yaw, self.arm.last_cmd, vertical_weight=0.06)
        t._joint(np.append(arm, t.OPEN), seconds=2.0)
        for _ in range(20):
            self._tick(self.arm.last_cmd)
        reached = self.kin.tcp(self.arm.read())
        return {"target_mm": np.round(target * 1000).tolist(), "commanded_fk_mm": np.round(self.kin.tcp(self.arm.last_cmd) * 1000).tolist(),
                "measured_fk_mm": np.round(reached * 1000).tolist(), "ik_error_mm": round(err * 1000, 1), "tool_down_weight": vw,
                "sag_mm": np.round((reached - self.kin.tcp(self.arm.last_cmd)) * 1000, 1).tolist()}

    def attempt_pick(self, task, strategy: str, fault: str | None, budget: int) -> dict:
        self._require_torque()
        self._task, self._opened, self._z_grasp, self._halt = task, False, None, False
        self._last_strategy = strategy
        self._g.clear()
        self.move_to("pick", keep_gripper=False)
        src = task["brick_xyz"]
        if fault == "miss" and strategy != "scripted_ik":     # jaws close 5 cm above the brick
            RealIKTeacher.GRASP_Z, keep = 0.042, RealIKTeacher.GRASP_Z
            try:
                RealIKTeacher(self).pick(src[:2], None)
            finally:
                RealIKTeacher.GRASP_Z = keep
            return {"ok": False, "detail": "jaws closed above the brick (injected miss)"}
        if fault == "stall":
            hold = self.arm.read()
            for _ in range(budget + 40):
                self._tick(hold)
            return {"ok": False, "detail": "policy did not move (injected stall)"}

        if self.fusion_on:
            return self._fusion_pick(task, strategy, budget)

        def done():
            g, held, lift = self._signals()
            return "lifted" if held and lift >= 35.0 else ""
        if strategy == "scripted_ik" or isinstance(self.policy, RealIKTeacher):
            tr = self._brick_track(task)
            RealIKTeacher(self).pick(src[:2], (tr or {}).get("yaw_rad"))
            for _ in range(8):
                self._tick(self.arm.last_cmd)
            why = "lifted" if done() else "no grasp after the IK pick"
        elif self.fuse_pick_place:    # combined-prompt policy: the same run continues in place()
            why = self._run("combined", PROMPT_COMBINED, src, task.get("goal_xyz"), done, 650)
        else:
            why = self._run("pick", PROMPT_PICK, src, None, done, 650)
        if why != "lifted":
            return {"ok": False, "detail": f"no lift ({why})"}
        tr = self._brick_track(task)
        self.perception.hold(tr["id"] if tr else None, self.kin.tcp(self.arm.read())[:2])
        return {"ok": True, "detail": f"holding {task['brick']}, lifted {self._signals()[2]:.0f} mm ({self.policy.label})"}

    def place(self, task) -> dict:
        self._task = task
        if self.fusion_on:
            return self._fusion_place(task)
        ik = isinstance(self.policy, RealIKTeacher) or getattr(self, "_last_strategy", "") == "scripted_ik"
        if not self.fuse_pick_place and not ik:
            self.move_to("place")
        state = {"released": None, "n": 0}

        def done():
            state["n"] += 1
            g, held, lift = self._signals()
            if state["released"] is None and not held and (self.arm.last_cmd[5] > 8.0 or g > 20.0 or g < 5.0):
                state["released"] = state["n"]
            return "released" if state["released"] is not None and state["n"] - state["released"] >= 15 else ""
        if ik:
            RealIKTeacher(self).place(task["goal_xyz"][:2])
            why = "released"
        elif self.fuse_pick_place:
            why = self._run("combined", PROMPT_COMBINED, task.get("brick_xyz"), task["goal_xyz"], done, 650)
        else:
            why = self._run("place", PROMPT_PLACE, None, task["goal_xyz"], done, 650)
        release_tcp = self.kin.tcp(self.arm.last_cmd)
        self.perception.hold(None)
        if why not in ("released", "recording ended"):
            return {"ok": False, "detail": f"no release ({why})"}
        self.retreat()
        return self._place_result(task, release_tcp)

    def _place_result(self, task, release_tcp) -> dict:
        """Where the brick lies after a release, from a fresh look (mock: from where the jaws opened)."""
        if self.source == "mock":
            off = 1000 * float(np.hypot(*(release_tcp[:2] - np.asarray(task["goal_xyz"][:2]))))
            return {"ok": off < 60, "detail": f"mock: released {off:.0f} mm from the {task['goal']} drop point (the frozen camera frame cannot confirm it)"}
        self.refresh(self.ids)
        b = next((x for x in self.ids.bricks if x.id == task["brick"]), None)
        goal = task["goal"]
        if b is None:
            return {"ok": False, "detail": f"released, but {task['brick']} is not visible afterwards"}
        off = 1000 * float(np.hypot(*(np.asarray(b.xyz[:2]) - np.asarray(task["goal_xyz"][:2]))))
        ok = b.in_goal == goal or (goal.startswith("Q") and off < 45) or off < 60
        return {"ok": bool(ok), "detail": f"{task['brick']} lies {off:.0f} mm from the {goal} drop point" + (f", in {b.in_goal}" if b.in_goal else "")}

    # ---- IK + VLA fusion -------------------------------------------------------------------------------------
    def _grip_units(self):
        """The gripper speaks the training calibration in the twin: the 14:12 recalibration moved its zero by
        ~560 ticks, so 14:12 radians put the sim's 'closed' (-0.13 rad) at m100 32, inside the real open range.
        Through raw encoder counts to the 01:52 file and real_align's mapping, closed -> ~0, grasp-open -> 21."""
        if getattr(self, "_grip_u", None) is None:
            from src.chain.follower import Calibration, Units
            self._grip_u = Units(Calibration.load(self.kin.calib), Calibration.load(CALIB_OLD))
        return self._grip_u

    def twin_q(self, m100) -> np.ndarray:
        """Real arm m100 (14:12) -> twin joint angles: arm through the 14:12 FK, gripper through the training file."""
        from src.sim.real_align import rad_from_m100
        q = self.kin.q_from_m100(m100)
        q[5] = rad_from_m100(self._grip_units().to_policy(np.asarray(m100, np.float32)), CALIB_OLD)[5]
        return q

    def twin_m100(self, q) -> np.ndarray:
        """Twin joint angles -> real arm m100 (14:12); the inverse of twin_q."""
        from src.sim.real_align import m100_from_rad
        m = np.asarray(self.kin.m100_from_q(q), np.float64)
        m[5] = self._grip_units().to_arm(m100_from_rad(np.asarray(q, float)).astype(np.float32))[5]
        return m

    def _play(self, q_rows) -> np.ndarray | None:
        """Play rehearsed joint targets (model radians, one row per control step) through the safety layer.
        -> FK of the command at which the jaws opened (None if they never did)."""
        released, closed = None, False
        for q in np.asarray(q_rows, float):
            self._tick(self.twin_m100(q))
            g = float(self.arm.last_cmd[5])
            closed = closed or g < 10.0
            if released is None and closed and g > 20.0:
                released = self.kin.tcp(self.arm.last_cmd)
        return released

    def _fusion_pick(self, task, strategy: str, budget: int) -> dict:
        from src.chain.fusion import Stop
        if self.fusion is None:
            raise RigError("fusion needs the chain's twin (start the page through src.chain.server)")
        vla = None
        if strategy != "scripted_ik" and isinstance(self.policy, LeRobotChunkPolicy):
            vla = (self.policy, self.fusion_ckpt)
        q = self.twin_q(self.arm.read())
        try:
            peter = self.peter if strategy != "scripted_ik" else None
            plan = self.fusion.rehearse_pick(self._world, q, task, vla=None if peter else vla,
                                             budget=min(budget, 360), peter=peter)
            if not plan.ok:
                return {"ok": False, "detail": plan.detail}
            att = plan.attempt
            if not self.fusion.wait_approval(att):
                return {"ok": False, "detail": f"operator rejected rehearsal {att.id}"}
        except Stop:
            raise Halted()
        att.status = "executed"
        self.fusion.on_report(att)
        self._play(plan.q)
        for _ in range(8):
            self._tick(self.arm.last_cmd)
        g, held, lift = self._signals()
        ok = held and lift >= 25.0
        att.status = "real_ok" if ok else "real_failed"
        att.real = f"real: {'holding' if held else 'not holding'}, lift {lift:.0f} mm"
        self.fusion.on_report(att)
        if not ok:
            self.fusion.twin.ex.held = None
            return {"ok": False, "detail": f"rehearsal {att.id} ({att.strategy}) reached the goal in the twin, "
                                           f"but the real arm is {'holding' if held else 'not holding'} the brick "
                                           f"(lift {lift:.0f} mm)"}
        tr = self._brick_track(task)
        self.perception.hold(tr["id"] if tr else None, self.kin.tcp(self.arm.read())[:2])
        return {"ok": True, "detail": f"holding {task['brick']}, lifted {lift:.0f} mm "
                                      f"(rehearsal {att.id}: {att.strategy})"}

    def _fusion_place(self, task) -> dict:
        from src.chain.fusion import Stop
        try:
            plan = self.fusion.rehearse_place(task)
            if not plan.ok:
                return {"ok": False, "detail": plan.detail + "; the arm keeps the brick"}
            att = plan.attempt
            if not self.fusion.wait_approval(att):
                return {"ok": False, "detail": f"operator rejected rehearsal {att.id}; the arm keeps the brick"}
        except Stop:
            raise Halted()
        att.status = "executed"
        self.fusion.on_report(att)
        release_tcp = self._play(plan.q)
        self.perception.hold(None)
        self.fusion.twin.ex.held = None
        self.move_to("pick", keep_gripper=False)
        res = self._place_result(task, release_tcp if release_tcp is not None else self.kin.tcp(self.arm.last_cmd))
        att.status, att.real = ("real_ok" if res["ok"] else "real_failed"), "real: " + res["detail"]
        self.fusion.on_report(att)
        return res

    def retreat(self):
        """After the release: open, then back to the PICK start pose (the camera's view is clear there)."""
        if self.replay:
            while self.replay.k < self.replay.n - 1:      # the recording retreats by itself
                self._tick(self.replay.actions[self.replay.k])
            return
        q = self.arm.read().astype(np.float64)
        q[5] = 30.0
        for _ in range(10):
            self._tick(q)
        self.move_to("pick", keep_gripper=False)

    def investigate(self, brick_id, brick_source, version=1, extra_frames=0) -> dict:
        """Carry the brick to the inspection pose. No inspection model runs on the real rig yet, so the verdict is
        'uncertain': the planner then treats the brick as a reject, which is the safe side."""
        self.move_to("place")
        return {"brick": brick_id, "routine": f"inspect_v{version}", "verdict": "uncertain", "score": None, "faces": {},
                "reason": "inspection pose reached; no inspection model is wired on the real rig yet"}

    def recover(self):
        self._task = None
        self.perception.hold(None)
        if self.replay:
            return
        q = self.arm.read().astype(np.float64)
        q[5] = 30.0
        for _ in range(10):
            self._tick(q)
        self.move_to("pick", keep_gripper=False)

    def _units(self):
        """Arm m100 (14:12) <-> the policy's calibration (translated through raw encoder counts)."""
        from src.chain.follower import Calibration, Units
        pc = getattr(self.policy, "calib", None)
        key = str(pc)
        if getattr(self, "_units_key", None) != key:
            self._units_cache = Units(Calibration.load(self.kin.calib), Calibration.load(pc) if pc else None)
            self._units_key = key
        return self._units_cache

    def set_torque(self, on: bool, force: bool = False) -> str:
        """Torque on (live only, owner present) or off. Torque on refuses a calibration mismatch unless forced."""
        if not hasattr(self.arm, "arm"):
            raise RigError("this rig has no real arm")
        if on:
            if self.source != "live":
                raise RigError("torque needs --rig live (this is a dry run)")
            self.arm.arm(force=force)
            self._halt = False
            return "TORQUE ON"
        self.arm.torque_off()
        return "torque off"

    def set_teleop(self, on: bool) -> str:
        """Manual takeover with the leader arm. The policy loop is halted while teleop runs; afterwards the chain
        continues from wherever the operator left the arm (the next task starts with a move to its start pose)."""
        from src.chain.follower import Calibration, Teleop
        if not hasattr(self.arm, "arm"):
            raise RigError("teleop needs the real follower (rig dry or live)")
        if on:
            if self.source != "live":
                raise RigError("teleop moves the follower: start the page with --rig live")
            if self._teleop is None:
                self._teleop = Teleop(self.arm, Calibration.load(LEADER_1412), max_step_deg=self.max_step_deg)
            self._halt = True
            if not self.arm.armed:
                self.arm.arm()
            self._teleop.start()
            return "TELEOP: the leader arm drives the follower"
        if self._teleop is not None:
            self._teleop.stop()
        self._halt = False
        return "teleop off: follower holds its pose"

    def arm_status(self) -> dict:
        st = self.arm.status() if hasattr(self.arm, "status") else {"armed": False}
        if st.get("armed") is not None and getattr(self, "_teleop", None) is not None:
            st["teleop"], st["teleop_error"] = self._teleop.on, self._teleop.error
        return st

    def halt(self, estop: bool = False):
        """Stop sending commands. `estop` also switches the servo torque off."""
        self._halt = True
        if estop:
            self.arm.torque_off()


def find_checkpoints(roots=(Path.home() / "so101-models",), limit: int = 30) -> dict[str, Path]:
    """LeRobot policy folders (config.json with a "type") under ~/so101-models, by a short name."""
    out = {}
    for root in roots:
        if not root.is_dir():
            continue
        # ** does not descend into symlinked folders: add top-level links (grabplus_latest -> the newest step)
        links = [d / "config.json" for d in sorted(root.iterdir()) if d.is_symlink() and (d / "config.json").is_file()]
        for cfg in links + sorted(root.glob("**/config.json")):
            if len(out) >= limit or ".cache" in cfg.parts:
                continue
            try:
                t = json.loads(cfg.read_text()).get("type")
            except (OSError, ValueError):
                continue
            if t in ("pi05", "pi0", "smolvla", "act", "diffusion"):
                d = cfg.parent
                name = d.parent.name if d.name == "pretrained_model" else d.name
                out[f"{t}/{name}"] = d
    return out
