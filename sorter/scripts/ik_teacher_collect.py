#!/usr/bin/env python3
"""IK teacher on the real SO-101: records grasp pieces for path A's SmolVLA automatically, from offset starts.

    PY=~/so101-vla-env/bin/python; T=~/ik_teacher
    $PY $T/ik_teacher_collect.py                        # dry run: cameras, detection, plan with FK heights; no motion
    $PY $T/ik_teacher_collect.py --check --go           # hover centred over 4-5 bricks: hand camera vs the operators
    $PY $T/ik_teacher_collect.py --single --go          # one grasp at half speed, Enter before every phase
    $PY $T/ik_teacher_collect.py --loop 80 --go         # the loop; q + Enter stops after the cycle, Ctrl+C parks now
    python ik_teacher_collect.py --offline datasets/top_2026-12-05/0001 --loop 2 --go   # no hardware (simulated arm)

One cycle: the arm stands in the recordings' rest pose (out of the top camera's view); the top camera finds the bricks
by colour (plates and bricks in plates ignored) and maps them to the table in FK coordinates (ik_teacher_calib.json,
fitted to the operators' grasps); a brick is chosen (the least recorded kind first). The arm moves high above a start
pose near the brick and down to it: 3.2-5.5 cm (jaw tips), offset sideways 0-3 cm (25 % under 0.5 cm, 50 % 0.5-2,
25 % 2-3) and turned +-20 deg, gripper open like the operators (26.5). After the sag is corrected there, the piece is
recorded at 30 Hz: still for 3 frames; sideways and turn corrected while the tips stay at least 3.2 cm up (8 mm over
the brick's top); straight down to the operators' grasp height (a plane through their lowest points); close (command 1
as the leader); lift 5.5 cm; end. action = the joint goal sent (sag compensation included), state = the measured
joints, top 1280x720 and hand 640x480 images, prompt 'pick up the <colour> <shape> brick'. Afterwards the measured
gripper must stay above the empty-closed value (success). The held brick is set down at a random free spot (inside the
operators' grasp area, 7 cm from other bricks, away from the plates) at a random turn; back to rest.

Raw episodes: <out>/<session>/ep_NNNN/{top,hand}/NNNNNN.jpg, steps.npz, meta.json; ik_teacher_dataset.py turns the
successful, clean ones into a LeRobot v3 dataset like the path A export.

Safety: the runner's driver, safety filter and calibration; torque --torque-pct (60); every step clamped to
--max-step-deg and the calibrated range; the FK floor guard at --floor-cm (-1, as the grasp test); planned pieces must
stay above the operators' lowest-point plane minus 2 mm and below 0.75 of the step limit (or the cycle is skipped);
grasp and set-down points only inside the operators' grasp area; the start pose must be the recorded rest pose; the
top camera must not have moved since the recordings (compared with a recorded frame). Ctrl+C: up, back to rest, torque
off (only there). Nothing moves without --go. Studio and other scripts must not use the arm or cameras meanwhile.
"""
import argparse
import json
import queue
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

try:  # mujoco, pyserial and pyrealsense2: on the robot laptop only ~/so101-vla-env has all three
    import mujoco  # noqa: F401
except ModuleNotFoundError:
    import os
    VLA = Path.home() / 'so101-vla-env/bin/python'
    if VLA.exists() and Path(sys.prefix).resolve() != VLA.parent.parent.resolve():
        os.execv(str(VLA), [str(VLA), *sys.argv])
    sys.exit('This needs mujoco (and on the robot pyserial, pyrealsense2): run it with ~/so101-vla-env/bin/python')

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ik_teacher_lib as L  # noqa: E402

REST = np.array([-4.3, -97.1, 99.3, 70.0, -2.1, 1.8])   # m100: frame 0 of the recordings (station_shots.py); tips 18 cm out, 3 cm up
LOAD = np.array([-7.8, -26.5, 14.2, 98.8, -3.7])        # m100: 13 cm above the table in front (station_shots.py); the way in
#                                                         and out: rest -> load rises almost straight up at 18 cm (outside
#                                                         the grasp area, which starts at 21 cm), load -> any transfer
#                                                         pose stays 5 cm or more over the grasp area
GRIP_OPEN = 26.5        # the operators' open command at the grasp starts (median of the leader)
GRIP_CLOSE = 1.0        # the leader's command when closed on a brick
CORRECT_MIN_Z = 0.040   # jaw tips while correcting sideways: 21 mm over a brick's top (24 mm with studs). On the arm the
#                         elbow trails its command by ~30 ticks (2.7 deg) while moving (60 % torque, load and friction; it
#                         catches up when still): the tips sagged up to 11 mm below the plan in the first grasp's sideways move
START_MAX_Z = 0.058     # highest start (the operators: 3.0-5.3 cm middle half, 6.5 cm p90)
LOW_MIN_Z, LOW_MAX_OFFSET = 0.032, 0.005   # low starts: 3.2-4.0 cm, at most 5 mm off (the operators' lower quarter)
CORRECT_ABORT_Z = 0.029  # measured jaw tips lower than this while still correcting sideways: the piece is stopped
CORRECT_SPEED = 0.035   # m/s, peak, sideways (descent 0.06, lift 0.10)
HIGH_Z = 0.10           # transfer height of the jaw tips, where reachable (far out the arm is stretched: lower)
MIN_HIGH_Z = 0.06       # the lowest transfer height (bricks are 2.4 cm tall, plate rims ~2 cm)
AXIS_W = 0.03           # IK weight of the tool axis (down) against position: far out the operators tilted 10-18 deg
TRANSFER_W = 0.015      # the same for the transfer moves (high up far out the tool must tilt more)
LIFT = 0.055            # lift at the end of the piece
FPS = 30.0


# ---------------------------------------------------------------------------------------------------------------
# Hardware and its stand-ins
# ---------------------------------------------------------------------------------------------------------------
class Cameras:
    """Top RealSense colour 1280x720 and the hand camera 640x480, RGB, both read all the time in threads (the latest
    frame is used: as Studio records them)."""

    def __init__(self):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(L.TOP_SERIAL)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
        self.pipe.start(cfg)
        self.hand = cv2.VideoCapture(L.find_hand_video(), cv2.CAP_V4L2)
        self.hand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.hand.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.hand.set(cv2.CAP_PROP_FPS, 30)
        self.hand.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.hand.isOpened():
            raise RuntimeError('hand camera does not open')
        self.lock, self.running = threading.Lock(), True
        self.top_img = self.hand_img = None
        self.top_t = self.hand_t = 0.0
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._read_top, self._read_hand)]
        for t in self.threads:
            t.start()
        t0 = time.monotonic()
        while (self.top_img is None or self.hand_img is None) and time.monotonic() - t0 < 5:
            time.sleep(0.05)
        if self.top_img is None or self.hand_img is None:
            raise RuntimeError('no pictures from the cameras')
        time.sleep(1.0)  # auto exposure settles

    def _read_top(self):
        while self.running:
            try:
                f = self.pipe.wait_for_frames(2000).get_color_frame()
                if f:
                    img = np.asanyarray(f.get_data()).copy()
                    with self.lock:
                        self.top_img, self.top_t = img, time.monotonic()
            except Exception:
                time.sleep(0.02)

    def _read_hand(self):
        while self.running:
            ok, frame = self.hand.read()
            if not ok:
                time.sleep(0.01)
                continue
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with self.lock:
                self.hand_img, self.hand_t = img, time.monotonic()

    def latest(self):
        """(top RGB, hand RGB, age top s, age hand s): the newest frames."""
        with self.lock:
            now = time.monotonic()
            return self.top_img, self.hand_img, now - self.top_t, now - self.hand_t

    def fresh(self, wait=0.15):
        """Frames taken after this call (for still pictures)."""
        t0 = time.monotonic()
        time.sleep(wait)
        while True:
            with self.lock:
                if self.top_t > t0 and self.hand_t > t0:
                    return self.top_img.copy(), self.hand_img.copy()
            if time.monotonic() - t0 > 2:
                raise RuntimeError('cameras stopped')
            time.sleep(0.01)

    def close(self):
        self.running = False
        for t in self.threads:
            t.join(timeout=1.0)
        self.pipe.stop()
        self.hand.release()


class StillCameras:
    """--offline: a top still (and a hand picture) instead of the cameras."""

    def __init__(self, top_bgr, hand_bgr=None):
        self.top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2RGB)
        self.hand = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2RGB) if hand_bgr is not None else np.full((480, 640, 3), 128, np.uint8)

    def latest(self):
        return self.top, self.hand, 0.0, 0.0

    def fresh(self, wait=0.0):
        return self.top.copy(), self.hand.copy()

    def close(self):
        pass


class FakeBus:
    """--offline: servos that move half way to their goal per read and sag a little; the gripper stops on a brick."""

    def __init__(self, kin, start_ticks, brick_m100=17.5):
        self.kin, self.pos, self.goal = kin, np.array(start_ticks, float), np.array(start_ticks, float)
        self.torque, self.brick = False, float(kin.m100_to_ticks(np.r_[np.zeros(5), brick_m100])[5])
        self.ser, self.holding = self, False

    def read_positions_ticks(self):
        if self.torque:
            self.pos += 0.8 * (self.goal - self.pos)
            sag = np.array([0, 6.0, 5.0, 2.0, 0, 0])  # gravity: lift, elbow and wrist read a little lower (+ticks = down here)
            out = self.pos + sag
            if self.goal[5] < self.brick and not self.holding and self.kin.fk_xyz(self.pos)[2] < 0.02:
                self.holding = True  # closing low over a brick: it is between the jaws
            if self.goal[5] > self.brick + 50:
                self.holding = False
            if self.holding:
                out[5] = max(out[5], self.brick)
            return out.copy()
        return self.pos.copy()

    def write_goal_positions_ticks(self, t):
        self.goal = np.array(t, float)

    def set_torque_limit_pct(self, pct):
        pass

    def enable_torque_all(self):
        self.torque = True

    def disable_torque_all(self):
        self.torque = False

    def _txrx(self, *a):
        return None

    def close(self):
        pass


class Console:
    """The only reader of the terminal: q + Enter asks to stop after the cycle; ask() waits for the next line."""

    def __init__(self):
        self.lines, self.stop = queue.Queue(), threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            line = line.strip()
            if line.lower() == 'q':
                self.stop.set()
                print('  q: stopping after this cycle', flush=True)
            self.lines.put(line)
        self.stop.set()

    def ask(self, prompt):
        print(prompt, end='', flush=True)
        while True:
            try:
                return self.lines.get(timeout=0.2)
            except queue.Empty:
                pass


class AutoStop(Exception):
    """--auto: a situation that needs a person; the run ends (and the arm parks)."""


class AutoConsole:
    """--auto (no person at the keyboard): never reads the terminal. ask() ends the run with the reason; the file
    STOP next to this script (touch ~/ik_teacher/STOP) ends it after the running cycle."""

    def __init__(self, stop_file):
        self.stop_file, self.stop = Path(stop_file), threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while not self.stop.is_set():
            if self.stop_file.exists():
                print(f'  {self.stop_file} found: stopping after this cycle', flush=True)
                self.stop.set()
            time.sleep(1.0)

    def ask(self, prompt):
        raise AutoStop(prompt.strip().rstrip(':'))


class Arm:
    """Moves through the runner's safety filter; the last command is the base for the next step."""

    def __init__(self, kin, bus, a):
        self.kin, self.bus, self.a = kin, bus, a
        self.torque, self.cmd = False, None
        self.sleep = (lambda s: None) if a.offline else time.sleep

    def present(self):
        return self.bus.read_positions_ticks()

    def torque_on(self):
        cur = self.present()
        self.bus.set_torque_limit_pct(self.a.torque_pct)
        if self.a.body_torque_pct and self.a.body_torque_pct != self.a.torque_pct:  # the five arm joints only
            val = int(np.clip(round(self.a.body_torque_pct * 10), 100, 1000))
            for sid in range(1, 6):
                self.bus._txrx(sid, 0x03, [48, val & 0xFF, (val >> 8) & 0xFF], 0)
        self.bus.write_goal_positions_ticks(cur)  # goal = present position first: nothing jumps
        self.bus.enable_torque_all()
        self.torque, self.cmd = True, cur

    def send(self, target, max_step_deg=None):
        """One control step; returns (sent ticks, clamped by the step limit, held by the floor guard)."""
        step = max_step_deg or self.a.max_step_deg
        lo, hi = np.append(self.kin.cmin, self.kin.gmin), np.append(self.kin.cmax, self.kin.gmax)
        want = np.clip(target, lo, hi)
        safe, floor = self.kin.filter_safe_ticks(self.cmd, want, step)
        if floor:
            raise RuntimeError('floor guard: the next step would take the jaw tips below the floor limit')
        clamped = bool(np.abs(safe[:5] - want[:5]).max() > 0.5)  # body joints (the gripper's close is slowed on purpose)
        self.bus.write_goal_positions_ticks(safe)
        self.cmd = safe
        return safe, clamped, floor

    def move(self, target_ticks, seconds, max_step_deg=None):
        """Min-jerk in joint space from the last command (station_shots.py), then let clamped steps catch up."""
        start, n = self.cmd.copy(), max(2, int(seconds * FPS))
        for s in L.min_jerk(n):
            t0 = time.monotonic()
            self.send(start + (target_ticks - start) * s, max_step_deg)
            self.sleep(max(0.0, 1 / FPS - (time.monotonic() - t0)))
        for _ in range(int(0.8 * FPS)):
            if np.abs(self.cmd - target_ticks).max() < 1:
                break
            self.send(target_ticks, max_step_deg)
            self.sleep(1 / FPS)

    def follow(self, ticks_list):
        """Joint targets at 30 Hz (a planned Cartesian line)."""
        for t in ticks_list:
            t0 = time.monotonic()
            self.send(t)
            self.sleep(max(0.0, 1 / FPS - (time.monotonic() - t0)))

    def hold_at(self, target_ticks, tries=4, tol=6.0, max_fix=60.0):
        """Sag: command target + (target - measured) on the four arm joints until the measured pose is within tol
        ticks (station_shots.py). Returns the corrected command."""
        cmd = target_ticks.copy()
        for _ in range(tries):
            self.sleep(0.3)
            err = target_ticks[:4] - self.present()[:4]
            if np.abs(err).max() <= tol:
                break
            cmd[:4] = cmd[:4] + np.clip(err, -max_fix, max_fix)
            self.move(cmd, 0.4)
        return cmd

    def park(self, kin):
        """Up (straight, if low), then back to the rest pose slowly; torque off only there."""
        if not self.torque:
            return
        try:
            if np.abs(kin.ticks_to_m100(self.cmd)[:5] - REST[:5]).max() > 15:
                p, R = kin.fk(self.cmd)
                if p[2] < 0.06:
                    q, _, err = kin.ik(np.r_[p[:2], p[2] + 0.04], kin.jaw_yaw(R), seed=kin.ticks_to_rad(self.cmd)[:5], vertical_weight=0.015)
                    if err < 0.01:
                        self.move(kin.rad5_to_ticks(q, self.cmd[5]), 2.0)
                self.move(np.append(kin.m100_to_ticks(np.r_[LOAD, 0])[:5], self.cmd[5]), 3.0)
            self.move(np.append(kin.m100_to_ticks(REST)[:5], self.cmd[5]), 3.0)
        finally:
            self.bus.disable_torque_all()
            self.torque = False


# ---------------------------------------------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------------------------------------------
class Recorder:
    """JPEG frames written by a thread; joints and actions kept in memory, saved with the episode's meta."""

    def __init__(self, quality=95):
        self.q, self.quality = queue.Queue(maxsize=600), quality
        threading.Thread(target=self._write, daemon=True).start()

    def _write(self):
        while True:
            path, rgb = self.q.get()
            cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            self.q.task_done()

    def start(self, folder):
        self.dir = Path(folder)
        (self.dir / 'top').mkdir(parents=True, exist_ok=True)
        (self.dir / 'hand').mkdir(parents=True, exist_ok=True)
        self.rows = []

    def add(self, top, hand, **row):
        k = len(self.rows)
        self.q.put((self.dir / 'top' / f'{k:06d}.jpg', top))
        self.q.put((self.dir / 'hand' / f'{k:06d}.jpg', hand))
        self.rows.append(row)

    def finish(self, meta):
        self.q.join()
        cols = {k: np.array([r[k] for r in self.rows]) for k in self.rows[0]} if self.rows else {}
        np.savez(self.dir / 'steps.npz', **cols)
        meta['frames'] = len(self.rows)
        (self.dir / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------------
# The teacher
# ---------------------------------------------------------------------------------------------------------------
class Teacher:
    def __init__(self, kin, calib, a):
        self.kin, self.c, self.a = kin, calib, a
        self.map = L.TopMap(calib)
        self.off = np.array(calib['jaw_offset_m'], float)
        self.plane = np.array(calib['low_plane']['coef'], float)
        self.hull = np.array(calib['hull_xy'], float)
        self.seeds = calib['seeds']
        self.seed_xy = np.array([s['xy'] for s in self.seeds])
        self.xy_fix = np.array(a.xy_offset, float)
        self.ref = cv2.imread(str(a.ref_top)) if Path(a.ref_top).exists() else None
        self.moved = None

    def low_z(self, xy):
        return float(self.plane[0] + self.plane[1] * xy[0] + self.plane[2] * xy[1])

    def tool_axis(self, xy):
        """The tool axis the nearest operator grasp had, as its tilt in the vertical plane through the base and xy (a
        5-joint arm can only tilt the tool in that plane; the raw axis of a grasp elsewhere points partly sideways and
        the IK then trades position for it). The operators tilted 6 deg median, up to ~18 deg far out, which is also
        what lets the stretched arm reach higher there."""
        q, s_ = self.seed(xy)
        f = self.kin.fk(self.kin.rad_to_ticks(np.r_[q, 0]))[1][:, 0]
        r_s = np.asarray(s_['xy'], float) / max(np.linalg.norm(s_['xy']), 1e-6)
        tilt = np.arctan2(float(f[:2] @ r_s), float(-f[2]))  # + : the tool points outwards
        r_t = np.asarray(xy, float) / max(np.linalg.norm(xy), 1e-6)
        return np.r_[r_t * np.sin(tilt), -np.cos(tilt)]

    def nearest_start_deg(self, q):
        """How far (deg, the largest of pan, lift, elbow, wrist flex) a start pose is from the closest of the
        operators' grasp starts: over ~12 deg the hand view and the state are unlike the recordings."""
        starts = np.array([s_['q_start'][:4] for s_ in self.seeds])
        return float(np.degrees(np.abs(starts - np.asarray(q)[:4]).max(1).min()))

    def seed(self, xy, key='q_close'):
        i = int(np.argmin(np.linalg.norm(self.seed_xy - np.asarray(xy)[:2], axis=1)))
        return np.array(self.seeds[i][key]), self.seeds[i]

    # --- seeing -------------------------------------------------------------------------------------------------
    def detect(self, top_rgb, arm_mask=None):
        """Bricks on the table: name, pixel, FK xy of the grasp (brick centre), footprint yaw, usable or why not."""
        bgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)
        if self.ref is not None:  # the camera moves a few px over time: map through the reference view
            H, self.moved, self.inliers = L.view_shift(self.ref, bgr)
            if H is None or self.moved > self.a.max_view_shift:
                raise RuntimeError(f'the top view does not match the reference (shift {self.moved} px, {self.inliers} '
                                   f'features): camera moved or blocked?')
            self.map.set_shift(H)
        plates, _ = L.find_plates(bgr)
        if arm_mask is None:  # the parked arm and its cables (right edge, upper half), as in ik_teacher_calib.py
            arm_mask = np.zeros(bgr.shape[:2], bool)
            arm_mask[:350, 860:] = True
        blobs = L.find_blobs(bgr, exclude=arm_mask)
        out = []
        for b in blobs:
            name = L.name_brick(b, self.map)
            xy = self.map.grasp_xy(b) + self.xy_fix
            centre, size, fyaw, area = self.map.footprint(b)
            out.append({'name': name, 'colour': b['colour'], 'px': b['centre'], 'xy': xy, 'yaw_long': fyaw,
                        'size_mm': (np.array(size) * 1000).round(1).tolist(), 'blob': b})
        plate_xy = [self.map.xy(p['hull'].reshape(-1, 2).astype(np.float64)) for p in plates]
        for b in out:
            why = None
            if b['name'] is None:
                why = 'size fits no upright brick'
            elif not L.table_hull_contains(self.hull, b['xy'], 0.005):
                why = 'outside the operators\' grasp area'
            else:
                near = [np.linalg.norm(o['xy'] - b['xy']) for o in out if o is not b]
                if near and min(near) < self.a.min_gap:
                    why = f'neighbour {min(near) * 100:.1f} cm away'
            b['why'] = why
        return out, plates, plate_xy

    # --- planning -----------------------------------------------------------------------------------------------
    def reach_z(self, xy, yaw, seed, heights, tol=0.0015, weight=AXIS_W, forward=(0.0, 0.0, -1.0)):
        """The first height in `heights` the gripper reaches above xy (None if none)."""
        for z in heights:
            q, _, err = self.kin.ik(np.r_[xy, z], yaw, seed=seed, iterations=200, vertical_weight=weight, forward=forward)
            if err < tol:
                return z, q
        return None, None

    def jaw_yaw_for(self, brick, ref_yaw):
        """Jaw axis across the narrow side; of the symmetric choices the one nearest ref_yaw (an operator's)."""
        period = np.pi / 2 if brick['name'].endswith('2x2') else np.pi
        base = brick['yaw_long'] + np.pi / 2
        return ref_yaw + L.wrap(base - ref_yaw, period)

    def site_for(self, centre_xy, yaw):
        """Gripper-frame xy that puts the brick centre where the fit says the operators' bricks sat."""
        j = np.array([np.cos(yaw), np.sin(yaw)])
        return np.asarray(centre_xy) - self.off[0] * j - self.off[1] * np.array([-j[1], j[0]])

    def line(self, p0, y0, p1, y1, seconds, seed, max_err=0.003, weight=AXIS_W, iterations=40, forward=(0.0, 0.0, -1.0)):
        """Joint poses (rad, 5) along a straight Cartesian line with a min-jerk time law, IK warm-started tick to
        tick (the lab teacher's follow_line); raises if a pose misses by more than max_err."""
        n = max(2, int(np.ceil(seconds * FPS)))
        q, out = np.array(seed, float), []
        for s in L.min_jerk(n):
            q, cost, err = self.kin.ik(p0 + s * (p1 - p0), y0 + s * (y1 - y0), seed=q, iterations=iterations, vertical_weight=weight,
                                       forward=forward)
            if err > max_err:
                raise ValueError(f'IK misses the line by {err * 1000:.1f} mm')
            out.append(q.copy())
        return out

    def plan(self, brick, rng, centred=False):
        """The recorded piece for this brick: start pose and joint targets per tick (no sag compensation yet)."""
        a, kin = self.a, self.kin
        q_ref, ref = self.seed(brick['xy'])
        yaw = self.jaw_yaw_for(brick, ref['jaw_yaw'])
        g_xy = self.site_for(brick['xy'], yaw)
        z_g = self.low_z(g_xy) + a.grasp_above_mm / 1000
        fwd = self.tool_axis(g_xy)
        # a low start (3.2-4.0 cm, as the operators' lower quarter) only with a small offset: hardly any sideways move,
        # so the sag in it cannot bring the jaws down onto the brick. 20 % of the pieces, and wherever the stretched arm
        # cannot reach 4 cm (far out).
        low = (not centred) and rng.random() < a.low_share
        if not low:
            if centred:
                r, dyaw = 0.0, 0.0
            else:
                u = rng.random()
                r = rng.uniform(0, 0.005) if u < 0.25 else (rng.uniform(0.005, 0.02) if u < 0.75 else rng.uniform(0.02, a.max_offset))
                dyaw = np.radians(rng.uniform(-a.max_yaw_deg, a.max_yaw_deg))
            ang = rng.uniform(-np.pi, np.pi)
            o = r * np.array([np.cos(ang), np.sin(ang)])
            z_top, _ = self.reach_z(g_xy + o, yaw + dyaw, q_ref, np.arange(START_MAX_Z, CORRECT_MIN_Z - 1e-4, -0.0025), forward=fwd)
            low = z_top is None and not centred  # too far out for a high start: a low one
            if z_top is None and centred:
                raise ValueError(f'no centred start reachable at {CORRECT_MIN_Z * 100:.1f} cm or higher (too far out)')
        if low:
            r, dyaw = rng.uniform(0, LOW_MAX_OFFSET), np.radians(rng.uniform(-a.max_yaw_deg / 2, a.max_yaw_deg / 2))
            ang = rng.uniform(-np.pi, np.pi)
            o = r * np.array([np.cos(ang), np.sin(ang)])
            z_top, _ = self.reach_z(g_xy + o, yaw + dyaw, q_ref, np.arange(CORRECT_MIN_Z, LOW_MIN_Z - 1e-4, -0.002), forward=fwd)
            if z_top is None:
                raise ValueError(f'no start pose reachable at {LOW_MIN_Z * 100:.1f} cm or higher (too far out)')
        if low:
            z0 = rng.uniform(LOW_MIN_Z, z_top)
            zc = z0  # the small sideways correction at the start height
        else:
            z0 = min(a.start_z, z_top) if a.start_z else rng.uniform(CORRECT_MIN_Z, z_top)
            zc = max(CORRECT_MIN_Z, z0 - 0.005)  # sideways almost at the start height (the sag is largest while moving)
        p0, p1 = np.r_[g_xy + o, z0], np.r_[g_xy, zc]
        p2 = np.r_[g_xy, z_g]
        z_lift, _ = self.reach_z(g_xy, yaw, q_ref, np.arange(z_g + LIFT, z_g + 0.03 - 1e-4, -0.005), forward=fwd)
        if z_lift is None:
            raise ValueError('no lift of 3 cm or more reachable')
        p3 = np.r_[g_xy, z_lift]
        sp = self.speed
        q0, c0, e0 = kin.ik(p0, yaw + dyaw, seed=q_ref, iterations=200, vertical_weight=AXIS_W, forward=fwd)
        if e0 > 0.002:
            raise ValueError(f'start pose not reachable ({e0 * 1000:.1f} mm)')
        approach = self.approach_path(p0, yaw + dyaw, q_ref, q_end=q0)  # the way in (raises if there is none)
        grip_open = rng.uniform(a.grip_open, a.grip_open_max)  # ~50-56 mm between the jaws: 9-12 mm per side
        gt = lambda g: float(kin.m100_to_ticks(np.r_[np.zeros(5), g])[5])
        slow = 1.0  # a segment too fast for the joints (the wrist turning) is stretched, not dropped
        for _ in range(3):
            t01 = max(0.5, 1.875 * np.linalg.norm(p1 - p0) / CORRECT_SPEED, abs(dyaw) * 1.875 / np.radians(60)) / sp * slow
            t12 = max(0.5, 1.875 * (zc - z_g) / 0.06) / sp * slow
            t23 = max(0.5, 1.875 * (z_lift - z_g) / 0.10) / sp * slow
            seg1 = self.line(p0, yaw + dyaw, p1, yaw, t01, q0, forward=fwd, max_err=0.0045)  # sideways and lift: free space
            seg2 = self.line(p1, yaw, p2, yaw, t12, seg1[-1], forward=fwd)                   # the descent: 3 mm
            seg3 = self.line(p2, yaw, p3, yaw, t23, seg2[-1], forward=fwd, max_err=0.0045)
            n_close, n_hold = int(round(0.33 * FPS / sp)), int(round(0.30 * FPS / sp))
            poses = [q0] * 3 + seg1 + seg2 + [seg2[-1]] * (n_close + n_hold) + seg3
            grips = [grip_open] * (3 + len(seg1) + len(seg2))
            grips += [grip_open + (GRIP_CLOSE - grip_open) * s_ for s_ in L.min_jerk(n_close)] + [GRIP_CLOSE] * (n_hold + len(seg3))
            ticks = [kin.rad5_to_ticks(q, gt(g)) for q, g in zip(poses, grips)]
            step = np.abs(np.diff(np.array(ticks)[:, :5], axis=0)).max() / L.TICKS_PER_DEG
            if step <= 0.75 * a.max_step_deg:
                break
            slow *= step / (0.6 * a.max_step_deg)
        phase = ['still'] * 3 + ['correct'] * len(seg1) + ['descend'] * len(seg2) + ['close'] * (n_close + n_hold) + ['lift'] * len(seg3)
        # checks: heights, joint speed (the step clamp must never bind), sideways moves only high up
        z = np.array([kin.fk(t)[0][2] for t in ticks])
        if z.min() < self.low_z(g_xy) - 0.002:
            raise ValueError(f'the piece goes down to {z.min() * 100:.2f} cm, below the operators\' plane')
        if step > 0.75 * a.max_step_deg:
            raise ValueError(f'joint step {step:.2f} deg per tick, over 0.75 of the limit')
        if len(ticks) > 6 * FPS / sp:
            raise ValueError(f'the piece would take {len(ticks) / FPS:.1f} s (the operators: 1.5-4.7 s)')
        xy_err = max(np.linalg.norm(kin.fk(t)[0][:2] - g_xy) for t, ph in zip(ticks, phase) if ph in ('descend', 'close'))
        return {'brick': brick['name'], 'prompt': L.prompt_for(brick['name']), 'px': brick['px'], 'centre_xy': brick['xy'],
                'grasp_xyz': p2, 'yaw': yaw, 'offset': o, 'offset_cm': r * 100, 'dyaw_deg': np.degrees(dyaw), 'z0': z0,
                'zc': zc, 'ticks': ticks, 'phase': phase, 'q0': q0, 'start_xyz': p0, 'start_yaw': yaw + dyaw,
                'z_min_cm': z.min() * 100, 'z_cm': z * 100, 'max_step_deg': step, 'xy_err_descent_mm': xy_err * 1000,
                'grip_open': grip_open, 'seed_ep': ref['ep'], 'ik_cost_start': c0, 'approach': approach, 'low_start': bool(low),
                'start_dq_deg': self.nearest_start_deg(q0)}

    speed = 1.0

    # --- moving ---------------------------------------------------------------------------------------------------
    def route_high(self, xy, yaw, seed):
        """A transfer pose (xy', z, q) above xy, or above a point up to 9 cm further in where the stretched arm does
        not reach high enough far out."""
        xy = np.asarray(xy, float)
        r = float(np.linalg.norm(xy))
        for inward in (0.0, 0.03, 0.06, 0.09):
            pt = xy * max(r - inward, 0.12) / r
            z, q = self.reach_z(pt, yaw, seed, np.arange(HIGH_Z, MIN_HIGH_Z - 1e-4, -0.005), tol=0.002, weight=TRANSFER_W)
            if z is not None:
                return pt, z, q
        raise ValueError(f'no transfer pose {MIN_HIGH_Z * 100:.0f} cm up near {np.round(xy * 100, 1)} cm')

    def rise(self, arm):
        """Up to the transfer height (and in, where far out the arm cannot reach high) before any sideways joint move.
        Where the straight line has no IK solution all the way, a joint move, checked to stay within 2 cm of it."""
        kin = self.kin
        if self.parked(arm):
            return
        p, R = kin.fk(arm.cmd)
        q_now = kin.ticks_to_rad(arm.cmd)[:5]
        ph, zh, qh = self.route_high(p[:2], kin.jaw_yaw(R), q_now)
        if p[2] >= zh - 0.01 and np.linalg.norm(ph - p[:2]) < 0.005:
            return
        goal = np.r_[ph, zh]
        seconds = max(0.6, 1.875 * np.linalg.norm(goal - p) / 0.08) / self.speed
        try:
            up = self.line(p, kin.jaw_yaw(R), goal, kin.jaw_yaw(R), seconds, q_now, max_err=0.008, weight=TRANSFER_W, iterations=120)
            arm.follow([kin.rad5_to_ticks(q, arm.cmd[5]) for q in up])
        except ValueError:
            high = kin.rad5_to_ticks(qh, arm.cmd[5])
            seg = goal - p
            drift = max(np.linalg.norm(np.cross(kin.fk(arm.cmd + (high - arm.cmd) * f)[0] - p, seg)) / np.linalg.norm(seg)
                        for f in np.linspace(0, 1, 21))
            if drift > 0.02:
                raise RuntimeError(f'no safe way up from {np.round(p * 100, 1)} cm (the joint move strays {drift * 100:.1f} cm)')
            arm.move(high, seconds)

    def approach_path(self, xyz, yaw, seed, q_end=None):
        """Joint poses (rad) from the transfer pose above xyz (or further in) down to xyz: the straight line, or where
        that has no IK solution all the way, a joint move to q_end (or the IK pose at xyz) that never dips more than 5
        mm under xyz and strays at most 2 cm from the line. Raises ValueError if neither."""
        kin = self.kin
        xyz = np.asarray(xyz, float)
        ph, zh, qh = self.route_high(xyz[:2], yaw, seed)
        top = np.r_[ph, zh]
        seconds = max(0.6, 1.875 * np.linalg.norm(top - xyz) / 0.08) / self.speed
        try:
            return qh, self.line(top, yaw, xyz, yaw, seconds, qh, max_err=0.008, weight=TRANSFER_W, iterations=120)
        except ValueError:
            pass
        if q_end is None:
            q_end, _, err = kin.ik(xyz, yaw, seed=seed, iterations=200, vertical_weight=AXIS_W)
            if err > 0.002:
                raise ValueError(f'{np.round(xyz * 100, 1)} cm not reachable')
        n = max(2, int(np.ceil(seconds * FPS)))
        qs = [qh + s_ * (np.asarray(q_end) - qh) for s_ in L.min_jerk(n)]
        seg = xyz - top
        for q in qs:
            pt = kin.fk(kin.rad_to_ticks(np.r_[q, 0]))[0]
            if pt[2] < xyz[2] - 0.005 or np.linalg.norm(np.cross(pt - top, seg)) / np.linalg.norm(seg) > 0.02:
                raise ValueError(f'no clean way down to {np.round(xyz * 100, 1)} cm')
        return qh, qs

    def go_above(self, arm, xyz, yaw, grip_m100, seed, final=None, path=None):
        """From wherever to the pose xyz: up first if low, out of the rest pose through the loading pose, to the
        transfer pose above xyz (or further in) in joint space, then down (approach_path; `path` if planned already);
        final: the exact joint targets to end on (the planned start)."""
        kin = self.kin
        self.rise(arm)
        gt = float(kin.m100_to_ticks(np.r_[np.zeros(5), grip_m100])[5])
        if self.parked(arm):  # out of the rest pose straight up first
            arm.move(np.append(kin.m100_to_ticks(np.r_[LOAD, 0])[:5], gt), 3.0 / self.speed)
        qh, down = path if path is not None else self.approach_path(xyz, yaw, seed)
        high = kin.rad5_to_ticks(qh, gt)
        dist = np.abs(high[:5] - arm.cmd[:5]).max() / L.TICKS_PER_DEG
        arm.move(high, max(1.5, 1.875 * dist / 60.0) / self.speed)
        arm.follow([kin.rad5_to_ticks(q, gt) for q in down])
        if final is not None:
            arm.move(np.asarray(final, float), 0.3 / self.speed)
        return down[-1]

    def parked(self, arm):
        return np.abs(self.kin.ticks_to_m100(arm.cmd)[:5] - REST[:5]).max() < 15

    def up_and_rest(self, arm, grip_m100=None):
        """Up, to the loading pose, down into the rest pose (the reverse of the way in)."""
        kin = self.kin
        if self.parked(arm):
            return
        self.rise(arm)
        g = arm.cmd[5] if grip_m100 is None else kin.m100_to_ticks(np.r_[np.zeros(5), grip_m100])[5]
        load = np.append(kin.m100_to_ticks(np.r_[LOAD, 0])[:5], g)
        dist = np.abs(load[:5] - arm.cmd[:5]).max() / L.TICKS_PER_DEG
        arm.move(load, max(1.5, 1.875 * dist / 60.0) / self.speed)
        arm.move(np.append(kin.m100_to_ticks(REST)[:5], g), 3.0 / self.speed)

    def record_piece(self, arm, cams, rec, plan, pause=None):
        """The piece at 30 Hz from the (sag-corrected) start: observation, then the goal sent; returns stats.
        Contact stop: if in the descent the measured jaw tips stay more than 3 mm above where the plan was 4 ticks
        earlier (2 ticks in a row), the arm stops going down, closes there and lifts from there. A camera frame older
        than 0.3 s stops the piece. pause(text): --single asks before going on (the jaws straddling the brick)."""
        kin = self.kin
        sag = np.zeros(6)
        start = plan['ticks'][0]
        corrected = arm.hold_at(start)
        sag[:4] = corrected[:4] - start[:4]
        z_plan = [kin.fk(t)[0][2] for t in plan['ticks']]
        z_straddle = plan['grasp_xyz'][2] - self.a.grasp_above_mm / 1000 + 0.029  # ~5 mm over a brick's top
        dts, clamps, t_prev, late, stuck, above, paused, dip = [], 0, None, 0, None, 0, pause is None, 0.0
        z_check = {}
        t_start = time.monotonic()
        for k, (tgt, ph) in enumerate(zip(plan['ticks'], plan['phase'])):
            t0 = time.monotonic()
            if t_prev is not None:
                dts.append(t0 - t_prev)
            t_prev = t0
            meas = arm.present()
            z_meas = kin.fk(meas)[0][2]
            top, hand, age_top, age_hand = cams.latest()
            if max(age_top, age_hand) > 0.3:
                raise RuntimeError(f'camera stalled (top {age_top:.2f} s, hand {age_hand:.2f} s old)')
            if ph == 'correct':
                dip = min(dip, z_meas - z_plan[k])
                if z_meas < CORRECT_ABORT_Z:
                    raise RuntimeError(f'jaw tips at {z_meas * 100:.1f} cm while still moving sideways (plan {z_plan[k] * 100:.1f}): '
                                       'stopped before they reach the brick')
            late += int(max(age_top, age_hand) > 0.05)
            goal = tgt + sag
            if ph == 'descend' and stuck is None and k >= 4:
                above = above + 1 if z_meas - z_plan[k - 4] > 0.003 else 0
                if above >= 2:
                    stuck = arm.cmd.copy()  # touching something: stay at this height
                    z_check['contact_cm'] = round(float(z_meas) * 100, 2)
                    print(f'  contact stop at {z_meas * 100:.2f} cm (plan {z_plan[k] * 100:.2f})', flush=True)
            if stuck is not None:
                if ph in ('descend', 'close'):
                    goal = np.append(stuck[:5], goal[5])
                elif ph == 'lift' and z_plan[k] < kin.fk(stuck)[0][2] - 0.001:
                    goal = np.append(stuck[:5], goal[5])
            safe, clamped, _ = arm.send(goal)
            clamps += int(clamped)
            rec.add(top, hand, t=t0 - t_start, state=kin.ticks_to_m100(meas), action=kin.ticks_to_m100(safe),
                    plan=kin.ticks_to_m100(tgt), z_meas=z_meas, z_plan=z_plan[k], phase=ph, age_top=age_top, age_hand=age_hand)
            nxt = plan['phase'][k + 1] if k + 1 < len(plan['phase']) else None
            if ph == 'correct' and nxt != 'correct':
                z_check['after_correct'] = (round(float(z_meas) * 100, 2), round(float(z_plan[k]) * 100, 2))
            if ph == 'descend' and nxt != 'descend':
                z_check['bottom'] = (round(float(z_meas) * 100, 2), round(float(z_plan[k]) * 100, 2))
            if not paused and ph == 'descend' and z_plan[k] < z_straddle:
                paused = True
                pause(f'  {z_meas * 100:.1f} cm: do the open jaws straddle the brick (look from the side)? Enter = on, a = abort: ')
            arm.sleep(max(0.0, 1 / FPS - (time.monotonic() - t0)))
        return {'sag_ticks': sag[:4].round(1).tolist(), 'clamped_steps': clamps, 'stale_frames': late,
                'dip_correct_cm': round(float(dip) * 100, 2),
                'contact_stop': stuck is not None, 'z_measured_vs_plan_cm': z_check,
                'tick_dt_ms': {'mean': float(np.mean(dts) * 1000) if dts else 0, 'max': float(np.max(dts) * 1000) if dts else 0}}

    def relax_grip(self, arm, below=3.0):
        """After the piece: the gripper's goal just under where it stands on the brick, so it does not push at full
        force through the carry (it stalls against the brick otherwise)."""
        g = float(self.kin.ticks_to_m100(arm.present())[5])
        tgt = arm.cmd.copy()
        tgt[5] = self.kin.m100_to_ticks(np.r_[np.zeros(5), max(0.0, g - below)])[5]
        arm.move(tgt, 0.2)

    def holding(self, arm, empty_m100, n=9):
        """The jaws stand on something: the measured gripper over a third of a second, above the empty-closed value."""
        vals = []
        for _ in range(n):
            vals.append(float(self.kin.ticks_to_m100(arm.present())[5]))
            arm.sleep(1 / FPS)
        g = float(np.median(vals))
        return g > empty_m100 + self.a.hold_margin, g

    def set_down(self, arm, bricks, plate_xy, rng, held_yaw):
        """The held brick to a random free spot: inside the operators' grasp area (2.5 cm in), 7 cm from the other
        bricks, 4 cm from the plates; turned by up to 60 deg; let go 4 mm above the operators' grasp height."""
        kin = self.kin
        others = [b['xy'] for b in bricks if b.get('target') is not True]
        for _ in range(200):
            lo, hi = self.hull.min(0), self.hull.max(0)
            xy = rng.uniform(lo, hi)
            if not L.table_hull_contains(self.hull, xy, 0.025):
                continue
            if any(np.linalg.norm(xy - o) < self.a.min_gap + 0.01 for o in others):
                continue
            if any(cv2.pointPolygonTest(p.astype(np.float32).reshape(-1, 1, 2), (float(xy[0]), float(xy[1])), True) > -0.04
                   for p in plate_xy):
                continue
            yaw = held_yaw + np.radians(rng.uniform(-60, 60))
            q_seed, _ = self.seed(xy)
            z = self.low_z(xy) + self.a.grasp_above_mm / 1000 + 0.004
            q, _, err = kin.ik(np.r_[xy, z], yaw, seed=q_seed, iterations=200, vertical_weight=AXIS_W)
            if err > 0.002:
                continue
            try:
                self.route_high(xy, yaw, q_seed)
            except ValueError:
                continue
            # only where the next grasp can start high enough, also 2.5 cm further out (start offsets)
            out = xy * (np.linalg.norm(xy) + 0.025) / np.linalg.norm(xy)
            if any(self.reach_z(pt, yaw, q_seed, [CORRECT_MIN_Z + 0.005], forward=self.tool_axis(pt))[0] is None for pt in (xy, out)):
                continue
            try:
                self.go_above(arm, np.r_[xy, z], yaw, kin.ticks_to_m100(arm.cmd)[5], q_seed)
            except ValueError as ex:
                print(f'  set-down at {np.round(xy * 100, 1)} cm: {ex}; another spot', flush=True)
                continue
            arm.move(np.append(arm.cmd[:5], kin.m100_to_ticks(np.r_[np.zeros(5), self.a.grip_open + 6])[5]), 0.5 / self.speed)
            arm.sleep(0.2)
            return xy, yaw
        raise RuntimeError('no free spot to set the brick down')


# ---------------------------------------------------------------------------------------------------------------
def devices_busy():
    """Other processes holding the arm's serial ports or the cameras (fuser): [(device, pids)], empty if none. Linux lets
    two programs open the same serial port, and two programs on one servo bus is the one thing that must not happen."""
    import glob
    import os
    import subprocess
    busy = []
    for d in sorted(glob.glob('/dev/ttyACM*') + glob.glob('/dev/video*')):
        r = subprocess.run(['fuser', d], capture_output=True, text=True)
        pids = [x for x in r.stdout.split() if x.strip().isdigit() and int(x) != os.getpid()]
        if pids:
            busy.append((d, pids))
    return busy


def read_temp(bus, sid):
    """STS3215 Present_Temperature (address 63), deg C; None if not readable."""
    try:
        raw = bus._txrx(sid, 0x02, [63, 1], 1)
        return None if raw is None else int(raw[0])
    except Exception:
        return None


def annotate(top_rgb, teacher, bricks, plates, plan=None):
    img = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)
    hull_px = teacher.map.px(teacher.hull).astype(np.int32)
    cv2.polylines(img, [hull_px.reshape(-1, 1, 2)], True, (255, 255, 0), 1)
    for p in plates:
        cv2.drawContours(img, [p['hull']], -1, (200, 200, 200), 2)
    for b in bricks:
        col = (0, 200, 0) if b['why'] is None else (0, 0, 255)
        cv2.drawContours(img, [b['blob']['contour']], -1, col, 2)
        u, v = map(int, b['px'])
        cv2.putText(img, f"{b['name'] or b['colour']} {b['xy'][0] * 100:.1f},{b['xy'][1] * 100:.1f}", (u + 12, v - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        if b['why']:
            cv2.putText(img, b['why'], (u + 12, v + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    if plan is not None:
        s = teacher.map.px(plan['start_xyz'][:2]).astype(int)
        g = teacher.map.px(plan['grasp_xyz'][:2]).astype(int)
        cv2.arrowedLine(img, tuple(s), tuple(g), (0, 255, 255), 2, tipLength=0.3)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--go', action='store_true', help='move the arm (default: dry run)')
    p.add_argument('--check', action='store_true', help='hover centred over up to --check-n bricks: hand camera check')
    p.add_argument('--check-n', type=int, default=5)
    p.add_argument('--single', action='store_true', help='one cycle at --single-speed, Enter before every phase')
    p.add_argument('--single-speed', type=float, default=0.5)
    p.add_argument('--loop', type=int, default=0, help='cycles to run')
    p.add_argument('--until', default='', help='stop starting cycles at this time, HH:MM')
    p.add_argument('--offline', default='', help='no hardware: <stem> of a top still (<stem>_color.png), simulated arm')
    p.add_argument('--auto', action='store_true', help='unattended: no prompts; a situation that needs a person ends the '
                   'run (parked); touch ~/ik_teacher/STOP to end it after the cycle. ~/ik_teacher/PAUSE (any session may '
                   'create it while it works at the arm) keeps the teacher from starting and ends a loop after the cycle')
    p.add_argument('--offline-hand', default='', help='--offline: a hand picture')
    p.add_argument('--centred', action='store_true', help='no start offsets (the sorter\'s own hand-over pose)')
    p.add_argument('--max-offset', type=float, default=0.03, help='largest sideways start offset, m')
    p.add_argument('--max-yaw-deg', type=float, default=20.0)
    p.add_argument('--low-share', type=float, default=0.2, help='share of low starts (3.2-4.0 cm, at most 5 mm off)')
    p.add_argument('--start-z', type=float, default=0.0, help='fixed start height of the jaw tips, m (default 3.2-5.5 cm)')
    p.add_argument('--grasp-above-mm', type=float, default=5.0,
                   help='grasp height above the operators\' lowest-point plane (its residuals are -6..+4 mm)')
    p.add_argument('--grip-open', type=float, default=GRIP_OPEN, help='open command, lowest (operators: 26.5)')
    p.add_argument('--grip-open-max', type=float, default=30.0, help='open command, highest')
    p.add_argument('--max-temp', type=float, default=55.0, help='pause above this gripper servo temperature, deg C')
    p.add_argument('--hold-margin', type=float, default=4.0, help='success: measured gripper this far above empty-closed')
    p.add_argument('--min-gap', type=float, default=0.06, help='m between brick centres; closer ones are not taken')
    p.add_argument('--xy-offset', type=lambda s: [float(x) for x in s.split(',')], default=[0.0, 0.0],
                   help='constant correction of all brick positions, m, "dx,dy" (from --check)')
    p.add_argument('--torque-pct', type=int, default=60)
    p.add_argument('--body-torque-pct', type=int, default=0, help='torque limit of the five arm joints if not --torque-pct '
                   '(the gripper keeps --torque-pct: its closed-on-brick reading depends on it)')
    p.add_argument('--max-step-deg', type=float, default=4.0, help='per control step (30 Hz)')
    p.add_argument('--floor-cm', type=float, default=-1.0)
    p.add_argument('--tolerance', type=float, default=12.0, help='start pose vs the rest pose, m100')
    p.add_argument('--max-view-shift', type=float, default=15.0, help='px: a larger shift of the top view is refused (8.5 '
                   'px at 22:30, creeping)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--calib', type=Path, default=Path.home() / 'so101-lab/calibration/latest_follower_arm.json')
    p.add_argument('--xml', type=Path, default=Path.home() / 'so101-lab/assets/so101/menagerie/so101.xml')
    p.add_argument('--teacher-calib', type=Path, default=HERE / 'ik_teacher_calib.json')
    p.add_argument('--ref-top', type=Path, default=next((x for x in (HERE / 'ref_top.jpg', HERE.parent / 'datasets/ik_teacher/ref_top.jpg')
                                                             if x.exists()), HERE / 'ref_top.jpg'),
                   help='the calibration\'s reference top view (a real photo: kept out of git)')
    p.add_argument('--out', type=Path, default=Path.home() / 'so101-data/ik_teacher')
    a = p.parse_args()
    a.offline = a.offline or ''

    def stop_now(signum, frame):  # ssh dropped (SIGHUP) or timeout/kill (SIGTERM): park like Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, stop_now)
    signal.signal(signal.SIGTERM, stop_now)

    rng = np.random.default_rng(a.seed or None)
    kin = L.Kin(a.xml, a.calib, floor_z_m=a.floor_cm / 100)
    tc = json.loads(a.teacher_calib.read_text())
    teacher = Teacher(kin, tc, a)
    if a.offline:
        bus = FakeBus(kin, kin.m100_to_ticks(REST))
        hand = cv2.imread(a.offline_hand) if a.offline_hand else None
        cams = StillCameras(cv2.imread(f'{a.offline}_color.png'), hand)
    else:
        if (HERE / 'PAUSE').exists():
            sys.exit(f'Paused by {HERE / "PAUSE"} (another session works at the arm): nothing started. Remove the file to go on.')
        busy = devices_busy()
        if busy:
            sys.exit(f'The arm or the cameras are in use ({busy}): nothing started. Wait until that program has ended.')
        bus = L.SafeSTS3215(L.find_serial_port(L.FOLLOWER_SERIAL, '/dev/ttyACM1'), exclusive=True)
        cams = None
    arm = Arm(kin, bus, a)
    now = kin.ticks_to_m100(arm.present())
    off = np.abs(now[:5] - REST[:5]).max()
    print(f'present pose {np.round(now, 1)} | rest pose {REST} | largest difference {off:.1f}', flush=True)
    if off > a.tolerance:
        sys.exit('The arm is not in the rest pose of the recordings (or the calibration does not fit). Park it first '
                 '(e.g. ~/grasp quits in the rest pose) and start again.')
    if cams is None:
        cams = Cameras()
    session = a.out / (f'offline_{datetime.now():%Y-%m-%d_%H%M%S}' if a.offline else datetime.now().strftime('%Y-%m-%d_%H%M'))
    con = None

    try:
        top, _ = cams.fresh()
        if teacher.ref is None:
            sys.exit(f'{a.ref_top} is missing (the reference view of the calibration)')
        bricks, plates, plate_xy = teacher.detect(top)
        print(f'top camera vs the calibration\'s reference view: moved {teacher.moved:.1f} px ({teacher.inliers} features); '
              f'compensated', flush=True)
        print(f'{len(plates)} plates; bricks:', flush=True)
        for b in bricks:
            print(f"  {str(b['name'] or b['colour']):11s} px {np.round(b['px']).astype(int)} -> FK xy "
                  f"{np.round(b['xy'] * 100, 1)} cm, outline {b['size_mm']} mm, long side {np.degrees(b['yaw_long']):.0f} deg"
                  f"{'' if b['why'] is None else '  [skip: ' + b['why'] + ']'}", flush=True)
        usable = [b for b in bricks if b['why'] is None]
        plan = None
        for b in usable:
            try:
                plan = teacher.plan(b, rng, centred=a.centred or a.check)
                break
            except ValueError as ex:
                print(f"  no plan for {b['name']}: {ex}", flush=True)
        if plan:
            ph = np.array(plan['phase'])
            print(f"plan for {plan['brick']} ('{plan['prompt']}'): start offset {plan['offset_cm']:.1f} cm, turn {plan['dyaw_deg']:.0f} deg, "
                  f"start {plan['z0'] * 100:.1f} cm, sideways done by {plan['zc'] * 100:.1f} cm, grasp at {plan['grasp_xyz'][2] * 100:.2f} cm "
                  f"(FK), {len(plan['ticks'])} frames ({len(plan['ticks']) / FPS:.1f} s), lowest {plan['z_min_cm']:.2f} cm, "
                  f"largest joint step {plan['max_step_deg']:.2f} deg/tick, xy error in the descent {plan['xy_err_descent_mm']:.1f} mm", flush=True)
            g = tc['grip_closed_on_brick_m100']
            slope = (31.8 - 15.9) / (g['red 2x2'] - g['blue 1x2'])
            gap = lambda o: slope * (o - g['red 2x2']) + 31.8
            print(f"  jaws open {a.grip_open:.1f}-{a.grip_open_max:.1f}: about {gap(a.grip_open):.0f}-{gap(a.grip_open_max):.0f} mm apart "
                  f"(from the operators' closed values), {(gap(a.grip_open) - 31.8) / 2:.0f}-{(gap(a.grip_open_max) - 31.8) / 2:.0f} mm "
                  f"to spare per side on a 2x2; start joints differ from the nearest operator start by {plan['start_dq_deg']:.0f} deg"
                  f"{'  [more than 12: unlike the recordings]' if plan['start_dq_deg'] > 12 else ''}", flush=True)
            for name in ('still', 'correct', 'descend', 'close', 'lift'):
                z = plan['z_cm'][ph == name]
                print(f'  {name:8s} {len(z):3d} frames, jaw tips {z.max():5.2f} -> {z[-1]:5.2f} cm', flush=True)
        out_img = a.out / ('dryrun_top.png' if not a.go else f'top_{datetime.now():%H%M%S}.png')
        out_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), annotate(top, teacher, bricks, plates, plan))
        print(f'picture with the detections and the plan: {out_img}', flush=True)
        if not a.go:
            print('Dry run: nothing moved. --check --go hovers over bricks, --single --go records one slow grasp, '
                  '--loop N --go runs the loop.', flush=True)
            return
        if not (a.check or a.single or a.loop):
            print('--go needs --check, --single or --loop N.', flush=True)
            return

        if a.auto:
            (HERE / 'STOP').unlink(missing_ok=True)
        con = AutoConsole(HERE / 'STOP') if a.auto else (Console() if not a.offline else None)
        stop = con.stop if con else threading.Event()
        ask = (lambda text: None) if a.auto else (lambda text: con.ask(text))  # prompts of --single

        arm.torque_on()
        # the empty-closed gripper value, at rest (nothing in the jaws)
        arm.move(np.append(arm.cmd[:5], kin.m100_to_ticks(np.r_[np.zeros(5), GRIP_CLOSE])[5]), 0.8)
        arm.sleep(0.5)
        empty = float(np.median([kin.ticks_to_m100(arm.present())[5] for _ in range(5)]))
        print(f'gripper empty-closed at {empty:.1f} (m100); success means above {empty + a.hold_margin:.1f}', flush=True)
        if a.check:
            run_check(a, arm, cams, teacher, bricks, session)
            return
        rec = Recorder()
        teacher.speed = a.single_speed if a.single else 1.0
        n_cycles = 1 if a.single else a.loop
        counts, fails, done, tries, view_fails, last_down = {}, 0, 0, [], 0, None
        for prev in sorted(a.out.glob('[0-9]*/ep_*/meta.json')):  # all earlier sessions on the robot
            m = json.loads(prev.read_text())
            counts[m['brick']] = counts.get(m['brick'], 0) + int(m['success'] and not m.get('slow'))
        ep = len(list(session.glob('ep_*'))) if session.exists() else 0
        while done < n_cycles and not stop.is_set():
            if (HERE / 'PAUSE').exists() and not a.offline:
                print(f'{HERE / "PAUSE"} found (another session wants the arm): stopping.', flush=True)
                break
            if a.until and datetime.now().strftime('%H:%M') >= a.until:
                print(f'{a.until} reached: stopping.', flush=True)
                break
            top, _ = cams.fresh()
            try:
                bricks, plates, plate_xy = teacher.detect(top)
            except RuntimeError as ex:  # a hand or something else in the top view
                if a.offline:
                    raise
                if a.auto:
                    view_fails += 1
                    if view_fails > 3:
                        raise AutoStop(f'{ex} (4 times in a row)')
                    print(f'  {ex}; again in 5 s', flush=True)
                    time.sleep(5)
                    continue
                con.ask(f'{ex}\nClear the view (hands away), Enter: ')
                continue
            view_fails = 0
            if last_down is not None:  # the brick set down last cycle must be seen there again
                near = [b for b in bricks if np.linalg.norm(b['xy'] - last_down) < 0.03]
                if not near and not a.offline:
                    con.ask(f'The brick set down at {np.round(last_down * 100, 1)} cm is not seen there (fell over, rolled into a '
                            f'plate?): look, Enter goes on: ')
                last_down = None
            usable = [b for b in bricks if b['why'] is None]
            usable.sort(key=lambda b: (counts.get(b['name'], 0), rng.random()))
            plan = None
            for b in usable:
                for _ in range(8):  # another random start if this one has no clean plan (~80 % plan at once)
                    try:
                        plan = teacher.plan(b, rng, centred=a.centred)
                        b['target'] = True
                        break
                    except ValueError as ex:
                        why = ex
                if plan is not None:
                    break
                print(f"  no plan for {b['name']}: {why}", flush=True)
            if plan is None:
                if a.offline:
                    break
                con.ask('No brick to take (see the list above). Spread the bricks 7 cm apart inside the area, hands away, Enter: ')
                continue
            ep += 1
            folder = session / f'ep_{ep:04d}'
            print(f"[{ep}] {plan['brick']}: offset {plan['offset_cm']:.1f} cm, turn {plan['dyaw_deg']:.0f} deg, start "
                  f"{plan['z0'] * 100:.1f} cm", flush=True)
            if a.single:
                ask('  Enter: move above the start pose (high first, then straight down): ')
            teacher.go_above(arm, plan['start_xyz'], plan['start_yaw'], plan['grip_open'], plan['q0'], final=plan['ticks'][0],
                             path=plan['approach'])
            if a.single:
                ask('  At the start pose. Enter: record the grasp (correct, down, close, lift): ')
            rec.start(folder)
            t_ep = time.time()
            def pause(text):
                if con.ask(text).strip().lower() == 'a':
                    raise KeyboardInterrupt
            stats = teacher.record_piece(arm, cams, rec, plan, pause if (a.single and not a.auto) else None)
            ok, grip = teacher.holding(arm, empty)
            if ok:
                teacher.relax_grip(arm)
            temp = read_temp(bus, 6)
            meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in plan.items()
                    if k not in ('ticks', 'phase', 'z_cm', 'q0', 'approach')}
            meta.update(stats, success=bool(ok), grip_after=grip, grip_empty=empty, gripper_temp_c=temp, time=datetime.now().isoformat(timespec='seconds'),
                        seconds=time.time() - t_ep, slow=bool(a.single and a.single_speed != 1.0), offline=bool(a.offline),
                        calib=str(a.calib), teacher_calib=a.teacher_calib.name, xy_offset=a.xy_offset, fps=FPS)
            rec.finish(meta)
            counts[plan['brick']] = counts.get(plan['brick'], 0) + int(ok)
            tries.append((plan['offset_cm'], bool(ok)))
            print(f"  {'held' if ok else 'MISSED'} (gripper {grip:.1f}); sideways dip {stats['dip_correct_cm']:.2f} cm; "
                  f"{stats['clamped_steps']} clamped steps, {stats['stale_frames']} "
                  f"old frames, tick {stats['tick_dt_ms']['mean']:.1f}/{stats['tick_dt_ms']['max']:.1f} ms; jaw tips measured/planned "
                  f"{stats['z_measured_vs_plan_cm']} cm; gripper servo {temp} C; per brick {counts}", flush=True)
            if temp is not None and temp > a.max_temp:
                con.ask(f'Gripper servo at {temp} C (over {a.max_temp}): let it cool, Enter goes on: ')
            if ok:
                if a.single:
                    ask('  Enter: set the brick down at a free spot: ')
                xy, yaw = teacher.set_down(arm, bricks, plate_xy, rng, plan['yaw'])
                print(f'  set down at {np.round(xy * 100, 1)} cm', flush=True)
                fails, last_down = 0, np.asarray(xy, float)
            else:
                fails += 1
                arm.move(np.append(arm.cmd[:5], kin.m100_to_ticks(np.r_[np.zeros(5), a.grip_open])[5]), 0.4)
            teacher.up_and_rest(arm, GRIP_CLOSE)
            done += 1
            if fails >= 2:
                con.ask('Two misses in a row: look at the bricks and the last pictures, Enter goes on: ')
                fails = 0
        bins = [(0, 0.5), (0.5, 2), (2, 3.01)]
        hist = {f'{lo:g}-{min(hi, 3):g} cm': f'{sum(1 for o, k in tries if lo <= o < hi and k)}/{sum(1 for o, _ in tries if lo <= o < hi)}' for lo, hi in bins}
        print(f'{done} cycles; held per start offset (held/tried): {hist}; successful grasps per brick (all sessions): {counts}; '
              f'raw episodes in {session}', flush=True)
    except KeyboardInterrupt:
        print('\nStopped: up and back to the rest pose.', flush=True)
    except AutoStop as ex:
        print(f'\nStopped (needs a person): {ex}', flush=True)
    finally:
        arm.park(kin)
        cams.close()
        try:
            bus.ser.close()
        except Exception:
            pass


def run_check(a, arm, cams, teacher, bricks, session):
    """Hover centred at 4.3 cm over up to --check-n bricks, with the operators' tool tilt there, and compare the brick
    in the hand image with where it sat at the operators' grasp starts. At the first brick also: 1 cm along +x and +y
    (the image's directions, to turn pixels into mm), 3 cm off in four directions (is the brick still in view at the
    largest start offset?) and the wrist turned 45 deg (the brick must stay put in the image: checks the jaw offset).
    Prints the xy correction that would centre the bricks (--xy-offset) and whether it is consistent."""
    kin = teacher.kin
    ref_all = teacher.c['hand_ref']['all']
    out = session / 'check'
    out.mkdir(parents=True, exist_ok=True)
    J, fixes, first_yaw = None, [], None
    targets = [b for b in bricks if b['why'] is None][:a.check_n]
    tilt_of = lambda R: float(np.degrees(np.arccos(np.clip(-R[2, 0], -1, 1))))
    for i, b in enumerate(targets):
        ref = np.array(teacher.c['hand_ref']['per_brick'].get(b['name'], ref_all)[:2])
        q_ref, sd = teacher.seed(b['xy'])
        yaw = teacher.jaw_yaw_for(b, sd['jaw_yaw'])
        xyz = np.r_[teacher.site_for(b['xy'], yaw), 0.043]
        fwd = kin.fk(kin.rad_to_ticks(np.r_[q_ref, 0]))[1][:, 0]  # the operators' tool axis there
        print(f"[check {i + 1}/{len(targets)}] {b['name']} at {np.round(b['xy'] * 100, 1)} cm", flush=True)
        q = teacher.go_above(arm, xyz, yaw, a.grip_open, q_ref)

        def pose(xyz_, yaw_, seed):
            for w in (0.10, AXIS_W):  # the operators' tilt if it can be held there, else position first
                qq, _, err = kin.ik(xyz_, yaw_, seed=seed, forward=fwd, vertical_weight=w, iterations=200)
                if err <= 0.003:
                    break
            if err > 0.003:
                return None, None
            arm.move(np.append(kin.rad_to_ticks(qq), arm.cmd[5]), 0.8)
            hold = arm.hold_at(arm.cmd)
            return qq, hold

        q, hold = pose(xyz, yaw, q)
        if q is None:
            print('  the operators\' tilt is not reachable here: skipped', flush=True)
            continue

        def look(tag):
            _, hand = cams.fresh(0.3)
            bgr = cv2.cvtColor(hand, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / f'{i + 1}_{b["name"].replace(" ", "_")}_{tag}.jpg'), bgr)
            hb = L.find_blobs(bgr, colours=(b['colour'],), min_area=800, max_area=200000, plates=False)
            return np.array(min(hb, key=lambda x: np.hypot(*(np.array(x['centre']) - ref)))['centre']) if hb else None

        def visit(d, tag, yaw_=None):
            """The brick's centre in the hand image from xyz + d ('unreachable' if the IK cannot get there)."""
            qd, back = pose(xyz + d, yaw if yaw_ is None else yaw_, q)
            if qd is None:
                return 'unreachable'
            c = look(tag)
            arm.move(hold, 0.8)
            return c

        c0 = look('centre')
        tilt = tilt_of(kin.fk(arm.present())[1])
        if i == 0 and c0 is not None:
            cx, cy = visit(np.array([0.01, 0, 0]), 'x1cm'), visit(np.array([0, 0.01, 0]), 'y1cm')
            if isinstance(cx, np.ndarray) and isinstance(cy, np.ndarray):
                J = np.stack([(cx - c0) / 0.01, (cy - c0) / 0.01], 1)  # px per m; columns +x, +y (at this yaw)
                print(f'  hand image: {np.round(J[:, 0] / 1000, 1)} px per mm of +x, {np.round(J[:, 1] / 1000, 1)} per mm of +y', flush=True)
                if abs(np.linalg.det(J)) < (2000.0 ** 2) * 0.1:  # under ~2 px per mm or degenerate: no pixel -> mm conversion
                    print('  the brick hardly moves in the hand image: no mm conversion', flush=True)
                    J = None
            seen = {}
            for tag, d in (('+x', np.array([a.max_offset, 0, 0])), ('-x', np.array([-a.max_offset, 0, 0])),
                           ('+y', np.array([0, a.max_offset, 0])), ('-y', np.array([0, -a.max_offset, 0]))):
                c = visit(d, tag)
                seen[tag] = 'unreachable' if isinstance(c, str) else c is not None
            print(f'  brick in the hand image at {a.max_offset * 100:.0f} cm offset: {seen}' +
                  ('' if all(v is True or v == 'unreachable' for v in seen.values()) else '  -> lower --max-offset'), flush=True)
            c45 = visit(np.zeros(3), 'turned45', yaw + np.pi / 4)
            if isinstance(c45, np.ndarray):
                print(f'  wrist turned 45 deg: brick at {np.round(c45).astype(int)} px vs {np.round(c0).astype(int)} '
                      f'({np.linalg.norm(c45 - c0):.0f} px apart' + ('' if J is None else
                      f', about {np.linalg.norm(np.linalg.solve(J, c45 - c0)) * 1000:.0f} mm') + '); a large gap means the '
                      'jaw offset of the fit is off', flush=True)
        if c0 is None:
            print(f'  brick not found in the hand image (tilt {tilt:.0f} deg)', flush=True)
            continue
        if first_yaw is None:
            first_yaw = yaw
        Jy = J  # the image turns with the wrist: J measured at the first brick's yaw, turned to this one's
        if J is not None and yaw != first_yaw:
            c_, s_ = np.cos(first_yaw - yaw), np.sin(first_yaw - yaw)
            Jy = J @ np.array([[c_, -s_], [s_, c_]])
        fix = None if Jy is None else np.linalg.solve(Jy, ref - c0)  # gripper move that brings the brick to the reference
        if fix is not None:
            fixes.append(fix)
        print(f'  tilt {tilt:.0f} deg (operator there {tilt_of(kin.fk(kin.rad_to_ticks(np.r_[q_ref, 0]))[1]):.0f}); brick at '
              f'{np.round(c0).astype(int)} px, operators\' reference {np.round(ref).astype(int)}: off by {np.round(c0 - ref).astype(int)} px'
              + ('' if fix is None else f' = move the gripper {np.round(fix * 1000, 1)} mm'), flush=True)
    teacher.up_and_rest(arm)
    if fixes:
        f = np.array(fixes)
        spread = float(np.linalg.norm(f.std(0)) * 1000)
        mean = f.mean(0)
        verdict = (f'consistent (spread {spread:.1f} mm): start with --xy-offset {mean[0]:.4f},{mean[1]:.4f}' if spread < 3 and len(f) >= 3
                   else f'not consistent enough (spread {spread:.1f} mm, {len(f)} bricks): no --xy-offset; look at the pictures')
        print(f'corrections per brick (mm): {np.round(f * 1000, 1).tolist()}; mean {np.round(mean * 1000, 1)} mm -> {verdict}. '
              f'Pictures: {out}', flush=True)


if __name__ == '__main__':
    main()
