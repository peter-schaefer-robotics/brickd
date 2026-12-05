#!/usr/bin/env python3
"""Shared parts of the IK teacher for the real SO-101: ik_teacher_calib.py, ik_teacher_collect.py, ik_teacher_dataset.py.

Kinematics as in the lab runner (so101_real_deploy.py on the robot laptop): MuJoCo menagerie so101.xml, raw servo
tick 2047 = 0 rad, site 'gripperframe' at the jaw tips, LeRobot normalised units (m100: -100..100, gripper 0..100) in
the calibration the recordings were made with (latest_follower_arm.json). The runner's servo driver and safety
kinematics are copied here unchanged, so these scripts need neither that file nor torch.

The absolute accuracy of this forward kinematics is unknown (the joint zeros are wherever the arm was held during
calibration). The teacher therefore works in FK coordinates fitted to where the operators' successful grasps closed
(ik_teacher_calib.py): the top camera's map to the table is fitted against them, so smooth FK errors cancel in the
workspace the operators used, and the IK starts from their joint poses.
"""
import glob
import json
import os
import threading
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
FOLLOWER_SERIAL, LEADER_SERIAL = '5C94084974', '5C94082140'
TOP_SERIAL, SIDE_SERIAL = '349222060289', '243722064945'
TICKS_PER_DEG = 4096.0 / 360.0
RAD_PER_TICK = 2 * np.pi / 4096.0

# The five bricks of the recordings: prompt words, colour, footprint (mm), byte-identical prompts as in training.
BRICKS = {
    'red 2x2': ('red', (31.8, 31.8)), 'orange 2x2': ('orange', (31.8, 31.8)), 'green 2x2': ('green', (31.8, 31.8)),
    'green 2x4': ('green', (31.8, 63.6)), 'blue 1x2': ('blue', (15.9, 31.8)),
}
BRICK_TOP_M = 0.024           # Duplo with studs (19.2 + 4.5 mm)
# OpenCV HSV (H 0..179): hue ranges and the least saturation/value per colour, checked on the top stills and the
# recorded top and hand frames (grey table, white arm; the plates are far larger than any brick).
COLOURS = {'red': ([(0, 7), (172, 179)], 110, 60), 'orange': ([(8, 21)], 130, 90),
           'green': ([(42, 88)], 90, 40), 'blue': ([(90, 126)], 130, 50)}  # blue: hue 95 under the evening light (plate-touching blobs are dropped)


def prompt_for(name):
    """'red 2x2' -> 'pick up the red 2x2 brick' (the training prompt, byte for byte)."""
    return f'pick up the {name} brick'


def min_jerk(n):
    s = np.linspace(0, 1, int(n) + 1)[1:]
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


# ---------------------------------------------------------------------------------------------------------------
# Servo driver and safety kinematics: copied from the lab runner (scripts/so101_real_deploy.py), unchanged
# ---------------------------------------------------------------------------------------------------------------
class SafeSTS3215:
    def __init__(self, port, baud=1_000_000, exclusive=False):
        import serial
        self.port = port
        # exclusive (an addition): a lock other programs that ask for one respect (pyserial's flock)
        self.ser = serial.Serial(port, baudrate=baud, timeout=0.05, **({'exclusive': True} if exclusive else {}))
        self.lock = threading.Lock()

    @staticmethod
    def _packet(sid, inst, params):
        body = [sid, len(params) + 2, inst, *params]
        cksum = (~sum(body)) & 0xFF
        return bytes([0xFF, 0xFF, *body, cksum])

    def _txrx(self, sid, inst, params, expect):
        pkt = self._packet(sid, inst, params)
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
            resp = self.ser.read(6 + expect)
        if len(resp) < 6 + expect or resp[0] != 0xFF or resp[1] != 0xFF or resp[2] != sid:
            return None
        return resp[5:5 + expect]

    def disable_torque_all(self):
        for sid in range(1, 7):
            self._txrx(sid, 0x03, [40, 0], 0)

    def enable_torque_all(self):
        for sid in range(1, 7):
            self._txrx(sid, 0x03, [40, 1], 0)

    def set_torque_limit_pct(self, pct=50):
        val = int(np.clip(round(pct * 10), 100, 1000))  # STS3215 RAM addr 48 = Torque_Limit (0..1000)
        for sid in range(1, 7):
            self._txrx(sid, 0x03, [48, val & 0xFF, (val >> 8) & 0xFF], 0)

    def read_positions_ticks(self):
        ticks = np.zeros(6, dtype=np.float64)
        for sid in range(1, 7):
            val = None
            for _ in range(5):
                raw = self._txrx(sid, 0x02, [56, 2], 2)
                if raw is not None:
                    v = raw[0] | (raw[1] << 8)
                    if v & 0x8000:
                        v = -(v & 0x7FFF)
                    val = float(v)
                    break
                time.sleep(0.004)
            if val is None:
                raise RuntimeError(f'Failed to read servo ID {sid} on {self.port}')
            ticks[sid - 1] = val
        return ticks

    def write_goal_positions_ticks(self, ticks):
        for sid in range(1, 7):
            val = int(np.clip(round(float(ticks[sid - 1])), 0, 4095))
            self._txrx(sid, 0x03, [42, val & 0xFF, (val >> 8) & 0xFF], 0)

    def close(self):
        try:
            self.disable_torque_all()
        finally:
            self.ser.close()


def find_serial_port(serial_hint, fallback):
    for link in sorted(glob.glob('/dev/serial/by-id/*')):
        if serial_hint in os.path.basename(link):
            return os.path.realpath(link)
    return fallback


def find_hand_video():
    for link in sorted(glob.glob('/dev/v4l/by-id/*Innomaker*index0')):
        return os.path.realpath(link)
    return 16


class Kin:
    """The runner's SafetyKinematics (same conversions, FK and safety filter) plus the gripper frame's orientation,
    a point on the gripper and the lab teacher's IK (src/sim/ik_teacher.py IK.solve, ported to this model)."""

    def __init__(self, xml, calib, floor_z_m=0.005):
        self.model = mj.MjModel.from_xml_path(str(xml))
        self.data = mj.MjData(self.model)
        self.qidx = np.array([self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS])
        self.vidx = np.array([self.model.jnt_dofadr[self.model.joint(j).id] for j in JOINTS])
        self.site_id = self.model.site('gripperframe').id
        self.body_id = self.model.site_bodyid[self.site_id]
        self.cal = json.loads(Path(calib).read_text()) if not isinstance(calib, dict) else calib
        self.cmin = np.array([float(self.cal[j]['range_min']) for j in JOINTS[:5]], dtype=np.float64)
        self.cmax = np.array([float(self.cal[j]['range_max']) for j in JOINTS[:5]], dtype=np.float64)
        self.gmin = float(self.cal['gripper']['range_min'])
        self.gmax = float(self.cal['gripper']['range_max'])
        self.floor_z_m = floor_z_m
        # IK limits: the calibrated range (the real arm's; the operators went past the model's limits, e.g. elbow
        # -101 deg where the model stops at -97), 3 deg off the ends
        lo, hi = (self.cmin - 2047.0) * RAD_PER_TICK, (self.cmax - 2047.0) * RAD_PER_TICK
        self.lim = np.stack([lo + np.radians(3), hi - np.radians(3)], 1)

    # --- the runner's SafetyKinematics -------------------------------------------------------------------------
    def ticks_to_m100(self, ticks):
        t = np.asarray(ticks, dtype=np.float64)
        body = (t[:5] - self.cmin) / (self.cmax - self.cmin) * 200.0 - 100.0
        grip = (t[5:6] - self.gmin) / (self.gmax - self.gmin) * 100.0
        return np.concatenate([body, grip]).astype(np.float32)

    def m100_to_ticks(self, m100):
        a = np.asarray(m100, dtype=np.float64)
        body = (a[:5] + 100.0) / 200.0 * (self.cmax - self.cmin) + self.cmin
        grip = a[5:6] / 100.0 * (self.gmax - self.gmin) + self.gmin
        ticks = np.concatenate([body, grip])
        return np.clip(ticks, np.append(self.cmin, self.gmin), np.append(self.cmax, self.gmax))

    def fk_xyz(self, ticks):
        return self.fk(ticks)[0]

    def filter_safe_ticks(self, cur_ticks, target_ticks, max_step_deg):
        """Clamp step size and hold the body joints if FK would drop below floor_z_m (the runner's filter)."""
        max_step_ticks = max_step_deg * 4096.0 / 360.0
        lo, hi = np.append(self.cmin, self.gmin), np.append(self.cmax, self.gmax)
        clamped = np.clip(target_ticks, lo, hi)
        stepped = cur_ticks + np.clip(clamped - cur_ticks, -max_step_ticks, max_step_ticks)
        if self.fk_xyz(stepped)[2] < self.floor_z_m:
            safe = np.array(cur_ticks, dtype=np.float64).copy()
            safe[5] = stepped[5]
            return safe, True
        return stepped, False

    # --- additions --------------------------------------------------------------------------------------------
    @staticmethod
    def ticks_to_rad(ticks):
        return (np.asarray(ticks, dtype=np.float64) - 2047.0) * RAD_PER_TICK

    @staticmethod
    def rad_to_ticks(q):
        return np.asarray(q, dtype=np.float64) / RAD_PER_TICK + 2047.0

    def _set(self, q_rad):
        self.data.qpos[self.qidx[:len(q_rad)]] = q_rad
        mj.mj_kinematics(self.model, self.data)

    def fk(self, ticks):
        """(site xyz, site rotation) for raw ticks. Site x = tool axis (down when grasping), site z = jaw axis."""
        self._set(self.ticks_to_rad(ticks))
        return self.data.site_xpos[self.site_id].copy(), self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def fk_m100(self, m100):
        return self.fk(self.m100_to_ticks(m100))

    def point(self, ticks, offset):
        """A point fixed to the gripper: offset (x tool, y, z jaw axis) in the site frame, m."""
        p, R = self.fk(ticks)
        return p + R @ np.asarray(offset, float)

    def jaw_yaw(self, R):
        """Direction of the jaw axis (site z) on the table, rad."""
        return float(np.arctan2(R[1, 2], R[0, 2]))

    def ik(self, xyz, yaw=None, seed=None, forward=(0.0, 0.0, -1.0), vertical_weight=0.10, offset=(0.0, 0.0, 0.0),
           iterations=100, lock_roll=False, tol=0.002):
        """Damped least squares as the lab teacher's IK.solve: the gripper point `offset` (site frame) at xyz, the tool
        axis (site x) towards `forward` (weighted), the jaw axis (site z) along yaw on the table, either sign (weight
        0.055). Joints in rad within the calibrated range; seed in rad (5 or 6 values). Returns (q 5 rad, cost,
        position error m)."""
        m, d = self.model, self.data
        n = 4 if lock_roll else 5
        q = np.zeros(5) if seed is None else np.array(seed, float)[:5].copy()
        target, fwd = np.asarray(xyz, float), np.asarray(forward, float) / np.linalg.norm(forward)
        jaw = None if yaw is None else np.array([np.cos(yaw), np.sin(yaw), 0.0])
        off = np.asarray(offset, float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        best = (np.inf, q.copy(), np.inf)
        idx = self.vidx[:n]
        for _ in range(iterations):
            self._set(q)
            mj.mj_comPos(m, d)  # mj_jac needs it (cdof)
            R = d.site_xmat[self.site_id].reshape(3, 3)
            pt = d.site_xpos[self.site_id] + R @ off
            mj.mj_jac(m, d, jp, jr, pt, self.body_id)
            p = target - pt
            f = R[:, 0]
            rows, errs = [jp[:, idx], vertical_weight * np.cross(jr[:, idx].T, f).T], [p, vertical_weight * (fwd - f)]
            if jaw is not None:
                z = R[:, 2]
                j = jaw if z @ jaw >= 0 else -jaw
                rows.append(0.055 * np.cross(jr[:, idx].T, z).T)
                errs.append(0.055 * (j - z))
            J, err = np.vstack(rows), np.concatenate(errs)
            cost = float(np.linalg.norm(err))
            if cost < best[0]:
                best = (cost, q.copy(), float(np.linalg.norm(p)))
            if np.linalg.norm(p) < tol * 0.5 and cost < 0.013:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + 0.008 ** 2 * np.eye(len(err)), err)
            q[:n] = np.clip(q[:n] + np.clip(dq, -0.14, 0.14), self.lim[:n, 0], self.lim[:n, 1])
        return best[1], best[0], best[2]

    def rad5_to_ticks(self, q5, grip_ticks):
        return np.append(self.rad_to_ticks(q5), grip_ticks)


# ---------------------------------------------------------------------------------------------------------------
# Vision: bricks by colour, the top camera's map to the table (in FK coordinates)
# ---------------------------------------------------------------------------------------------------------------
def colour_mask(hsv, colour):
    ranges, smin, vmin = COLOURS[colour]
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        m |= (h >= lo) & (h <= hi)
    return m & (s >= smin) & (v >= vmin)


# The plates (bins): pink, cyan and green; only components far larger than a brick count. The blue brick's hue
# touches the cyan plate's, the green brick's the green plate's: a brick blob inside or touching a plate is not used.
PLATES = {'pink': ([(155, 179)], 40, 130, 140), 'cyan': ([(85, 100)], 150, 120, 255), 'green': ([(68, 90)], 150, 90, 255)}


def find_plates(bgr, min_area=15000):
    """[{colour, area, centre (u, v), hull}] and a mask of all plates (filled hulls, dilated 8 px)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    allm = np.zeros(h.shape, np.uint8)
    out = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for c, (ranges, smin, vmin, smax) in PLATES.items():
        m = np.zeros(h.shape, bool)
        for lo, hi in ranges:
            m |= (h >= lo) & (h <= hi)
        m = (m & (s >= smin) & (s <= smax) & (v >= vmin)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < min_area:
                continue
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(max(cs, key=cv2.contourArea))
            cv2.drawContours(allm, [hull], -1, 1, -1)
            out.append({'colour': c, 'area': int(st[i, cv2.CC_STAT_AREA]), 'centre': tuple(map(float, cen[i])), 'hull': hull})
    allm = cv2.dilate(allm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return out, allm.astype(bool)


def find_blobs(bgr, colours=tuple(COLOURS), min_area=250, max_area=12000, exclude=None, open_px=3, plates=True):
    """Saturated blobs per colour: [{colour, area, centre (u, v), contour, bbox}], largest first. exclude: a mask of
    pixels to ignore (the arm). Blobs larger than max_area are dropped, and with plates=True every blob that lies
    in or touches a plate (find_plates)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if plates:
        pm = find_plates(bgr)[1]
        exclude = pm if exclude is None else (exclude | pm)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
    out = []
    for c in colours:
        m = colour_mask(hsv, c).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            a = int(st[i, cv2.CC_STAT_AREA])
            if not min_area <= a <= max_area:
                continue
            if exclude is not None and exclude[lab == i].mean() > 0.05:  # in or touching a plate, or on the arm
                continue
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(cs, key=cv2.contourArea)
            out.append({'colour': c, 'area': a, 'centre': (float(cen[i][0]), float(cen[i][1])), 'contour': cnt,
                        'bbox': tuple(int(x) for x in st[i, :4])})
    return sorted(out, key=lambda b: -b['area'])


def view_shift(ref_bgr, live_bgr, exclude_right=True):
    """The top camera moves a few pixels over time (2-3 px during the recordings, 5.4 px an hour later): the
    homography live pixel -> reference pixel from features of the static scene (ArUco sheet, tape, table edges; moved
    bricks and plates drop out in RANSAC). Returns (H live->ref or None, median residual shift px, inliers)."""
    orb = cv2.ORB_create(5000)
    g1, g2 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (ref_bgr, live_bgr))
    mask = np.full(g1.shape, 255, np.uint8)
    if exclude_right:
        mask[:420, 860:] = 0  # the arm
    k1, d1 = orb.detectAndCompute(g1, mask)
    k2, d2 = orb.detectAndCompute(g2, mask)
    if d1 is None or d2 is None:
        return None, None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(m) < 40:
        return None, None, len(m)
    p1 = np.float32([k1[x.queryIdx].pt for x in m])
    p2 = np.float32([k2[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(p2, p1, cv2.RANSAC, 2.0)
    if H is None or inl.sum() < 40:
        return None, None, int(0 if inl is None else inl.sum())
    inl = inl.ravel().astype(bool)
    moved = np.linalg.norm(cv2.perspectiveTransform(p2[inl].reshape(-1, 1, 2), H).reshape(-1, 2) - p2[inl], axis=1)
    return H, float(np.median(moved)), int(inl.sum())


class TopMap:
    """Top camera pixel (1280x720) <-> table point in FK coordinates at the brick-top plane, from the homography
    ik_teacher_calib.py fitted to the operators' grasps (same detector there and here, so the oblique view's bias of
    the blob centre cancels). The fit is in the pixels of a reference frame; set_shift() takes the live view's
    homography to it (view_shift), so a camera that moved a little still maps right."""

    def __init__(self, calib):
        self.c = json.loads(Path(calib).read_text()) if not isinstance(calib, dict) else calib
        self.H0 = np.array(self.c['H_px_to_xy'], float)
        self.set_shift(np.eye(3))

    def set_shift(self, H_live_to_ref):
        self.shift = np.asarray(H_live_to_ref, float)
        self.H = self.H0 @ self.shift
        self.Hinv = np.linalg.inv(self.H)

    def xy(self, uv):
        p = cv2.perspectiveTransform(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)
        return p[0] if np.ndim(uv) == 1 else p

    def px(self, xy):
        p = cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), self.Hinv).reshape(-1, 2)
        return p[0] if np.ndim(xy) == 1 else p

    def footprint(self, blob):
        """The blob outline on the table (m): centre, size (short, long) and yaw of the long side (rad)."""
        pts = self.xy(blob['contour'].reshape(-1, 2).astype(np.float64)).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        yaw = np.radians(ang) + (np.pi / 2 if w < h else 0.0)
        return np.array([cx, cy]), (min(w, h), max(w, h)), float((yaw + np.pi / 2) % np.pi - np.pi / 2), \
            float(cv2.contourArea(pts))

    def grasp_xy(self, blob):
        return self.xy(np.array(blob['centre']))


class FittedTopView:
    """ik_start.py's TopView interface (warp, to_xy, to_px, lift; size, s, C) on the map fitted to the operators'
    grasps (ik_teacher_calib.json) instead of the 09:46 homography, for the top stream at 1280x720. Against the
    operators' 78 grasps the old homography with its parallax correction misses by 53 mm (median, almost constant:
    -45 mm in x, +27 mm in y; the arm was calibrated again at 14:06 and the camera drifts), this map by 6 mm (their
    own scatter). warp() of a colour picture first measures the camera's drift against the reference view
    (view_shift) and takes it out; lift() is the identity, as the fit maps blob centres at the brick-top plane.

        view = FittedTopView(Path.home() / 'ik_teacher/ik_teacher_calib.json', Path.home() / 'ik_teacher/ref_top.jpg')
        bricks, td, mask = ik_start.find_bricks(rgb, view)      # unchanged otherwise
    """

    def __init__(self, calib, ref, size=480, x_range=(0.0, 0.48), y_range=(-0.26, 0.22), max_shift=25.0):
        self.map = TopMap(calib)
        self.ref = cv2.imread(str(ref)) if not isinstance(ref, np.ndarray) else ref
        if self.ref is None:
            raise FileNotFoundError(f'reference view {ref}')
        (x0, x1), (y0, _) = x_range, y_range
        self.size, self.x1, self.y0, self.s = int(size), x1, y0, (x1 - x0) / (int(size) - 1)
        self.T = np.array([[-self.s, 0, x1], [0, self.s, y0], [0, 0, 1.]])  # table view pixel -> x, y
        self.C, self.moved, self.inliers, self.max_shift = None, None, 0, max_shift
        self.H_td = np.linalg.inv(self.T) @ self.map.H

    def update(self, rgb):
        """Measure the camera's drift on this picture (RGB) and map through the reference view."""
        H, self.moved, self.inliers = view_shift(self.ref, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if H is None or self.moved > self.max_shift:
            raise RuntimeError(f'the top view does not match the reference (shift {self.moved} px, {self.inliers} features)')
        self.map.set_shift(H)
        self.H_td = np.linalg.inv(self.T) @ self.map.H

    def warp(self, img):
        if img.ndim == 3:
            self.update(img)
        return cv2.warpPerspective(img, self.H_td, (self.size, self.size), flags=cv2.INTER_LINEAR)

    def to_xy(self, u, v):
        return np.array([self.x1 - u * self.s, self.y0 + v * self.s])

    def to_px(self, xy):
        return np.array([(self.x1 - xy[0]) / self.s, (xy[1] - self.y0) / self.s])

    def lift(self, xy, h):
        return np.asarray(xy, float)


def name_brick(blob, topmap):
    """Which of the five bricks: colour, and for green the footprint (2x4 about twice a 2x2). None if the size does
    not fit an upright brick (lying on its side, two bricks touching, a hand)."""
    _, (short, long_), _, area = topmap.footprint(blob)
    area_mm2 = area * 1e6
    c = blob['colour']
    if c == 'green':
        name = 'green 2x4' if long_ > 0.050 or area_mm2 > 1900 else 'green 2x2'
    else:
        name = {'red': 'red 2x2', 'orange': 'orange 2x2', 'blue': 'blue 1x2'}[c]
    exp = np.prod(BRICKS[name][1])
    ok = 0.5 * exp < area_mm2 < 2.6 * exp  # the oblique view adds the side faces to the outline
    return name if ok else None


def grasp_yaw(name, fp_yaw):
    """Jaw axis direction for a top grasp: across the narrow side. A square 2x2 can be taken either way: the axis
    closest to the arm's radial direction is chosen by the caller (modulo 90 deg)."""
    return fp_yaw + np.pi / 2


def wrap(a, period):
    """Angle into (-period/2, period/2]."""
    return (a + period / 2) % period - period / 2


def table_hull_contains(hull, xy, shrink=0.0):
    """Inside the convex hull of the operators' grasp points (shrunk by `shrink` m)."""
    hull = np.asarray(hull, np.float32)
    d = cv2.pointPolygonTest(hull.reshape(-1, 1, 2), (float(xy[0]), float(xy[1])), True)
    return d >= shrink
