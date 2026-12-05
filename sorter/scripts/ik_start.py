#!/usr/bin/env python3
"""Start pose for the real-arm grasp tests by IK: the one brick in front of the robot from the top camera, then the
gripper straight above it, where the policy's training grasps start. smolvla_grasp_test.py uses it (the default
there); on its own it only looks, the arm stays as it is:

    ~/so101-vla-env/bin/python ~/ik_start.py          # one top picture: the brick found, saved with markings

The brick: the top RealSense picture is warped into the colleague's straight-down table view
(~/so101-lab/calibration/latest_top_homography.json: raw 640x480 pixels -> 480x480 px over x 0..0.48 m,
y -0.26..0.22 m of the robot base, fitted from gripper touches, RMS 4.6 mm). The brick is the one saturated blob of
brick size there: the plates are far bigger, the white arm, the grey table, the paper and the tape unsaturated, and
everything nearer than 14 cm to the base is left out (the parked arm, its red cables). Its top face is 19 mm above
the table, so it shows a little away from the camera's foot point: corrected with the camera centre that the
homography and the intrinsics give.

The start: the gripper frame above the brick's centre, the tool pointing down, the jaws across the brick's short side
(a 2x2 either way, whichever needs less wrist roll). For the policies trained on the recordings at 4.3 cm and 0.4 cm
further out than the grasp point, the medians of the 103 recorded grasps (they start within +-1 cm of it, the tool
7 deg off vertical); for the simulation-trained policy 5.5 cm over the brick's top, as its teacher did. IK: damped
least squares on the runner's kinematics (so101.xml, tick 2047 = 0 rad, site gripperframe: X = tool forward, Z = the
jaw opening), the simulation teacher's formulation.

Accuracy: the homography dates from 09:46, before the arm was calibrated again (wrist flex 7.6 deg, shoulder lift
2.9 deg apart), and the kinematics' zero is the calibration pose, so the start can be about a centimetre off. A
constant error can be taken out with --shift-cm (smolvla_grasp_test.py) once it is seen.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HOMOGRAPHY = Path.home() / 'so101-lab/calibration/latest_top_homography.json'
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
TOP_SERIAL = '349222060289'
DUPLO_MM = 31.8          # 1x2 = 31.8 x 15.9 mm, 2x2 = 31.8 x 31.8, 2x4 = 63.6 x 31.8
BRICK_HEIGHT = 0.0192    # a Duplo brick (a plate 0.0096)
REAL_START_Z, REAL_START_OUT = 0.043, 0.004   # recorded grasp starts: 4.3 cm high, 0.4 cm further out (medians)
SIM_HOVER = 0.055        # the simulation teacher's hover: gripper frame 5.5 cm over the brick's top
NEAR_BASE = 0.14         # m: nothing is looked for nearer to the base (the recorded grasps: x >= 16 cm)
HUES = ((0, 7, 'red'), (7, 19, 'orange'), (19, 34, 'yellow'), (34, 85, 'green'), (85, 130, 'blue'),
        (130, 165, 'purple'), (165, 181, 'red'))
TICK = 2 * np.pi / 4096


def rad(ticks):
    return (np.asarray(ticks, float) - 2047.0) * TICK


def ticks_of(q):
    return np.asarray(q, float) / TICK + 2047.0


def camera_centre(table_to_px, K):
    """The camera centre in table coordinates (x, y, height) from the homography table plane -> image."""
    B = np.linalg.inv(K) @ table_to_px
    lam = 2 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if B[2, 2] * lam < 0:  # the table lies in front of the camera
        lam = -lam
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    C = -(U @ Vt).T @ t
    return C if 0.3 < C[2] < 2.0 else None


class TopView:
    """Pixels of the top camera's stream in use <-> robot base xy on the table, through the homography fitted on the
    640x480 mode (same lens: the two modes differ only by their intrinsics)."""

    def __init__(self, K_cur, K640, path=HOMOGRAPHY):
        d = path if isinstance(path, dict) else json.loads(Path(path).read_text())
        self.source = d
        H = np.array(d['H_raw_to_topdown'], float)
        (x0, x1), (y0, _), n = d['topdown_x_range'], d['topdown_y_range'], int(d['topdown_size'])
        self.size, self.x1, self.y0, self.s = n, x1, y0, (x1 - x0) / (n - 1)
        T = np.array([[-self.s, 0, x1], [0, self.s, y0], [0, 0, 1.]])  # table view pixel (u, v) -> x, y
        self.H_td = H @ K640 @ np.linalg.inv(K_cur)  # stream pixel -> table view pixel
        self.C = camera_centre(np.linalg.inv(T @ H), K640)

    def warp(self, img):
        return cv2.warpPerspective(img, self.H_td, (self.size, self.size), flags=cv2.INTER_LINEAR)

    def to_xy(self, u, v):
        return np.array([self.x1 - u * self.s, self.y0 + v * self.s])

    def to_px(self, xy):
        return np.array([(self.x1 - xy[0]) / self.s, (xy[1] - self.y0) / self.s])

    def lift(self, xy, h):
        """Where something seen at table point xy really is if it sits h above the table."""
        if self.C is None:
            return np.asarray(xy, float)
        return self.C[:2] + (np.asarray(xy, float) - self.C[:2]) * (1 - h / self.C[2])

    def project(self, xyz):
        """Robot base point (x, y, z) -> pixel of the stream in use (the inverse of lift and the homography)."""
        x, y, z = (float(v) for v in xyz)
        if self.C is not None and z:
            f = self.C[2] / (self.C[2] - z)
            x, y = self.C[0] + (x - self.C[0]) * f, self.C[1] + (y - self.C[1]) * f
        u, v = self.to_px((x, y))
        p = np.linalg.solve(self.H_td, np.array([u, v, 1.]))
        return p[:2] / p[2]


def refit_homography(ik, cal_now, path=HOMOGRAPHY):
    """The homography refitted in today's joint readings. Its touch samples hold the servo readings under the
    calibration named in the file (follower_calib); the servos' homing offsets were rewritten since, and a servo reads
    raw - homing, so the same touch poses read t - (h_now - h_then) today. Their FK today gives the table points the
    touched pixels belong to. (This sign brings the six touches to -0.1..0.6 cm above the table; the file's own FK
    had them at 0.7-1.9 cm.)"""
    d = json.loads(Path(path).read_text())
    then = json.loads(Path(d['follower_calib']).read_text())
    dh = np.array([cal_now[j]['homing_offset'] - then[j]['homing_offset'] for j in JOINTS], float)
    (x0, x1), (y0, y1), n = d['topdown_x_range'], d['topdown_y_range'], int(d['topdown_size'])
    src, dst, samples = [], [], []
    for s in d['samples']:
        ticks = np.asarray(s['ticks'], float) - dh
        pos, _ = ik.pose(ticks)
        src.append([s['u'], s['v']])
        dst.append([(x1 - pos[0]) / (x1 - x0) * (n - 1), (pos[1] - y0) / (y1 - y0) * (n - 1)])
        samples.append({**s, 'ticks': ticks.round(1).tolist(), 'xyz_m': pos.round(5).tolist()})
    src, dst = np.array(src, np.float64), np.array(dst, np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    err = np.linalg.norm(cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2) - dst, axis=1) * (x1 - x0) / (n - 1) * 1000
    return {**d, 'H_raw_to_topdown': H.tolist(), 'samples': samples, 'refit': 'touch ticks converted to today\'s homing offsets',
            'touch_heights_cm': [round(s['xyz_m'][2] * 100, 2) for s in samples],
            'rms_err_mm': round(float(np.sqrt((err ** 2).mean())), 2), 'max_err_mm': round(float(err.max()), 2)}


def find_bricks(rgb, view, brick_height=BRICK_HEIGHT):
    """Brick-sized saturated blobs in the table view, nearest to the middle of the recorded grasps first."""
    td = view.warp(rgb)
    hsv = cv2.cvtColor(td, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] >= 110) & (hsv[..., 2] >= 60)).astype(np.uint8)
    mask &= (view.warp(np.full(rgb.shape[:2], 255, np.uint8)) > 0).astype(np.uint8)  # inside the picture
    mask[:, int(view.to_px((NEAR_BASE, 0))[0]):] = 0  # near the base: the parked arm and its cables
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    px_mm = view.s * 1000
    bricks = []
    for c in contours:
        area = cv2.contourArea(c) * px_mm ** 2
        rect = cv2.minAreaRect(c)
        (cu, cv_), (w, h), _ = rect
        L, W = max(w, h) * px_mm, min(w, h) * px_mm
        if not 250 <= area <= 4200 or L > 95 or area / max(L * W, 1) < 0.65:
            continue
        box = cv2.boxPoints(rect)
        e1, e2 = box[1] - box[0], box[2] - box[1]
        e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        yaw = float(np.arctan2(e[1], -e[0]))  # long axis on the table (u = -x, v = +y)
        inside = np.zeros_like(mask)
        cv2.drawContours(inside, [c], -1, 1, -1)
        hue = float(np.median(hsv[..., 0][inside > 0]))
        colour = next(name for lo, hi, name in HUES if lo <= hue < hi)
        shape = '1x2' if W < 0.75 * DUPLO_MM else ('2x4' if L > 1.5 * DUPLO_MM else '2x2')
        seen = view.to_xy(cu, cv_)
        bricks.append(dict(xy=view.lift(seen, 0.6 * brick_height), seen_xy=seen, yaw=yaw,
                           size_mm=(int(round(L)), int(round(W))), area_mm2=int(round(area)), colour=colour, shape=shape,
                           px=(float(cu), float(cv_)), box=box))
    bricks.sort(key=lambda b: np.hypot(b['xy'][0] - 0.28, b['xy'][1]))
    return bricks, td, mask


def describe(b):
    return (f"{b['colour']} {b['shape']} at x {b['xy'][0] * 100:.1f} cm, y {b['xy'][1] * 100:.1f} cm, long axis "
            f"{np.degrees(b['yaw']):.0f} deg, {b['size_mm'][0]}x{b['size_mm'][1]} mm seen")


class IK:
    """Damped least squares on the runner's model, as the simulation teacher's IK: the gripper frame at a point, its
    X axis (tool forward) straight down, its Z axis (the jaw opening) along a direction on the table."""

    def __init__(self, kin):
        import mujoco as mj
        self.mj, self.m = mj, kin.model
        self.d = mj.MjData(self.m)
        self.qidx = np.asarray(kin.qidx)
        self.vidx = np.array([self.m.jnt_dofadr[self.m.joint(j).id] for j in JOINTS])
        self.site = kin.site_id
        self.lim = np.stack([rad(np.append(kin.cmin, kin.gmin)), rad(np.append(kin.cmax, kin.gmax))], 1)

    def pose(self, ticks):
        self.d.qpos[self.qidx] = rad(ticks)
        self.mj.mj_forward(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, xyz, jaw, seed_ticks, iterations=300, vertical=0.10):
        mj, m, d, idx = self.mj, self.m, self.d, self.vidx[:5]
        xyz, q = np.asarray(xyz, float), rad(seed_ticks)
        jp, jr, down = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.array([0., 0., -1.])
        best = (np.inf, q.copy())
        for _ in range(iterations):
            d.qpos[self.qidx] = q
            mj.mj_forward(m, d)
            R, p = d.site_xmat[self.site].reshape(3, 3), xyz - d.site_xpos[self.site]
            mj.mj_jacSite(m, d, jp, jr, self.site)
            f, z = R[:, 0], R[:, 2]
            rows, errs = [jp[:, idx], vertical * np.cross(jr[:, idx].T, f).T], [p, vertical * (down - f)]
            if jaw is not None:
                j = jaw if z @ jaw >= 0 else -jaw
                rows.append(.055 * np.cross(jr[:, idx].T, z).T)
                errs.append(.055 * (j - z))
            J, err = np.vstack(rows), np.concatenate(errs)
            cost = float(np.linalg.norm(err))
            if cost < best[0]:
                best = (cost, q.copy())
            if np.linalg.norm(p) < .002 and cost < .01:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + .008 ** 2 * np.eye(len(err)), err)
            q[:5] = np.clip(q[:5] + np.clip(dq, -.14, .14), self.lim[:5, 0] + .02, self.lim[:5, 1] - .02)
        ticks = ticks_of(best[1])
        pos, R = self.pose(ticks)
        return ticks, dict(err_mm=float(np.linalg.norm(pos - xyz)) * 1000, pos=pos,
                           tilt_deg=float(np.degrees(np.arccos(np.clip(-R[2, 0], -1, 1)))))


def plan_start(ik, brick, sim, seed_ticks, offset=(0., 0.), shift=(0., 0.), brick_height=BRICK_HEIGHT, above=0.06):
    """Joint targets (ticks; the gripper as in seed_ticks) for the start above the brick and for `above` higher."""
    xy = np.asarray(brick['xy'], float) + np.asarray(shift, float)
    if sim:  # as the simulation's approach: 5.5 cm over the top, up to 3 cm lower where the arm cannot reach that high
        heights = [brick_height + SIM_HOVER - d for d in (0.0, 0.01, 0.02, 0.03)]
    else:
        heights = [REAL_START_Z]
        xy = xy + REAL_START_OUT * xy / np.linalg.norm(xy)
    yaw = brick['yaw']
    jaws = [np.array([-np.sin(yaw), np.cos(yaw), 0.])]  # across the long axis
    if brick['shape'] == '2x2':
        jaws.append(np.array([np.cos(yaw), np.sin(yaw), 0.]))
    for z in heights:
        target = np.r_[xy + np.asarray(offset, float), z]
        best = None
        for jaw in jaws:
            start, info = ik.solve(target, jaw, seed_ticks)
            score = info['err_mm'] + abs(start[4] - seed_ticks[4]) / 4096 * 100  # mm + a little for wrist roll
            if best is None or score < best[0]:
                best = (score, start, info)
        if best[2]['err_mm'] < 8:
            break
    _, start, info = best
    # The approach point straight above: position first, the tool may tilt (higher up at mid reach the wrist cannot
    # keep it pointing down), the wrist roll already as at the start; lower if it cannot get there.
    for up in (above, 0.045, 0.03, 0.02):
        high, info_high = min((ik.solve(target + [0, 0, up], None, s, vertical=0.02) for s in (start, seed_ticks)),
                              key=lambda r: r[1]['err_mm'])
        if info_high['err_mm'] < 4:
            break
    high[4] = start[4]
    start[5] = high[5] = seed_ticks[5]
    _, R = ik.pose(start)
    return dict(target=target, start=start, high=high, err_mm=info['err_mm'], tilt_deg=info['tilt_deg'],
                high_err_mm=info_high['err_mm'], high_cm=up * 100, jaw=R[:, 2].copy())


# Hand camera: where the brick's blob centre is at the recorded grasp starts (median u, v in the 640x480 picture;
# ik_teacher_calib.json 'hand_ref', per brick where known)
HAND_REF_ALL = (355.1, 265.0)
# Colour masks for the HAND camera (hue ranges, min saturation, min value). Its white balance makes the orange 2x2
# look salmon: hue ~2, saturation ~125 (the top camera's masks, orange 8-21 / 130, missed it at every start at 21:49).
BRICK_HUES = {'red': ([(0, 12), (165, 179)], 70, 50), 'orange': ([(0, 25), (168, 179)], 70, 50),
              'green': ([(35, 90)], 70, 40), 'blue': ([(90, 130)], 70, 40)}


def hand_ref(name, calib=None):
    try:
        ref = json.loads(Path(calib or FITTED / 'ik_teacher_calib.json').read_text())['hand_ref']
        return tuple(ref['per_brick'].get(name, ref['all'])[:2])
    except (OSError, KeyError, ValueError):
        return HAND_REF_ALL


def hand_brick(hand_rgb, colour, min_area=1500, max_area=60000):
    """Centre (u, v) of the brick of this colour in the hand picture: its largest blob of brick size (a plate in view
    is far bigger). None if there is none."""
    hsv = cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2HSV)
    ranges, smin, vmin = BRICK_HUES.get(colour, ([(0, 179)], 110, 60))
    h = hsv[..., 0]
    mask = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        mask |= (h >= lo) & (h <= hi)
    mask = (mask & (hsv[..., 1] >= smin) & (hsv[..., 2] >= vmin)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
          if min_area <= cv2.contourArea(c) <= max_area]
    if not cs:
        return None
    m = cv2.moments(max(cs, key=cv2.contourArea))
    return np.array([m['m10'] / m['m00'], m['m01'] / m['m00']])


def centre_on_brick(arm, ik, plan, colour, ref_uv, grab_hand, step=0.008, tol_px=12.0, max_shift=0.03, rounds=3,
                    say=print):
    """Move the start over the table until the brick sits in the hand picture where it sat at the recorded grasp
    starts, whatever the camera map got wrong. Two probe moves of `step` (x, then y) give the picture's response
    (pixels per metre, it turns with the wrist), then up to `rounds` corrections, each at most 2 cm, all together at
    most `max_shift`. Height and jaw direction stay. Returns what it did (shift in m, pixel error before and after)."""
    target, jaw, ticks = plan['target'].copy(), plan['jaw'], plan['start'].copy()
    out = dict(shift=[0.0, 0.0], err_px_before=None, err_px_after=None, rounds=0, note='')

    def go(xyz):
        nonlocal ticks
        q, _ = ik.solve(xyz, jaw, ticks)
        q[5] = ticks[5]
        arm.move(q, 0.4)
        arm.hold_at(q, tries=2)
        ticks = q
        return hand_brick(grab_hand(), colour)

    p0 = hand_brick(grab_hand(), colour)
    if p0 is None:
        out['note'] = 'no brick in the hand picture: not centred'
        return out
    ref = np.asarray(ref_uv, float)
    out['err_px_before'] = float(np.linalg.norm(ref - p0))
    if out['err_px_before'] < tol_px:
        out['err_px_after'], out['note'] = out['err_px_before'], 'already centred'
        return out
    px = go(target + [step, 0, 0])
    py = go(target + [step, step, 0]) if px is not None else None
    if px is None or py is None:
        go(target)
        out['note'] = 'brick lost during the probe moves: back at the start, not centred'
        return out
    Jm = np.column_stack([(px - p0) / step, (py - px) / step])  # pixels per metre of x and y
    if abs(np.linalg.det(Jm)) < 1e3:
        go(target)
        out['note'] = 'probe moves did not move the brick in the picture: not centred'
        return out
    cur, p = target + [step, step, 0], py
    for r in range(rounds):
        e = ref - p
        if np.linalg.norm(e) < tol_px:
            break
        d = np.linalg.solve(Jm, e)
        d *= min(1.0, 0.02 / max(np.linalg.norm(d), 1e-9))
        new = cur + [d[0], d[1], 0]
        off = new[:2] - target[:2]
        if np.linalg.norm(off) > max_shift:
            new[:2] = target[:2] + off * max_shift / np.linalg.norm(off)
        p_new = go(new)
        out['rounds'], cur = r + 1, new
        if p_new is None:
            out['note'] = 'brick lost while centring'
            break
        p = p_new
        say(f'    centring round {r + 1}: {np.linalg.norm(ref - p):.0f} px off')
    out['shift'] = (cur[:2] - target[:2]).round(4).tolist()
    out['err_px_after'] = float(np.linalg.norm(ref - p))
    out['ticks'] = ticks
    out['J'] = Jm.round(0).tolist()
    return out


def path_low_point(ik, a_ticks, b_ticks, xy, radius=0.04, n=40):
    """Lowest gripper-frame height (m) on the joint-space line a -> b while within `radius` of xy (None: never)."""
    low = None
    for s in np.linspace(0, 1, n):
        pos, _ = ik.pose(a_ticks + s * (np.asarray(b_ticks) - a_ticks))
        if np.hypot(*(pos[:2] - xy)) < radius:
            low = pos[2] if low is None else min(low, pos[2])
    return low


def color_intrinsics(pipe, width=None, height=None):
    """K of the running colour stream, or of another mode of the same camera (no second stream is opened)."""
    import pyrealsense2 as rs
    prof = pipe.get_active_profile()
    if width is None:
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        return np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.]])
    for s in prof.get_device().query_sensors():
        for p in s.get_stream_profiles():
            if p.stream_type() == rs.stream.color:
                v = p.as_video_stream_profile()
                if (v.width(), v.height()) == (width, height):
                    i = v.get_intrinsics()
                    return np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.]])
    raise RuntimeError(f'the top camera has no {width}x{height} colour mode')


def top_view_for(pipe, path=HOMOGRAPHY):
    """path: the homography file, or a dict (e.g. from refit_homography)."""
    return TopView(color_intrinsics(pipe), color_intrinsics(pipe, 640, 480), path)


FITTED = Path.home() / 'ik_teacher'  # the IK-teacher session's map, fitted to the operators' 78 grasps


def fitted_view(old_view, folder=FITTED, plane=0.6 * BRICK_HEIGHT):
    """The map fitted to the recorded grasps (ik_teacher_lib.FittedTopView: 1280x720 pixel -> grasp xy in today's FK,
    camera drift taken out per picture; 6 mm median against those grasps, the 09:46 homography 53 mm). project()
    for the web view puts 3-D points onto its plane (the blob centres, about 0.6 brick heights up) through the camera
    centre that the 09:46 homography gives (a few cm off do not matter 60 cm away)."""
    import sys
    sys.path.insert(0, str(folder))
    from ik_teacher_lib import FittedTopView  # noqa: E402
    view = FittedTopView(folder / 'ik_teacher_calib.json', folder / 'ref_top.jpg')
    C = old_view.C

    def project(xyz):
        x, y, z = (float(v) for v in xyz)
        if C is not None:
            f = (C[2] - plane) / (C[2] - z)
            x, y = C[0] + (x - C[0]) * f, C[1] + (y - C[1]) * f
        return view.map.px(np.array([x, y]))

    view.project = project
    return view


def draw(rgb, view, bricks, td, plan=None):
    """The camera picture and the table view side by side, the bricks boxed (the chosen one green), the start cross."""
    td = cv2.cvtColor(td, cv2.COLOR_RGB2BGR)
    for i, b in enumerate(bricks):
        cv2.drawContours(td, [np.int32(b['box'])], -1, (0, 255, 0) if i == 0 else (0, 0, 255), 2)
        u, v = view.to_px(b['xy'])
        cv2.circle(td, (int(u), int(v)), 3, (0, 255, 0) if i == 0 else (0, 0, 255), -1)
    if plan is not None:
        u, v = view.to_px(plan['target'][:2])
        cv2.drawMarker(td, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    for x in (0.2, 0.3, 0.4):  # 10 cm grid
        u = int(view.to_px((x, 0))[0])
        cv2.line(td, (u, 0), (u, view.size - 1), (90, 90, 90), 1)
        cv2.putText(td, f'x {x:.1f}', (u + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    v0 = int(view.to_px((0, 0))[1])
    cv2.line(td, (0, v0), (view.size - 1, v0), (90, 90, 90), 1)
    cam = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cam = cv2.resize(cam, (int(cam.shape[1] * view.size / cam.shape[0]), view.size))
    return np.hstack([cam, td])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path.home() / f'so101-data/grasp_tests/{datetime.now():%Y-%m-%d}')
    p.add_argument('--homography', type=Path, default=HOMOGRAPHY)
    a = p.parse_args()
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(TOP_SERIAL)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
    pipe.start(cfg)
    try:
        for _ in range(30):  # auto exposure
            frame = pipe.wait_for_frames(3000)
        rgb = np.asanyarray(frame.get_color_frame().get_data()).copy()
        view = top_view_for(pipe, a.homography)
    finally:
        pipe.stop()
    bricks, td, _ = find_bricks(rgb, view)
    print(f'camera centre {np.round(view.C, 3) if view.C is not None else "unknown (no height correction)"}')
    print('\n'.join(describe(b) for b in bricks) or 'no brick found')
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f'detect_{datetime.now():%H%M%S}.jpg'
    cv2.imwrite(str(path), draw(rgb, view, bricks, td))
    print(f'picture: {path}')


if __name__ == '__main__':
    main()
