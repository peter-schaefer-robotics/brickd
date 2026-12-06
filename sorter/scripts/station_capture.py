#!/usr/bin/env python3
"""Station pictures for the defect models (PatchCore and the YOLO11n-cls classifier), taken by the arm on its own.

    ~/station_capture --label good                    # dry run: cameras, bricks found, every plan with heights; no motion
    ~/station_capture --label good --go               # one Enter at the start, then every brick without questions
    ~/station_capture --label cross --go --max-bricks 1 --speed 0.5   # first run: one brick at half speed
    ~/station_capture --review cross                  # web page: tick the pictures in which the mark can be seen
    python station_capture.py --offline <still>_color.png --offline-side <folder> --label good --go   # no hardware

Lay several bricks of ONE class upright (studs up) where the arm grasps well (x 21-36 cm from the base, |y| up to
9 cm: the operators' grasp area, IK_TEACHER.md), about 5 cm apart. The arm then works through them by itself:
1. Survey pose (turned away and high: the top camera sees the table). The bricks are found by colour and size
   (ik_start.find_bricks) on the map fitted to the operators' grasps (ik_teacher_lib.FittedTopView: 6 mm, the camera's
   drift taken out per picture). Bricks in or at a plate, outside the grasp area or too close to another blob are
   left alone; so are bricks already captured in this run and spots missed twice.
2. The IK teacher's scripted grasp, centred (ik_teacher_collect.Teacher.plan: jaw offset, grasp height and IK seeds
   fitted to the operators' grasps; contact stop in the descent). Out of the survey pose through LOAD, high above the
   brick, down. At the bottom it holds still, closes fully, waits until the jaws stop and only then lifts. It holds a
   brick only if the jaws then read 6-25 (a 2x2 ~17, a 1x2 ~9.5; open 30-40, empty ~2).
3. Gripper goal just under its reading (the servo does not push at full force for half a minute), up, through LOAD to
   the station pose of the recordings (station_shots.py: episode 65's hold), sag corrected by the measured pose.
4. The wrist turns through --rolls at each of --tilts (degrees added to the wrist flex), at most --roll-speed; at every
   pose it stands still --settle s, then the side D415 (1280x720) and the hand camera (640x480, a frame read after the
   stop) take a picture. If the gripper reading changed during the sweep the brick turned in the jaws: its pictures
   are kept as raw frames but get no crops (ok: false).
5. Back through LOAD to the --plate plate, the brick dropped low at a random spot inside it, up, survey again.
It ends when no usable brick is left, after --max-bricks, or after the brick in hand once the file
<out>/STOP exists (touch ~/so101-data/station_capture/STOP; the run deletes it then). While STOP exists no new run
starts: another session can pause station capture that way. A miss: look again (at most two tries per spot). Three
failures in a row, the floor guard or Ctrl+C: up, through LOAD back to the rest pose, torque off only there; a dropped
ssh connection (SIGHUP) or SIGTERM parks the same way.

Files under --out (default ~/so101-data/station_capture), real photos: they stay on the robot laptop and out of git.
- raw/<label>/<stem>_side.png, <stem>_hand.png and <stem>_top.png (the top camera, RGB 1280x720, from 23:58 on), full
  frames; <stem>.json beside them (label, run, brick number,
  colour, shape, where it lay, gripper reading, tilt, roll, measured joints, time, crop box, ok);
  <stem> = <run>_b<NN>-<colour><shape>_t<tilt>_r<roll>, run = MMDD_HHMMSS of the start.
- crops/<label>/<stem>.jpg: the side picture's square crop around the brick (side_crop: the brick's colour blob in the
  region where the held brick shows, margin 1.3 as Inspector.crop, 256x256), the input of both models. Use the same
  side_crop at the demo. --review moves crops in which a defect cannot be seen to crops_hidden/<label>/.
- sheets/<label>/<run>_b<NN>.jpg: the brick's crops on one sheet; runs/<run>.log and runs/<run>.json; index.csv.
- runs/<run>_top.mp4: the top camera as a video (1280x720, 30 fps, mp4v) from the Enter at the start to the park at
  the end; runs/<run>_top.csv: one line per video frame (video_frame, cam_frame, unix_time, monotonic). Every picture's
  <stem>.json names the video and the camera frame of its top picture (top_video, top_cam_frame).

Safety as in ik_teacher_collect.py and smolvla_grasp_test.py: the runner's servo driver, safety filter and
calibration (latest_follower_arm.json), torque --torque-pct, every step clamped to --max-step-deg and the calibrated
range, the FK floor guard at --floor-cm, joint moves between the fixed poses checked for their lowest point before
they run. It starts only from the recordings' rest pose and refuses to run while another process holds the arm's
port or a camera (fuser). Studio and other scripts must not use the arm or cameras meanwhile.
"""
import argparse
import csv
import json
import os
import queue as queue_mod
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

try:  # mujoco, pyserial and pyrealsense2: on the robot laptop only ~/so101-vla-env has all three
    import mujoco  # noqa: F401
except ModuleNotFoundError:
    VLA = Path.home() / 'so101-vla-env/bin/python'
    if VLA.exists() and Path(sys.prefix).resolve() != VLA.parent.parent.resolve():
        os.execv(str(VLA), [str(VLA), *sys.argv])
    sys.exit('This needs mujoco (and on the robot pyserial, pyrealsense2): run it with ~/so101-vla-env/bin/python')

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TEACHER_DIR = Path.home() / 'ik_teacher'   # the IK teacher on the robot laptop (in the repo: next to this file)
for p in (TEACHER_DIR, HERE):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
import ik_teacher_lib as L  # noqa: E402
import ik_teacher_collect as C  # noqa: E402
import ik_start as iks  # noqa: E402

# Poses in LeRobot normalised units (m100: -100..100) in the recording calibration
SURVEY = np.array([60.0, -60.0, 40.0, 0.0, -2.1])    # smolvla_grasp_test.py: turned away and high, reached through LOAD
STATION = np.array([-50.9, 20.8, -7.4, 28.6, -5.7])  # station_shots.py: episode 65's hold (medoid of 50 station holds)
REST, LOAD = C.REST, C.LOAD                          # the recordings' rest pose; 13 cm above the table in front
TPD = L.TICKS_PER_DEG
GRIP_SHUT = 0.0          # m100: fully closed command (the jaws stop on the brick)
GRIP_RELEASE = 35.0      # m100: open to let go
HOLD_MIN, HOLD_MAX = 6.0, 25.0   # a brick is held: the jaws closed and stopped between these (open reads 30-40)
BRICK_HANG = 0.012       # m: a held brick reaches this far below the jaw tips (gripped ~8 mm over the table)
TRANSIT_MIN_Z = 0.046    # m: jaw tips on the joint moves with a brick (+ BRICK_HANG = 5.8 cm planned). The IK teacher
#                          measured the tips up to 11 mm under the plan while moving (the elbow trails at 60 % torque):
#                          then the brick's bottom still clears a standing brick (2.4 cm) by ~1 cm
SAG_ALLOWED = 0.015      # m: a joint move stops if the measured tips fall this far under its planned lowest point
HALF_LONG = {'2x2': 0.0159, '1x2': 0.0159, '2x4': 0.0318}   # m, half the long side of an upright Duplo brick
CONTACT_Z = 0.034        # m: a stalled descent counts as contact only below this (a brick's top with studs: 2.4 cm)
SAG_MAX_TICKS = 60.0     # the sag correction per joint at most (~5 deg)
GRIP_DROP = 2.0          # m100: the held reading may fall this much (the relaxed goal is 3 under it: a lost brick
#                          lets the jaws close those 3 and still reads 6-25, so held = near the reading after the lift)
SIDE_ROI = (300, 0, 1020, 640)    # x0, y0, x1, y1 in the 1280x720 side picture: where the held brick shows (the
#                                   plates and other bricks on the table lie lower, from y ~550)
SIDE_CENTRE = (680.0, 400.0)      # where the held brick's centre showed in the 21 old side pictures (px)
# Side camera hue ranges (OpenCV H 0..179) per brick colour, with the saturation and value the brick needs
SIDE_HUES = {'red': [(0, 10), (163, 179)], 'orange': [(4, 22)], 'yellow': [(18, 35)], 'green': [(35, 90)],
             'blue': [(88, 130)], 'purple': [(125, 163)]}
DROP_MAX_R, DROP_MAX_TILT = 0.40, 60.0   # m from the base, deg off vertical: no drop with the arm stretched flat
CROP_MARGIN, CROP_SIZE = 1.8, 256   # square, background kept, PatchCore 256. The margin is wider than Inspector.crop's
#                                     1.3: a jaw can hide part of the brick and dark faces miss the colour mask, so the blob is
#                                     smaller than the brick and 1.3 cut bricks off (we, 23:50: never cut off)
CROP_MIN_SIDE = 400                 # px in the 1280x720 side picture: a whole brick fits even if its blob is small


def stem_of(run, idx, colour, shape, tilt, roll):
    return f'{run}_b{idx:02d}-{colour}{shape}_t{int(round(tilt)):+d}_r{int(round(roll)):+04d}'


# ---------------------------------------------------------------------------------------------------------------
# The side picture's crop (also for the demo: import station_capture; side_crop(bgr, colour))
# ---------------------------------------------------------------------------------------------------------------
def brick_mask(bgr, colour=None, roi=SIDE_ROI, min_area=2500, centre=SIDE_CENTRE):
    """The held brick in the side picture: (mask in picture coordinates, bounding box x0, y0, x1, y1, how), how =
    'colour' (a blob of the brick's colour) | 'saturated' (any saturated blob) | None (nothing). The blob is chosen by
    area and nearness to where the held brick shows (a same-coloured brick on the table must not win), and pieces of
    the same colour next to it are added (the jaws can cut the brick in two)."""
    x0, y0, x1, y1 = roi
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = (s >= 100) & (v >= 50)
    masks = []
    if colour in SIDE_HUES:
        m = np.zeros(h.shape, bool)
        for lo, hi in SIDE_HUES[colour]:
            m |= (h >= lo) & (h <= hi)
        masks.append(('colour', m & sat))
    masks.append(('saturated', sat))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for how, m in masks:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        cands = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]
        if not cands:
            continue
        d = lambda j: np.hypot(cen[j][0] + x0 - centre[0], cen[j][1] + y0 - centre[1])
        i = max(cands, key=lambda j: st[j, cv2.CC_STAT_AREA] / (1.0 + (d(j) / 250.0) ** 2))
        box = np.array([st[i, 0], st[i, 1], st[i, 0] + st[i, 2], st[i, 1] + st[i, 3]], float)
        keep = [i]
        for j in range(1, n):  # pieces cut off by a jaw: same mask, at least a fifth of the blob (the gripper's thin red
            if j != i and st[j, cv2.CC_STAT_AREA] >= 0.2 * st[i, cv2.CC_STAT_AREA]:  # cables are less), within 60 px
                bj = np.array([st[j, 0], st[j, 1], st[j, 0] + st[j, 2], st[j, 1] + st[j, 3]], float)
                if bj[0] < box[2] + 60 and bj[2] > box[0] - 60 and bj[1] < box[3] + 60 and bj[3] > box[1] - 60:
                    keep.append(j)
        for j in keep:
            box = np.r_[np.minimum(box[:2], [st[j, 0], st[j, 1]]),
                        np.maximum(box[2:], [st[j, 0] + st[j, 2], st[j, 1] + st[j, 3]])]
        full = np.zeros(bgr.shape[:2], bool)
        full[y0:y1, x0:x1] = np.isin(lab, keep)
        return full, (int(box[0]) + x0, int(box[1]) + y0, int(box[2]) + x0, int(box[3]) + y0), how
    return None, None, None


def mask_iou(a, b):
    if a is None or b is None:
        return 0.0
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def side_crop(bgr, colour=None, roi=SIDE_ROI, margin=CROP_MARGIN, size=CROP_SIZE, min_area=2500):
    """Square crop around the held brick in the side picture (BGR 1280x720): its blob (brick_mask: the brick's colour,
    else any saturated colour, inside roi), squared with `margin` as Inspector.crop does, resized to size x size.
    Returns (crop BGR, (x0, y0, side) in the picture, how: 'colour' | 'saturated' | 'roi')."""
    x0, y0, x1, y1 = roi
    H, W = bgr.shape[:2]
    _, box, how = brick_mask(bgr, colour, roi, min_area)
    if box is None:
        how, box = 'roi', (x0, y0, x1, y1)
    side = int(min(max(max(box[2] - box[0], box[3] - box[1]) * (margin if how != 'roi' else 1.0), CROP_MIN_SIDE), H, W))
    cx0 = int(np.clip((box[0] + box[2]) / 2 - side / 2, 0, W - side))
    cy0 = int(np.clip((box[1] + box[3]) / 2 - side / 2, 0, H - side))
    crop = cv2.resize(bgr[cy0:cy0 + side, cx0:cx0 + side], (size, size), interpolation=cv2.INTER_AREA)
    return crop, (cx0, cy0, side), how


def contact_sheet(tiles, cols=9, tile=128):
    """tiles: [(BGR image, caption)] -> one picture."""
    if not tiles:
        return None
    rows = []
    for r in range(0, len(tiles), cols):
        row = []
        for img, cap in tiles[r:r + cols]:
            t = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_AREA)
            cv2.putText(t, cap, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            row.append(t)
        row += [np.zeros((tile, tile, 3), np.uint8)] * (cols - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


# ---------------------------------------------------------------------------------------------------------------
# Hardware and its stand-ins
# ---------------------------------------------------------------------------------------------------------------
class RealSense:
    """One D415 colour stream. A frame timeout (the top camera stopped once at 21:45): wait again, then restart the
    stream once, before giving up (smolvla_grasp_test.Cameras.top_frame)."""

    def __init__(self, serial, fmt, name):
        import pyrealsense2 as rs
        self.name, self.pipe, self.cfg = name, rs.pipeline(), rs.config()
        self.cfg.enable_device(serial)
        self.cfg.enable_stream(rs.stream.color, 1280, 720, getattr(rs.format, fmt), 30)
        self.pipe.start(self.cfg)

    def frame(self):
        """A frame from after this call: RealSense hands out its latest frame set first, the second one is new."""
        for attempt in range(3):
            try:
                self.pipe.wait_for_frames(3000)
                return np.asanyarray(self.pipe.wait_for_frames(3000).get_color_frame().get_data()).copy()
            except RuntimeError as ex:
                print(f'  ({self.name} camera: {ex}; {"restarting its stream" if attempt == 1 else "waiting again"})', flush=True)
                if attempt == 1:
                    try:
                        self.pipe.stop()
                    except RuntimeError:
                        pass
                    time.sleep(1.0)
                    self.pipe.start(self.cfg)
        raise RuntimeError(f'the {self.name} camera gives no picture (waited twice, restarted once): check its cable')

    def close(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass


class TopStream:
    """The top D415 read all the time in a thread, so that it can be recorded as a video (we, 6.12. 00:40: video
    of the top camera). frame() waits for the second frame that arrives after the call, as RealSense.frame did.
    start(path) writes every frame to <path> (mp4v: this OpenCV has no H.264; ~4 ms per 1280x720 frame) and one line per
    frame to <path>.csv (video frame, camera frame number, unix time, monotonic time). Encoding runs in its own thread
    behind a queue, so it never delays frame(); a full queue drops video frames (counted), never camera frames."""

    def __init__(self, cam, fps=30):
        self.cam, self.fps = cam, fps
        self.cond = threading.Condition()
        self.latest, self.n, self.last_n, self.error, self.running = None, 0, 0, None, True
        self.queue = self.writer = self.vw = self.csvf = self.path = None
        self.written = self.dropped = 0
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        fails = 0
        while self.running:
            try:
                img = np.asanyarray(self.cam.pipe.wait_for_frames(3000).get_color_frame().get_data()).copy()
                fails = 0
            except RuntimeError as ex:
                fails += 1
                print(f'  (top camera: {ex}; {"restarting its stream" if fails == 2 else "waiting again"})', flush=True)
                if fails == 2:
                    try:
                        self.cam.pipe.stop()
                    except RuntimeError:
                        pass
                    time.sleep(1.0)
                    try:
                        self.cam.pipe.start(self.cam.cfg)
                    except RuntimeError:
                        pass
                elif fails >= 3:
                    with self.cond:
                        self.error = 'the top camera gives no picture (waited twice, restarted once): check its cable'
                        self.cond.notify_all()
                    return
                continue
            stamp = (time.time(), time.monotonic())
            with self.cond:
                self.n += 1
                self.latest = img
                q = self.queue
                self.cond.notify_all()
            if q is not None:
                try:
                    q.put_nowait((self.n, stamp, img))
                except queue_mod.Full:
                    self.dropped += 1

    def frame(self, timeout=12.0):
        with self.cond:
            n0 = self.n
            ok = self.cond.wait_for(lambda: self.n >= n0 + 2 or self.error, timeout)
            if self.error:
                raise RuntimeError(self.error)
            if not ok:
                raise RuntimeError('the top camera gives no picture')
            self.last_n = self.n
            return self.latest.copy()

    def start(self, path):
        """Record from now on into path (an .mp4); returns False if the writer does not open."""
        self.stop()
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (1280, 720))
        if not vw.isOpened():
            return False
        self.vw, self.path, self.written, self.dropped = vw, Path(path), 0, 0
        self.csvf = open(self.path.with_suffix('.csv'), 'w')
        self.csvf.write('video_frame,cam_frame,unix_time,monotonic\n')
        q = queue_mod.Queue(maxsize=120)  # ~4 s at 30 fps, ~330 MB at most
        self.writer = threading.Thread(target=self._write, args=(q,), daemon=True)
        self.writer.start()
        with self.cond:
            self.queue = q
        return True

    def _write(self, q):
        while True:
            item = q.get()
            if item is None:
                return
            n, (tu, tm), img = item
            self.vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            self.csvf.write(f'{self.written},{n},{tu:.3f},{tm:.3f}\n')
            self.written += 1

    def stop(self):
        """Stop recording; returns (path, frames written, frames dropped) or None if nothing was recorded."""
        with self.cond:
            q, self.queue = self.queue, None
        if q is None:
            return None
        q.put(None)
        self.writer.join(timeout=60)
        self.vw.release()
        self.csvf.close()
        return self.path, self.written, self.dropped

    def close(self):
        self.stop()
        self.running = False
        self.thread.join(timeout=4.0)


class Cameras:
    """Top D415 (RGB, for finding the bricks), side D415 (BGR, the station) and the hand camera (BGR, MJPG 640x480).
    The hand camera is read all the time in a thread; hand() waits for a frame read after it was called (reading it
    on demand returned what the V4L2 queue had kept: station_shots.py's hand frame at -140 deg was an old one).
    The top camera too (TopStream), for its video: start_video(path) / stop_video()."""

    def __init__(self):
        self.top_cam = RealSense(L.TOP_SERIAL, 'rgb8', 'top')
        self.side_cam = RealSense(L.SIDE_SERIAL, 'bgr8', 'side')
        self.cap = cv2.VideoCapture(L.find_hand_video(), cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError('the hand camera does not open')
        self.latest, self.cond, self.running = (None, 0.0), threading.Condition(), True
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        for _ in range(10):  # auto exposure settles
            self.top_cam.frame()
            self.side_cam.frame()
        self.hand()
        self.top_stream = TopStream(self.top_cam)  # from here on only this thread reads the top camera

    def _read(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.latest = (frame, time.monotonic())
                self.cond.notify_all()

    def top(self):
        return self.top_stream.frame()

    def top_frame_no(self):
        """The camera frame number of the last top() picture (the cam_frame column of the video's .csv)."""
        return self.top_stream.last_n

    def start_video(self, path):
        return self.top_stream.start(path)

    def stop_video(self):
        return self.top_stream.stop()

    def side(self):
        return self.side_cam.frame()

    def hand(self):
        t0 = time.monotonic()
        with self.cond:
            fresh = self.cond.wait_for(lambda: self.latest[1] > t0, timeout=1.5)
            frame = self.latest[0]
        if not fresh or frame is None:
            raise RuntimeError('the hand camera gives no picture')
        return frame.copy()

    def close(self):
        self.running = False
        self.reader.join(timeout=1.0)
        self.top_stream.close()
        self.top_cam.close()
        self.side_cam.close()
        self.cap.release()


class StillCameras:
    """--offline: a top still, and the side and hand pictures of an earlier station run instead of cameras: the one
    whose roll (_r<deg>_ in its name) is nearest to the roll the arm stands at (roll_now, set by run())."""

    def __init__(self, top_path, side_dir=None):
        self.top_rgb = cv2.cvtColor(cv2.imread(str(top_path)), cv2.COLOR_BGR2RGB)
        sides = sorted(Path(side_dir).glob('*_side.png')) if side_dir else []
        self.pairs = [(s, s.with_name(s.name.replace('_side.png', '_hand.png'))) for s in sides]
        self.rolls = [float(m.group(1)) if (m := re.search(r'_r([+-]?\d+)_side', s.name)) else 0.0 for s in sides]
        self.k, self.roll_now = 0, None

    def top(self):
        return self.top_rgb.copy()

    def top_frame_no(self):  # no top video offline
        return None

    def start_video(self, path):
        return False

    def stop_video(self):
        return None

    def side(self):
        if not self.pairs:
            img = np.full((720, 1280, 3), 128, np.uint8)
            cv2.rectangle(img, (560, 300), (720, 460), (0, 110, 230), -1)  # an orange square where the brick would be
            return img
        if self.roll_now is not None:
            r = self.roll_now()
            self.k = 1 + min(range(len(self.pairs)), key=lambda i: abs(self.rolls[i] - r))
        else:
            self.k += 1
        return cv2.imread(str(self.pairs[(self.k - 1) % len(self.pairs)][0]))

    def hand(self):
        if not self.pairs:
            return np.full((480, 640, 3), 128, np.uint8)
        img = cv2.imread(str(self.pairs[(self.k - 1) % len(self.pairs)][1]))
        return img if img is not None else np.full((480, 640, 3), 128, np.uint8)

    def close(self):
        pass


class FakeS4:
    """--offline with --grasp s4: a stand-in for the policy: straight down 1 cm per prediction (IK), then close."""

    def __init__(self, kin):
        self.kin, self.ik = kin, iks.IK(kin)

    def chunk(self, top, hand, state, prompt):
        t = self.kin.m100_to_ticks(state)
        p, R = self.kin.fk(t)
        closing = state[5] < 22.0 or p[2] < 0.012
        if not hasattr(self, 'xy'):
            self.xy = p[:2].copy()
        z = min(p[2] + 0.02, 0.07) if closing else max(p[2] - 0.012, 0.008)  # down, close, then lift as s4 does
        q, _ = self.ik.solve(np.r_[self.xy, z], R[:, 2], t)
        m = self.kin.ticks_to_m100(q)
        m[5] = 10.0 if closing else state[5]
        return np.array([state + (m - state) * (i + 1) / 20 for i in range(20)], np.float32)


def devices_in_use():
    """Other processes holding the arm's serial ports or a camera (fuser), as 'device: pid (command)' lines."""
    devs = sorted(str(p) for pat in ('ttyACM*', 'video*') for p in Path('/dev').glob(pat))
    if not devs:
        return []
    try:
        out = subprocess.run(['fuser', *devs], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ['(fuser not available: check by hand)']
    lines, me = [], os.getpid()
    for line in (out.stdout + '\n' + out.stderr).splitlines():
        if ':' not in line:
            continue
        dev, pids = line.split(':', 1)
        pids = [p.rstrip('mcerf') for p in pids.split() if p.rstrip('mcerf').isdigit() and int(p.rstrip('mcerf')) != me]
        for p in pids:
            try:
                cmd = Path(f'/proc/{p}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')[:120]
            except OSError:
                cmd = '?'
            lines.append(f'{dev.strip()}: {p} ({cmd.strip()})')
    return lines


# ---------------------------------------------------------------------------------------------------------------
# Seeing
# ---------------------------------------------------------------------------------------------------------------
class TopView(L.FittedTopView):
    """The fitted map; if the drift measurement fails (few features, a hand in the picture) the last good correction
    is kept, at most `fallbacks` pictures in a row."""

    def __init__(self, *args, fallbacks=3, **kw):
        super().__init__(*args, **kw)
        self.good, self.fallbacks, self.in_row, self.note = False, fallbacks, 0, ''

    def update(self, rgb):
        try:
            super().update(rgb)
            self.good, self.in_row, self.note = True, 0, ''
        except RuntimeError as ex:
            if not self.good or self.in_row >= self.fallbacks:
                raise
            self.in_row += 1
            self.note = f'drift check failed ({ex}): the last correction is used'


def plates_in(top_rgb, view):
    """The plates (ik_teacher_lib.find_plates) as table polygons in m: [{colour, xy (centre), poly}]."""
    out = []
    for pl in L.find_plates(cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR))[0]:
        poly = view.map.xy(pl['hull'].reshape(-1, 2).astype(np.float64)).astype(np.float32)
        out.append(dict(colour=pl['colour'], xy=poly.mean(0), poly=poly))
    return out


def inside(poly, xy):
    """Signed distance (m) of xy into the polygon (negative outside)."""
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(xy[0]), float(xy[1])), True)


def detect(top_rgb, view, hull, a, done, misses, seg=None):
    """Bricks on the table with why they are left alone (None = usable), and the plates. With seg (SegBricks) the
    model's bricks come first; colour blobs it does not cover (a yellow brick: not one of its classes) are added."""
    found, td, mask = iks.find_bricks(top_rgb, view, iks.BRICK_HEIGHT)  # also measures the camera's drift (view)
    if seg is not None:
        sb, union = seg_found(seg, top_rgb, view, td)
        mask = mask.copy()
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            cm = np.zeros_like(mask)
            cv2.drawContours(cm, [c], -1, 1, -1)
            if (cm & union).sum() > 0.3 * max(cm.sum(), 1):
                mask[cm > 0] = 0  # the model has this blob's bricks (one by one, also when they touch)
        found = [b for b in found if mask[min(int(round(b['px'][1])), mask.shape[0] - 1),
                                          min(int(round(b['px'][0])), mask.shape[1] - 1)]] + sb
    for b in found:  # find_bricks calls everything over 47.7 mm long a 2x4, but the oblique view makes a 2x2 read 43-51
        L_, W_ = b['size_mm']  # mm (aspect 1.0-1.55) and a 2x4 59-75 mm (aspect 1.55-2.5): length and aspect together
        long_ = (L_ >= 55 and L_ / max(W_, 1) >= 1.3) or L_ / max(W_, 1) >= 1.7
        narrow = W_ < 0.75 * iks.DUPLO_MM or b['area_mm2'] < 1080  # a 1x2 reads ~960 mm2 seen, a 2x2 1170-1400
        b['shape'] = '1x2' if narrow else ('2x4' if long_ else '2x2')
    plates = plates_in(top_rgb, view)
    for b in found:  # half the long side, m: nominal Duplo sizes (the oblique view adds the side faces: a 2x2 reads
        b['r'] = HALF_LONG.get(b['shape'], max(b['size_mm']) / 2000.0)  # 43-47 mm instead of 32)
    found += merged_blobs(td, mask, view, found, plates)
    for b in found:
        xy, why = b['xy'], None
        if b.get('merged'):
            why = f"touching bricks, seen as one blob {b['size_mm'][0]} mm long: lay them ~5 cm apart"
        elif any(inside(pl['poly'], xy) > -0.02 for pl in plates):
            why = 'in or at a plate'
        elif inside(hull, xy) < 0.005 - a.area_margin_cm / 100:
            why = 'outside the grasp area (x 21-36 cm, |y| < 9 cm)'
        elif any(np.linalg.norm(xy - d) < 0.03 for d in done):
            why = 'captured already in this run'
        elif sum(np.linalg.norm(xy - m) < 0.03 for m in misses) >= a.tries:  # a miss can push the brick a little
            why = f'missed {a.tries} times here'
        else:
            gaps = [np.linalg.norm(xy - o['xy']) - b['r'] - o['r'] for o in found if o is not b]
            b['gap'] = min(gaps) if gaps else 1.0  # m, edge to edge: free bricks are taken first, touching ones last
            if gaps and min(gaps) < a.min_gap_cm / 100:
                why = f'another brick {max(min(gaps), 0) * 100:.1f} cm away (edges)'
        b['why'] = why
    return found, plates


def merged_blobs(td, mask, view, found, plates):
    """The brick-coloured blobs find_bricks drops because they are too big or not box-shaped: bricks touching each
    other (00:56 on the arm: a blue and a green 2x2 side by side read as one blob 103 mm long, over its 95 mm, and a red
    and an orange 2x2 merged in some frames only, so a brick seen at the survey was gone 2 s later, both without a
    word). Not taken; listed with the reason, and the gap test keeps their neighbours waiting too."""
    px_mm = view.s * 1000
    hsv = cv2.cvtColor(td, cv2.COLOR_RGB2HSV)
    known = [np.asarray(b['px']) for b in found]
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c) * px_mm ** 2
        rect = cv2.minAreaRect(c)
        (cu, cv_), (w, h), _ = rect
        L, W = max(w, h) * px_mm, min(w, h) * px_mm
        # bigger than one brick, smaller than a plate (~15000 mm2 and more); thin rims and slivers are not bricks
        if not 1000 <= area <= 9000 or L > 200 or area / max(L * W, 1) < 0.4:
            continue
        if any(np.hypot(*(k - (cu, cv_))) < 3 for k in known):
            continue  # find_bricks kept it
        seen = view.to_xy(cu, cv_)
        xy = view.lift(seen, 0.6 * iks.BRICK_HEIGHT)
        if any(inside(pl['poly'], xy) > -0.02 for pl in plates):
            continue
        inside_px = np.zeros_like(mask)
        cv2.drawContours(inside_px, [c], -1, 1, -1)
        hues = hsv[..., 0][inside_px > 0]
        names = [name for lo, hi, name in iks.HUES if np.mean((hues >= lo) & (hues < hi)) >= 0.15]
        out.append(dict(xy=xy, seen_xy=seen, yaw=0.0, size_mm=(int(round(L)), int(round(W))), area_mm2=int(round(area)),
                        colour='+'.join(names) or 'several', shape='bricks', px=(float(cu), float(cv_)),
                        box=cv2.boxPoints(rect), r=L / 2000.0, merged=True))
    return out


SEG_WEIGHTS = Path(os.environ.get('SO101_BRICK_SEG') or Path.home() / '.cache/so101-yoloe/brick-seg-real/best.pt')


class SegBricks:
    """Our YOLO11n-seg fine-tuned on real top frames (HF IntelHack/so101-brick-seg-real: bricks 158/162, F1 0.97 on
    held-out real frames; the chain page's detector, src/chain/perception.py). One mask per brick, so touching bricks
    stay apart (we, 01:05: "use our better model for detection"). OpenVINO CPU if best_openvino_model/ lies next
    to the weights, else PyTorch CPU (the iGPU belongs to s4)."""

    def __init__(self, weights=SEG_WEIGHTS, conf=0.15):
        from ultralytics import YOLO
        ov = Path(weights).with_name('best_openvino_model')
        src = ov if ov.is_dir() else Path(weights)
        self.model = YOLO(str(src), task='segment')
        self.device = 'cpu'  # OpenVINO or PyTorch by the weights' format
        self.conf, self.what = conf, f'{src} ({self.device})'

    def bricks(self, rgb):
        """[(colour class, confidence, mask)] of the bricks in a raw RGB top picture, masks at the picture's size."""
        r = self.model.predict(rgb[:, :, ::-1], conf=self.conf, imgsz=640, agnostic_nms=True, device=self.device,
                               verbose=False, retina_masks=True)[0]
        out = []
        if r.masks is None:
            return out
        for c, cf, mk in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.masks.data.cpu().numpy() > 0.5):
            kind, _, colour = self.model.names[int(c)].partition(':')
            if kind != 'brick' or mk.sum() < 30:
                continue
            if any((m & mk).sum() > 0.3 * min(m.sum(), mk.sum()) for _, _, m in out):
                continue  # the same brick twice (halves of a 2x4)
            out.append((colour, float(cf), mk))
        return out


def seg_found(seg, rgb, view, td):
    """find_bricks' brick entries from the model's masks, measured the same way in the same table view (the drift
    measured on this picture by find_bricks). Colour from the mask's saturated pixels by find_bricks' hue ranges (the
    names side_crop knows), the model's class only if too few. Returns (bricks, union of their table-view masks)."""
    hsv = cv2.cvtColor(td, cv2.COLOR_RGB2HSV)
    px_mm = view.s * 1000
    out, union = [], np.zeros(td.shape[:2], np.uint8)
    for cls_colour, cf, mk in seg.bricks(rgb):
        m = (view.warp(mk.astype(np.uint8) * 255) > 127).astype(np.uint8)
        cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        area = cv2.contourArea(c) * px_mm ** 2
        rect = cv2.minAreaRect(c)
        (cu, cv_), (w, h), _ = rect
        L, W = max(w, h) * px_mm, min(w, h) * px_mm
        seen = view.to_xy(cu, cv_)
        if seen[0] < iks.NEAR_BASE or not 250 <= area <= 4200 or L > 95:
            continue  # near the base (the arm, cables) or not one brick's size
        union |= m
        box = cv2.boxPoints(rect)
        e1, e2 = box[1] - box[0], box[2] - box[1]
        e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        sel = (m > 0) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 60)
        colour = cls_colour.replace('cyan', 'blue')
        if sel.sum() >= 20:
            hue = float(np.median(hsv[..., 0][sel]))
            colour = next(name for lo, hi, name in iks.HUES if lo <= hue < hi)
        out.append(dict(xy=view.lift(seen, 0.6 * iks.BRICK_HEIGHT), seen_xy=seen, yaw=float(np.arctan2(e[1], -e[0])),
                        size_mm=(int(round(L)), int(round(W))), area_mm2=int(round(area)), colour=colour,
                        shape='2x4' if L > 1.5 * iks.DUPLO_MM else '2x2', px=(float(cu), float(cv_)), box=box,
                        conf=round(cf, 2), by='model'))
    return out, union


def describe(b):
    return (f"{b['colour']} {b['shape']} at x {b['xy'][0] * 100:.1f}, y {b['xy'][1] * 100:.1f} cm "
            f"({b['size_mm'][0]}x{b['size_mm'][1]} mm seen)")


# ---------------------------------------------------------------------------------------------------------------
# Moving
# ---------------------------------------------------------------------------------------------------------------
class Mover:
    def __init__(self, arm, kin, teacher, a, say):
        self.arm, self.kin, self.t, self.a, self.say = arm, kin, teacher, a, say

    def grip_ticks(self, m100):
        return float(self.kin.m100_to_ticks(np.r_[np.zeros(5), m100])[5])

    def pose(self, body_m100, grip_ticks=None):
        g = self.arm.cmd[5] if grip_ticks is None else grip_ticks
        return np.append(self.kin.m100_to_ticks(np.r_[body_m100, 0])[:5], g)

    def path_min_z(self, a_ticks, b_ticks, n=41):
        return min(self.kin.fk(a_ticks + s * (np.asarray(b_ticks) - a_ticks))[0][2] for s in np.linspace(0, 1, n))

    def joint_move(self, target, seconds, min_z, what, max_step_deg=None):
        """A min-jerk joint-space move from the last command (as C.Arm.move), refused if its lowest point (jaw tips,
        forward kinematics) is under min_z. While it runs, the measured joints are read every 4th step: it stops (an
        error: the run parks) if the measured tips fall SAG_ALLOWED under the plan's lowest point."""
        target = np.asarray(target, float)
        z = self.path_min_z(self.arm.cmd, target)
        if z < min_z:  # only noted (we: no limits that keep it from working)
            self.say(f'  (note: {what} goes down to {z * 100:.1f} cm, under {min_z * 100:.1f})')
        # the arm trails its commands (on the arm at 23:12 the tips were still 2.7 cm under the end of the rise when
        # the next move began): wait for it, and measure the sag from where it really starts
        z_start = self.kin.fk(self.catch_up())[0][2]
        # stop only when the measured tips fall under this move's own limit (with a brick 5.8 cm) or SAG_ALLOWED under
        # its plan, whichever is lower: at 23:44 the arm, holding a brick, sagged to 9.3 cm on the long turn to the
        # station (planned 11.8), far above anything on the table, and 1.5 cm under the plan stopped it
        floor = -1.0  # no measured-sag stop any more (the driver's floor guard stays)
        start, n = self.arm.cmd.copy(), max(2, int(seconds / self.a.speed * C.FPS))
        for i, s in enumerate(L.min_jerk(n)):
            t0 = time.monotonic()
            self.arm.send(start + (target - start) * s, max_step_deg)
            if i % 4 == 3:
                zm = self.kin.fk(self.arm.present())[0][2]
                if zm < floor:
                    raise RuntimeError(f'{what}: the jaw tips measured at {zm * 100:.1f} cm, {SAG_ALLOWED * 100:.1f} cm '
                                       f'under the planned lowest point ({z * 100:.1f}): stopped')
            self.arm.sleep(max(0.0, 1 / C.FPS - (time.monotonic() - t0)))
        for _ in range(int(0.8 * C.FPS)):  # let clamped steps catch up with the target
            if np.abs(self.arm.cmd - target).max() < 1:
                break
            self.arm.send(target, max_step_deg)
            self.arm.sleep(1 / C.FPS)

    def catch_up(self, max_s=1.2, tol_ticks=20.0):
        """Wait (at most max_s) until the measured arm joints are within tol_ticks (~1.8 deg) of the last command, or
        stop moving. Returns the measured ticks."""
        t0, prev = time.monotonic(), None
        while True:
            meas = self.arm.present()
            err = np.abs(meas[:4] - self.arm.cmd[:4]).max()
            still = prev is not None and np.abs(meas[:4] - prev[:4]).max() < 2.0
            if err <= tol_ticks or (still and time.monotonic() - t0 > 0.3) or time.monotonic() - t0 > max_s or self.a.offline:
                return meas
            prev = meas
            time.sleep(0.05)

    def hold(self, target):
        """C.Arm.hold_at (sag correction: target + (target - measured) on the four arm joints), but only once the arm
        has caught up: read 0.3 s after a move, a trailing arm looks like sag and the correction overshoots (offline
        with a sluggish arm it drove the descent into the floor guard). The correction is capped at SAG_MAX_TICKS."""
        self.catch_up()
        corr = self.arm.hold_at(np.asarray(target, float))
        corr[:4] = np.asarray(target, float)[:4] + np.clip(corr[:4] - np.asarray(target, float)[:4], -SAG_MAX_TICKS, SAG_MAX_TICKS)
        return corr

    def gripper(self):
        return float(self.kin.ticks_to_m100(self.arm.present())[5])

    def gripper_median(self, n=9):
        vals = []
        for _ in range(n):
            vals.append(self.gripper())
            self.arm.sleep(1 / C.FPS)
        return float(np.median(vals))

    def to_survey(self):
        """From LOAD (or the rest pose: through LOAD) to the survey pose."""
        if np.abs(self.kin.ticks_to_m100(self.arm.cmd)[:5] - SURVEY).max() < 3:
            return
        if np.abs(self.kin.ticks_to_m100(self.arm.cmd)[:5] - LOAD).max() > 3:
            self.joint_move(self.pose(LOAD), 3.0 if self.t.parked(self.arm) else 2.0, 0.02, 'to the loading pose')
        self.joint_move(self.pose(SURVEY), 2.0, 0.10, 'to the survey pose')

    def survey_to_load(self):
        self.joint_move(self.pose(LOAD), 2.0, 0.10, 'survey -> loading pose')

    def settle_close(self, max_s=1.5):
        """Hold the arm where it is, shut the jaws fully and wait until they stop (on the brick or empty), then a
        little longer: bricks slipped out when the policy lifted while the jaws were still closing."""
        cmd = self.arm.cmd.copy()
        cmd[5] = self.grip_ticks(GRIP_SHUT)
        self.arm.bus.write_goal_positions_ticks(cmd)
        self.arm.cmd = cmd
        t0, prev, still = time.monotonic(), None, 0
        while time.monotonic() - t0 < max_s / self.a.speed:
            self.arm.sleep(1 / C.FPS)
            g = self.gripper()
            still = still + 1 if prev is not None and abs(g - prev) < 0.5 else 0
            prev = g
            if still >= 4 and time.monotonic() - t0 > 0.4:
                break
            if self.a.offline and still >= 4:
                break
        self.arm.sleep(0.25)
        return prev

    def grasp(self, plan):
        """The plan's piece without recording: down with the contact stop (ik_teacher_collect.record_piece), at the
        bottom settle_close instead of the planned close, then the lift with the jaws shut. Returns (held, gripper,
        info)."""
        kin, arm = self.kin, self.arm
        start = plan['ticks'][0]
        corrected = self.hold(start)
        sag = np.zeros(6)
        sag[:4] = corrected[:4] - start[:4]
        z_plan = [kin.fk(t)[0][2] for t in plan['ticks']]
        stuck, info, hist, rows, t_start = None, {}, [], [], time.monotonic()
        self.trace = rows  # per tick: time, phase, planned / commanded / measured jaw-tip height (run() saves it)
        info['sag_ticks'] = sag[:4].round(1).tolist()
        lift = [k for k, ph in enumerate(plan['phase']) if ph == 'lift']
        down = [k for k, ph in enumerate(plan['phase']) if ph == 'descend']
        z_bottom = z_plan[down[-1]] if down else z_plan[0]
        # The sag correction is measured at the hover pose (on the arm at 23:37 the elbow sagged 43 ticks there, +1.25 cm
        # in the command) and the IK teacher keeps it for the whole piece; at the bottom the arm sags far less, so the
        # jaws stopped ~1 cm high (measured 1.7-1.9 cm for a planned 0.75) and closed over the brick. It fades out over
        # the descent (the command reaches the planned grasp height) and back in over the lift.
        k0, k1 = (down[0], down[-1]) if down else (0, 0)
        w_of = lambda k: 1.0 - (k - k0) / (k1 - k0) if k1 > k0 and k0 <= k <= k1 else 1.0
        z_cmd = []
        for k, (tgt, ph) in enumerate(zip(plan['ticks'], plan['phase'])):
            if ph != 'still' and ph != 'correct' and ph != 'descend':
                break
            t0 = time.monotonic()
            z_meas = kin.fk(arm.present())[0][2]
            hist.append(z_meas)
            goal = tgt + sag * w_of(k)
            # Contact: the jaw tips stopped going down (under 1 mm in 5 ticks) at least 8 mm over what was commanded 3
            # ticks before, low enough to sit on a brick. The IK teacher's test (3 mm over the plan of 4 ticks before)
            # fired at 4.6 cm on the arm at 23:12: the arm had not started down yet (it trails its commands).
            if (ph == 'descend' and stuck is None and z_meas < CONTACT_Z and len(hist) >= 6 and len(z_cmd) >= 3
                    and z_meas - z_cmd[-3] > 0.008 and hist[-6] - z_meas < 0.001):
                stuck = arm.cmd.copy()
                info['contact_stop_cm'] = round(float(z_meas) * 100, 2)
                self.say(f'    contact stop at {z_meas * 100:.1f} cm (plan {z_plan[k] * 100:.1f})')
            if stuck is not None:
                goal = np.append(stuck[:5], goal[5])
            safe, _, _ = arm.send(goal)
            z_cmd.append(float(kin.fk(safe)[0][2]))
            rows.append((round(t0 - t_start, 3), ph, round(z_plan[k] * 100, 2), round(z_cmd[-1] * 100, 2),
                         round(float(z_meas) * 100, 2)))
            arm.sleep(max(0.0, 1 / C.FPS - (time.monotonic() - t0)))
        if stuck is None and not self.a.offline:  # let the trailing arm arrive at the bottom before the jaws close
            t1, prev = time.monotonic(), None
            while time.monotonic() - t1 < 1.5:
                zm = kin.fk(arm.present())[0][2]
                if zm - z_bottom < 0.003 or (prev is not None and abs(prev - zm) < 0.0005):
                    break
                prev = zm
                time.sleep(0.05)
        info['bottom_cm'] = round(float(kin.fk(arm.present())[0][2]) * 100, 2)
        info['bottom_plan_cm'] = round(float(z_bottom) * 100, 2)
        info['jaws_stopped_at'] = self.settle_close()
        shut = self.grip_ticks(GRIP_SHUT)
        z_stuck = kin.fk(stuck)[0][2] if stuck is not None else None
        for j, k in enumerate(lift):
            t0 = time.monotonic()
            goal = plan['ticks'][k] + sag * min(1.0, (j + 1) / max(len(lift), 1))
            if stuck is not None and z_plan[k] < z_stuck - 0.001:
                goal = stuck.copy()
            goal[5] = shut
            arm.send(goal)
            arm.sleep(max(0.0, 1 / C.FPS - (time.monotonic() - t0)))
        g = self.gripper_median()
        info['gripper_after_lift'] = round(g, 1)
        return HOLD_MIN <= g <= HOLD_MAX, g, info

    def grasp_s4(self, b, pol, g, cams, n_miss=0):
        """The sort demo's grasp (~/sort-fallback, smolvla_grasp_test.py with -c s4, as it ran 22:39-22:59): IK to the
        simulation's start 5.5 cm over the brick's top, then the simulation-trained SmolVLA s4 on the hand picture, 20
        actions per prediction; it counts as closing only below 2 cm, then the jaws are shut and held still until they
        stop (grip settle); low without closing for RESCUE_S: closed by script; held but not lifted: lifted by script.
        Returns (held, gripper, info) like grasp()."""
        kin, arm, a = self.kin, self.arm, self.a
        solver = iks.IK(kin)
        g0 = g.SIM_GRIP_START
        seed = np.append(kin.m100_to_ticks(np.r_[LOAD, 0])[:5], self.grip_ticks(g0))
        b = dict(b)
        shift = np.zeros(2)
        if b['shape'] == '1x2':
            # s4's low point lies 1.1-1.4 cm towards the base from the brick (s4 check, 5.12.); a 2x2 is still between
            # the jaws, a 1.6 cm narrow 1x2 is not: start 1.2 cm further out
            shift = 0.012 * np.asarray(b['xy'], float) / np.linalg.norm(b['xy'])
        if n_miss % 2 == 1 and b['shape'] != '2x2':  # the top view hardly shows which way a 1x2 lies: turn the jaws
            b['yaw'] = float(b['yaw']) + np.pi / 2
        plan = iks.plan_start(solver, b, True, seed, (0.0, 0.0), shift, iks.BRICK_HEIGHT)
        info = {'start_target_cm': np.round(plan['target'] * 100, 1).tolist(), 'start_ik_err_mm': round(plan['err_mm'], 1),
                'shape': b['shape'], 'shift_cm': np.round(shift * 100, 1).tolist(), 'try': n_miss + 1}
        if plan['err_mm'] > 10:
            info['why'] = 'start out of reach'
            return False, float('nan'), info
        self.joint_move(np.append(kin.m100_to_ticks(np.r_[LOAD, 0])[:5], seed[5]), 1.0, 0.04, 'to the loading pose')
        self.joint_move(plan['high'], 1.2, 0.05, 'above the brick')
        self.joint_move(plan['start'], 1.0, float(plan['target'][2]) - 0.01, 'down to the start')
        self.hold(plan['start'])
        shut = self.grip_ticks(g.ss.GRIP_CLOSED)
        closed_at = z_close = settled = low_since = close_chunk = None
        rows, t_start, chunks = [], time.monotonic(), 0
        self.trace = rows
        while time.monotonic() - t_start < 10.0 / max(a.speed, 0.5):
            top = cams.top()
            hand = cv2.cvtColor(cams.hand(), cv2.COLOR_BGR2RGB)
            acts = pol.chunk(top, hand, kin.ticks_to_m100(arm.present()), g.SIM_PROMPT)
            for i, x in enumerate(acts[:g.SIM_HORIZON]):
                t0 = time.monotonic()
                tgt = kin.m100_to_ticks(x)
                if closed_at is not None:
                    tgt[5] = shut  # closed stays closed (the simulation's pipeline)
                safe, floor = kin.filter_safe_ticks(arm.cmd, tgt, a.max_step_deg)
                arm.bus.write_goal_positions_ticks(safe)
                arm.cmd = safe
                z_meas = float(kin.fk(arm.present())[0][2]) * 100
                rows.append((round(t0 - t_start, 3), chunks, round(float(x[5]), 1), round(float(kin.fk(safe)[0][2]) * 100, 2),
                             round(z_meas, 2)))
                if closed_at is None and x[5] < g.SIM_CLOSE and z_meas <= g.SIM_CLOSE_Z:
                    g_set = self.settle_close(0.8)  # hold still, shut fully, wait for the jaws, then go on
                    closed_at, z_close, settled, close_chunk = time.monotonic(), z_meas, g_set, chunks
                    self.say(f'    s4 closes at {z_meas:.1f} cm: held still, jaws stopped at {g_set:.0f}')
                if closed_at is None:  # low and not closing: close by script
                    low_since = (low_since or time.monotonic()) if z_meas <= g.RESCUE_Z else None
                    if low_since and time.monotonic() - low_since >= g.RESCUE_S:
                        g_set = self.settle_close(0.8)
                        closed_at, z_close, settled, close_chunk = time.monotonic(), z_meas, g_set, chunks
                        self.say(f'    s4 hovered low without closing: closed by script at {z_meas:.1f} cm (jaws at {g_set:.0f})')
                arm.sleep(max(0.0, 1 / C.FPS - (time.monotonic() - t0)))
            chunks += 1
            if closed_at is not None and (time.monotonic() - closed_at > 2.0 or (a.offline and chunks - close_chunk >= 3)):
                break
        gr = self.gripper_median()
        z_now = float(kin.fk(arm.present())[0][2]) * 100
        if closed_at is not None and HOLD_MIN <= gr <= HOLD_MAX and z_now <= 2.5:  # held but not lifted: lift by script
            here = kin.fk(arm.cmd)[0]
            up, _ = solver.solve(np.r_[here[:2], 0.06], solver.pose(arm.cmd)[1][:, 2], arm.cmd, vertical=0.02)
            up[5] = arm.cmd[5]
            self.joint_move(up, 0.8, z_now / 100 - 0.01, 'lift by script')
            gr = self.gripper_median()
            z_now = float(kin.fk(arm.present())[0][2]) * 100
        info.update(predictions=chunks, closed_at_cm=None if z_close is None else round(z_close, 2),
                    jaws_stopped_at=settled, gripper_after_lift=round(gr, 1), z_after_cm=round(z_now, 1))
        # held: the jaws closed and stopped on a brick. No height test: far out (x 30.6 at 00:21) s4 and the scripted lift
        # got only 2.5 cm up with the brick held at 17.8, and it was counted as a miss; rise() takes it up anyway
        return closed_at is not None and HOLD_MIN <= gr <= HOLD_MAX, gr, info

    def plate_spot(self, plate, rng, z_list=(0.08, 0.07, 0.06, 0.05)):
        """Where to drop the brick into the plate: a random spot at least 3 cm inside it (else its middle), the
        highest drop height the arm reaches there with the tool down (jaw tips), and the way down from LOAD, checked
        to stay high enough with a brick in the jaws. None if there is none."""
        poly = plate['poly']
        yaw0 = self.kin.jaw_yaw(self.kin.fk(self.kin.m100_to_ticks(np.r_[LOAD, 0]))[1])
        lo, hi = poly.min(0), poly.max(0)
        spots = [p_ for p_ in rng.uniform(lo, hi, (200, 2)) if inside(poly, p_) >= 0.03]
        # nearest to the base first (far out the arm cannot hold the tool down), some spread among the near ones
        spots = sorted(spots, key=lambda p_: np.linalg.norm(p_) + rng.uniform(0, 0.02))[:10]
        spots.append(np.asarray(plate['xy'], float))
        load = self.kin.m100_to_ticks(np.r_[LOAD, 0])
        for xy in spots:
            if np.linalg.norm(xy) > DROP_MAX_R:
                continue
            seed, _ = self.t.seed(xy)
            for yaw in (yaw0, yaw0 + np.pi / 2):
                z = q = None
                for z_ in z_list:  # the highest drop height with the tool at most DROP_MAX_TILT off vertical
                    q_, _, err = self.kin.ik(np.r_[xy, z_], yaw, seed=seed, iterations=200, vertical_weight=C.TRANSFER_W)
                    R = self.kin.fk(self.kin.rad_to_ticks(np.r_[q_, 0]))[1]
                    if err < 0.003 and np.degrees(np.arccos(np.clip(-R[2, 0], -1, 1))) <= DROP_MAX_TILT:
                        z, q = z_, q_
                        break
                if z is None:
                    continue
                try:
                    path = self.t.approach_path(np.r_[xy, z], yaw, q)
                except ValueError:
                    continue
                z_way = self.path_min_z(load, self.kin.rad5_to_ticks(path[0], 0.0))
                return dict(xy=np.asarray(xy, float), z=z, yaw=yaw, q=q, path=path, z_way=z_way)
        return None

    def spot_in(self, plates, colour, near, rng):
        """The drop spot in the nearest reachable plate of that colour ('any': of any colour), or None."""
        cands = [pl for pl in plates if colour == 'any' or pl['colour'] == colour]
        for pl in sorted(cands, key=lambda pl: np.linalg.norm(pl['xy'] - near)):
            spot = self.plate_spot(pl, rng)
            if spot is not None:
                spot['colour'] = pl['colour']
                return spot
        return None

    def drop_into(self, spot):
        """From LOAD high above the spot (joint move, checked), down to its drop height, open, up again."""
        g = float(self.kin.ticks_to_m100(self.arm.cmd)[5])
        self.t.go_above(self.arm, np.r_[spot['xy'], spot['z']], spot['yaw'], g, spot['q'], path=spot['path'])
        self.arm.move(np.append(self.arm.cmd[:5], self.grip_ticks(GRIP_RELEASE)), 0.4 / self.a.speed)
        self.arm.sleep(0.3)
        self.t.rise(self.arm)

    def park(self):
        """Up (straight, if low), through LOAD into the rest pose, torque off there (C.Arm.park). Signals are ignored
        meanwhile: a second Ctrl+C must not leave the arm without torque high up."""
        old = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)}
        try:
            if self.arm.torque and not self.t.parked(self.arm):
                try:
                    p, _ = self.kin.fk(self.arm.cmd)
                    near_station = np.abs(self.kin.ticks_to_m100(self.arm.cmd)[:3] - STATION[:3]).max() < 15
                    near_survey = np.abs(self.kin.ticks_to_m100(self.arm.cmd)[:3] - SURVEY[:3]).max() < 15
                    if not (near_station or near_survey) and p[2] < 0.12:
                        self.t.rise(self.arm)
                except Exception as ex:  # rise() refused: C.Arm.park still goes up 4 cm if low
                    print(f'  (park: {ex})', flush=True)
            self.arm.park(self.kin)
        finally:
            for s, h in old.items():
                signal.signal(s, h)


# ---------------------------------------------------------------------------------------------------------------
def parse_list(text):
    """'-140:140:35' -> [-140, -105, ..., 140]; '0,25' -> [0, 25]."""
    if ':' in text:
        lo, hi, step = (float(x) for x in text.split(':'))
        return [float(x) for x in np.arange(lo, hi + 1e-6, step)]
    return [float(x) for x in text.split(',') if x.strip()]


def tilted(kin, base, tilt_deg):
    """The station pose with the tool axis tilted by tilt_deg in its vertical plane (negative: nearer horizontal),
    the jaw tips where they are: IK on pan, lift, elbow and wrist flex, the roll kept. Tilting the wrist alone would
    move the brick ~4 cm in the side picture (about 300 px for 15 deg) and out of it. Returns (ticks, info) or
    (None, why)."""
    p0, R0 = kin.fk(base)
    f0 = R0[:, 0]
    hz = np.r_[f0[:2], 0.0] / max(np.linalg.norm(f0[:2]), 1e-9)
    dep = np.arctan2(-f0[2], np.linalg.norm(f0[:2])) + np.radians(tilt_deg)  # angle under the horizontal
    f1 = np.r_[hz[:2] * np.cos(dep), -np.sin(dep)]
    q, _, err = kin.ik(p0, None, seed=kin.ticks_to_rad(base)[:5], forward=f1, vertical_weight=0.10, iterations=400,
                       lock_roll=True)
    t = np.append(kin.rad_to_ticks(q), base[5])
    t[4] = base[4]
    p1, R1 = kin.fk(t)
    ang = float(np.degrees(np.arccos(np.clip(R1[:, 0] @ f1, -1, 1))))
    moved = float(np.linalg.norm(p1 - p0))
    if moved > 0.004 or ang > 3.0:
        return None, f'tilt {tilt_deg:+.0f} deg not reachable with the jaw tips kept (tips {moved * 1000:.0f} mm off, axis {ang:.1f} deg off)'
    return t, dict(tips_moved_mm=round(moved * 1000, 1), axis_off_deg=round(ang, 1),
                   joints_deg=np.round((t[:4] - base[:4]) / TPD, 1).tolist())


def station_poses(kin, a, say=print):
    """The capture poses at the station, grouped per tilt: [(tilt, base ticks of that tilt, [rolls in order])], the wrist
    kept 10 deg off its calibrated end stops; the tilts keep the jaw tips (and the brick) in place (tilted)."""
    base = kin.m100_to_ticks(np.r_[STATION, 0])
    lo, hi = kin.cmin + 10 * TPD, kin.cmax - 10 * TPD
    rolls = [r for r in parse_list(a.rolls) if lo[4] <= base[4] + r * TPD <= hi[4]]
    groups = []
    for t in parse_list(a.tilts):
        if t == 0:
            q = base.copy()
        else:
            q, info = tilted(kin, base, t)
            if q is None:
                say(f'  ({info}: left out)')
                continue
            if not np.all((q[:5] >= lo) & (q[:5] <= hi)):
                say(f'  (tilt {t:+.0f} deg needs a joint within 10 deg of its end stop: left out)')
                continue
            say(f'  tilt {t:+.0f} deg: jaw tips kept within {info["tips_moved_mm"]} mm, joints moved {info["joints_deg"]} deg')
        groups.append((t, q, rolls if len(groups) % 2 == 0 else rolls[::-1]))  # back and forth: no long turn between
    return groups, rolls, [g[0] for g in groups]


def pose_list(groups):
    """[(tilt, roll, ticks)] of every capture pose."""
    out = []
    for t, q, rs in groups:
        for r in rs:
            qq = q.copy()
            qq[4] += r * TPD
            out.append((t, r, qq))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--label', help='class of all bricks on the table: good, cross, circle, mark, tape, stain')
    p.add_argument('--go', action='store_true', help='move the arm (default: dry run)')
    p.add_argument('--yes', action='store_true', help='no Enter at the start (e.g. without a terminal)')
    p.add_argument('--max-bricks', type=int, default=0, help='stop after this many bricks (0: all)')
    p.add_argument('--speed', type=float, default=1.0, help='0.5 for the first run')
    p.add_argument('--rolls', default='-140:140:35', help='wrist roll angles at the station, deg ("lo:hi:step" or a list)')
    p.add_argument('--tilts', default='0,-15', help='added to the wrist flex at the station, deg: a second view of the '
                   'faces (-15: the jaw tips 4 cm higher, the tool 15 deg nearer horizontal; +tilts go down towards the table)')
    p.add_argument('--settle', type=float, default=0.5, help='s standing still before each picture')
    p.add_argument('--roll-speed', type=float, default=90.0, help='deg/s of the wrist between pictures')
    p.add_argument('--plate', default='any', choices=('any', 'pink', 'cyan', 'green'),
                   help='where the captured bricks go: the nearest reachable plate (any) or one colour')
    p.add_argument('--inspect', type=Path, default=None,
                   help='closed loop: judge every brick with this PatchCore folder (model.xml + calibration.json, e.g. '
                        '~/so101-models/station_inspection_v2_masked/patchcore) by its worst station view and drop it into '
                        'the plate of its verdict (--good-plate, --defect-plate, --uncertain-plate) instead of --plate')
    p.add_argument('--good-plate', default='green', choices=('pink', 'cyan', 'green'), help='--inspect: good bricks')
    p.add_argument('--defect-plate', default='pink', choices=('pink', 'cyan', 'green'), help='--inspect: defect bricks')
    p.add_argument('--uncertain-plate', default='cyan', choices=('pink', 'cyan', 'green'),
                   help='--inspect: bricks between clean_max and defect_min, bricks that moved in the jaws, lost bricks')
    p.add_argument('--min-gap-cm', type=float, default=-1.0,
                   help='edge to edge to the next brick; closer ones wait (default -1: touching bricks are tried too, '
                        'free ones first; we 01:05: try harder)')
    p.add_argument('--area-margin-cm', type=float, default=5.0,
                   help='also take bricks this far outside the operators\' grasp area (the map and the grasp are less sure there)')
    p.add_argument('--detector', default='seg', choices=('seg', 'colour'),
                   help='seg: our fine-tuned YOLO11n-seg (touching bricks apart) plus colour blobs it misses; colour: blobs only')
    p.add_argument('--seg-weights', type=Path, default=SEG_WEIGHTS, help='the YOLO11n-seg weights (best.pt)')
    p.add_argument('--looks', type=int, default=3, help='top pictures to look at before "no brick left"')
    p.add_argument('--grasp', default='s4', choices=('s4', 'ik'),
                   help='s4: the sort demo\'s SmolVLA grasp (~/sort-fallback; default); ik: the IK teacher\'s scripted grasp')
    p.add_argument('--grasp-above-mm', type=float, default=5.0, help='grasp height over the operators\' plane (IK teacher)')
    p.add_argument('--start-z', type=float, default=0.045, help='jaw tips at the start of the grasp, m')
    p.add_argument('--grip-open', type=float, default=28.0, help='opening for the grasp, m100 (operators 26.5)')
    p.add_argument('--max-temp', type=float, default=55.0, help='wait above this gripper servo temperature, deg C')
    p.add_argument('--max-fails', type=int, default=8, help='failures in a row before it parks and stops')
    p.add_argument('--tries', type=int, default=3, help='grasps per brick before it is left on the table')
    p.add_argument('--torque-pct', type=int, default=60)
    p.add_argument('--body-torque-pct', type=int, default=0,
                   help='torque limit of the five arm joints if not --torque-pct (ik_teacher_collect.py: the elbow trails ~2.7 deg while moving)')
    p.add_argument('--max-step-deg', type=float, default=4.0, help='per control step (30 Hz)')
    p.add_argument('--floor-cm', type=float, default=-1.0)
    p.add_argument('--tolerance', type=float, default=12.0, help='start pose vs the rest pose, m100')
    p.add_argument('--side-roi', default=','.join(map(str, SIDE_ROI)), help='x0,y0,x1,y1 of the held brick in the side picture')
    p.add_argument('--out', type=Path, default=Path.home() / 'so101-data/station_capture')
    p.add_argument('--calib', type=Path, default=Path.home() / 'so101-lab/calibration/latest_follower_arm.json')
    p.add_argument('--xml', type=Path, default=Path.home() / 'so101-lab/assets/so101/menagerie/so101.xml')
    p.add_argument('--teacher-calib', type=Path, default=next((d / 'ik_teacher_calib.json' for d in (TEACHER_DIR, HERE)
                                                               if (d / 'ik_teacher_calib.json').exists()), TEACHER_DIR / 'ik_teacher_calib.json'))
    p.add_argument('--ref-top', type=Path, default=TEACHER_DIR / 'ref_top.jpg', help='the fitted map\'s reference top view')
    p.add_argument('--offline', default='', help='no hardware: a top still (BGR png/jpg), simulated arm')
    p.add_argument('--offline-side', default='', help='--offline: a folder of earlier *_side.png / *_hand.png pictures')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--review', default='', metavar='LABEL', help='web page to sort out the crops in which the mark is hidden')
    p.add_argument('--port', type=int, default=8791, help='--review: port on the laptop (localhost)')
    p.add_argument('--recrop', default='', metavar='LABEL', help='cut the crops of a class again from its raw side pictures')
    a = p.parse_args()
    a.side_roi = tuple(int(v) for v in a.side_roi.split(','))
    if a.review:
        return review(a.out, a.review, a.port)
    if a.recrop:
        return recrop(a.out, a.recrop, a.side_roi)
    if not a.label:
        p.error('--label is needed (the class of the bricks on the table)')
    a.offline = bool(a.offline) and a.offline
    run(a)


def run(a):
    rng = np.random.default_rng(a.seed or None)
    run_id = datetime.now().strftime('%m%d_%H%M%S')
    (a.out / 'runs').mkdir(parents=True, exist_ok=True)
    logf = open(a.out / 'runs' / f'{run_id}{"_offline" if a.offline else ""}.log', 'a')

    def say(text):
        line = f'{datetime.now():%H:%M:%S} {text}'
        logf.write(line + '\n')
        logf.flush()
        try:
            print(text, flush=True)
        except OSError:  # the terminal went away (ssh dropped)
            pass

    def hang_up(*_):  # ssh dropped or kill: park as on Ctrl+C, nothing left to print to
        sys.stdout = sys.stderr = open(os.devnull, 'w')
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, hang_up)
    signal.signal(signal.SIGTERM, hang_up)

    if a.go and not a.offline and (a.out / 'STOP').exists():
        sys.exit(f'{a.out / "STOP"} exists: station capture is paused (by you or another session). Delete it to start.')
    if not a.offline and a.go and not (Path.home() / 'ik_teacher/PAUSE').exists():
        say('Note: ~/ik_teacher/PAUSE is missing. The IK teacher\'s watchdog may take the arm between your runs '
            '(once arm and cameras are free for 60 s). For a capture session: touch ~/ik_teacher/PAUSE, afterwards rm it.')
    if not a.offline:
        busy = devices_in_use()
        if busy:
            sys.exit('Another process holds the arm or a camera (Studio, a grasp test, the IK teacher?):\n  '
                     + '\n  '.join(busy) + '\nStop it first, then start again.')
    kin = L.Kin(a.xml, a.calib, floor_z_m=a.floor_cm / 100)
    ta = SimpleNamespace(xy_offset=[0.0, 0.0], ref_top=a.ref_top, max_view_shift=25.0, grasp_above_mm=a.grasp_above_mm,
                         start_z=a.start_z, grip_open=a.grip_open, grip_open_max=a.grip_open + 2.0, max_offset=0.0,
                         max_yaw_deg=0.0, min_gap=0.06, hold_margin=4.0, max_step_deg=a.max_step_deg,
                         low_share=0.0)
    tc = json.loads(a.teacher_calib.read_text())
    teacher = C.Teacher(kin, tc, ta)
    teacher.speed = a.speed
    hull = np.array(tc['hull_xy'], np.float32)
    view = TopView(a.teacher_calib, a.ref_top)
    seg = None
    if a.detector == 'seg':
        try:
            t_ = time.time()
            seg = SegBricks(a.seg_weights)
            say(f'brick detector: {seg.what}, loaded in {time.time() - t_:.0f} s (colour blobs for what it misses)')
        except Exception as ex:
            say(f'(the brick model does not load: {type(ex).__name__}: {ex}; colour blobs only)')
    if a.offline:
        bus = C.FakeBus(kin, kin.m100_to_ticks(np.r_[REST]))
        cams = StillCameras(a.offline, a.offline_side or None)
    else:
        port = L.find_serial_port(L.FOLLOWER_SERIAL, '/dev/ttyACM1')
        try:  # a lock that other programs asking for one respect (the IK teacher's driver; older copies lack it)
            bus = L.SafeSTS3215(port, exclusive=True)
        except TypeError:
            bus = L.SafeSTS3215(port)
        cams = None
    arm = C.Arm(kin, bus, SimpleNamespace(offline=bool(a.offline), torque_pct=a.torque_pct, max_step_deg=a.max_step_deg,
                                          body_torque_pct=a.body_torque_pct))
    mv = Mover(arm, kin, teacher, a, say)
    pol = g4 = None
    if a.grasp == 's4':  # the sort demo's code as it ran (~/sort-fallback/home), its Policy and constants
        fb = Path.home() / 'sort-fallback/home'
        if fb.exists():
            sys.path.insert(0, str(fb))
        import smolvla_grasp_test as g4  # noqa: E402
        g4.ss = sys.modules['station_shots']
        if a.offline:
            pol = FakeS4(kin)
        else:
            t_ = time.time()
            pol = g4.Policy(g4.checkpoint_path('s4'), 'xpu', json.loads(Path(a.calib).read_text()))
            say(f's4 loaded from {g4.__file__} ({pol.device}) in {time.time() - t_:.0f} s')
    insp = None
    if a.inspect:
        from station_inspect import Inspector  # noqa: E402
        insp = Inspector(a.inspect)
        say(f'closed loop: {insp.describe()}; good -> {a.good_plate}, defect -> {a.defect_plate}, '
            f'uncertain -> {a.uncertain_plate} plate')
    if a.offline:
        cams.roll_now = lambda: (arm.cmd[4] - kin.m100_to_ticks(np.r_[STATION, 0])[4]) / TPD if arm.cmd is not None else 0.0
    now = kin.ticks_to_m100(arm.present())
    off = np.abs(now[:5] - REST[:5]).max()
    say(f'[{run_id}] label "{a.label}"; present pose {np.round(now, 1)}, rest pose {REST}, largest difference {off:.1f}')
    if off > a.tolerance:
        sys.exit('The arm is not in the recordings\' rest pose (or the calibration does not fit). Park it first '
                 '(e.g. ~/grasp or ~/station_shots.py quit there) and start again.')
    groups, rolls, tilts = station_poses(kin, a, say)
    poses = pose_list(groups)
    st_ticks = kin.m100_to_ticks(np.r_[STATION, 0])
    z_station = [kin.fk(q)[0][2] for _, _, q in poses]
    z_tilts = [mv.path_min_z(st_ticks, q) for _, q, _ in groups]  # the station pose -> each tilt
    z_way = min(mv.path_min_z(kin.m100_to_ticks(np.r_[LOAD, 0]), st_ticks), *z_station, *z_tilts)
    say(f'station: gripper at {np.round(kin.fk(st_ticks)[0] * 100, 1)} cm; {len(poses)} pictures per brick: rolls '
        f'{[int(r) for r in rolls]} deg at tilts {[int(t) for t in tilts]} deg; jaw tips lowest {z_way * 100:.1f} cm on '
        f'LOAD -> station and the turns')
    if z_way < TRANSIT_MIN_Z + BRICK_HANG:
        say('  (note: the station poses come low)')

    done, misses, results = [], [], []
    index = a.out / 'index.csv'
    if not index.exists():
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text('stem,label,run,brick,colour,shape,tilt_deg,roll_deg,ok,crop,side,hand,time\n')
    try:
        if cams is None:
            cams = Cameras()
        if a.go:
            arm.torque_on()
            mv.to_survey()
        for _ in range(max(1, a.looks)):  # one picture can miss a brick: the picture with the most bricks to take
            top_k = cams.top()
            found_k, plates_k = detect(top_k, view, hull, a, done, misses, seg)
            n_k = sum(b['why'] is None for b in found_k)
            if _ == 0 or n_k > len(usable):
                top, found, plates, usable = top_k, found_k, plates_k, [b for b in found_k if b['why'] is None]
            time.sleep(0.2)
        say(f'top camera: moved {view.moved:.1f} px against the reference view ({view.inliers} features), corrected'
            + (f'; {view.note}' if view.note else ''))
        cv2.imwrite(str(a.out / 'runs' / f'{run_id}_top.jpg'), annotate(top, view, found, plates, hull))
        cv2.imwrite(str(a.out / 'runs' / f'{run_id}_top_raw.png'), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
        say(f'{len(found)} bricks seen, {len(usable)} to take; plates: '
            + (', '.join(f"{pl['colour']} at {np.round(pl['xy'] * 100, 1)} cm" for pl in plates) or 'none'))
        for b in found:
            say(f"  {describe(b)}{'' if b['why'] is None else '  [left alone: ' + b['why'] + ']'}")
        spot = mv.spot_in(plates, a.plate, np.array([0.28, 0.0]), rng)
        if spot is None:
            say(f'No reachable {"" if a.plate == "any" else a.plate + " "}plate seen: put one within reach (its middle at '
                f'most ~30 cm from the base, e.g. x 20-25 cm beside the bricks, y +-15..22 cm) or choose another with --plate '
                f'({", ".join(pl["colour"] for pl in plates) or "none seen"}). Picture: {a.out / "runs" / (run_id + "_top.jpg")}')
            return
        say(f"captured bricks go into the {spot['colour']} plate (drop at {np.round(spot['xy'] * 100, 1)} cm, jaw tips "
            f"{spot['z'] * 100:.0f} cm; LOAD -> above it lowest {spot['z_way'] * 100:.1f} cm)")
        plans_ok = 0
        for b in usable:
            if a.grasp == 's4':
                ok4 = b['xy'][0] <= 0.31
                plans_ok += int(ok4)
                say(f"  {b['colour']} {b['shape']}: s4 grasp" + ('' if ok4 else ' - beyond x 28 cm, outside s4\'s zone: left alone'))
                continue
            plan, why = plan_for(teacher, mv, b, rng)
            if plan is None:
                say(f'  {b["colour"]} {b["shape"]}: no plan ({why})')
                continue
            plans_ok += 1
            ph = np.array(plan['phase'])
            say(f"  {b['colour']} {b['shape']}: start {plan['z0'] * 100:.1f} cm, grasp at {plan['grasp_xyz'][2] * 100:.2f} cm, "
                f"lowest {plan['z_min_cm']:.2f} cm, {len(ph)} frames, largest joint step {plan['max_step_deg']:.2f} deg/tick, "
                f"LOAD -> above it lowest {plan['z_load_high'] * 100:.1f} cm, transfer {plan['z_high'] * 100:.1f} cm")
        if not a.go:
            say(f'Dry run: nothing moved. Picture with the bricks: {a.out / "runs" / (run_id + "_top.jpg")}. '
                'Add --go to capture.')
            return
        if not usable or not plans_ok:
            say('No brick to take: lay the bricks upright inside the grasp area, about 5 cm apart, away from the plates.')
            return
        est = len(usable) * (28 + 1.4 * len(poses)) / a.speed / 60
        if not a.yes and not a.offline:
            if not sys.stdin.isatty():
                say('No terminal for the Enter at the start: run it in a terminal, or add --yes.')
                return
            ans = input(f'{len(usable)} bricks of class "{a.label}" -> {len(usable) * len(poses)} pictures, about '
                        f'{est:.0f} min. Enter = start, q = stop: ').strip().lower()
            if ans == 'q':
                return
        video = a.out / 'runs' / f'{run_id}_top.mp4'
        if not a.offline:
            if cams.start_video(video):
                a.top_video = video.name
                say(f'top camera video: {video}')
            else:
                say(f'(the top camera video does not open: {video}; the run goes on without it)')
        say(f'[{run_id}] start: {len(usable)} bricks, about {est:.0f} min; Ctrl+C parks the arm any time')
        fails, n_done, t_run, looks = 0, 0, time.time(), 0
        stop_file = a.out / 'STOP'  # touched during a run: stop after the brick in hand (removed then); present at the start: no run
        while not a.max_bricks or n_done < a.max_bricks:
            if stop_file.exists():
                stop_file.unlink(missing_ok=True)
                say(f'{stop_file} found: stopping after {n_done} bricks.')
                break
            temp = C.read_temp(bus, 6) if not a.offline else None
            while temp is not None and temp > a.max_temp:
                say(f'  gripper servo at {temp} C: cooling with the jaws open')
                arm.move(np.append(arm.cmd[:5], mv.grip_ticks(GRIP_RELEASE)), 0.5)
                time.sleep(20)
                temp = C.read_temp(bus, 6)
            mv.to_survey()
            top = cams.top()
            try:
                found, plates = detect(top, view, hull, a, done, misses, seg)
            except RuntimeError as ex:
                fails += 1
                say(f'  top view: {ex}')
                if fails >= a.max_fails:
                    say('The top camera does not match its reference: parking.')
                    break
                arm.sleep(2.0)
                continue
            if view.note:
                say(f'  ({view.note})')
            usable = sorted((b for b in found if b['why'] is None),  # free bricks first, touching ones last
                            key=lambda b: (b.get('gap', 1.0) < 0.01, np.linalg.norm(b['xy'] - [0.28, 0])))
            plan = b = None
            for cand in usable:
                if a.grasp == 's4':  # s4 grasps at x 21-28 cm (failed at 29.4 on the arm)
                    plan, why = ({'s4': True}, None) if cand['xy'][0] <= 0.31 else (None, 'beyond x 31 cm')
                else:
                    plan, why = plan_for(teacher, mv, cand, rng)
                if plan is not None:
                    b = cand
                    break
                say(f"  {cand['colour']} {cand['shape']} at {np.round(cand['xy'] * 100, 1)} cm: no plan ({why})")
                misses += [cand['xy']] * a.tries  # do not try it again
            if plan is None and looks < a.looks - 1:  # one picture can miss a brick (glare, a merge): look again
                looks += 1
                arm.sleep(0.7)
                continue
            looks = 0
            if plan is None:
                say('No brick left to take.' + ''.join(f"\n  {describe(c)}: {c['why']}" for c in found if c['why']))
                cv2.imwrite(str(a.out / 'runs' / f'{run_id}_end_top.jpg'), annotate(top, view, found, plates, hull))
                break
            if insp is not None:  # closed loop: the plate follows the verdict, so all three must be reachable
                spots = {v: mv.spot_in(plates, pc, b['xy'], rng) for v, pc in
                         (('good', a.good_plate), ('defect', a.defect_plate), ('uncertain', a.uncertain_plate))}
                gone = [f'{v} ({pc})' for v, pc in (('good', a.good_plate), ('defect', a.defect_plate),
                                                    ('uncertain', a.uncertain_plate)) if spots[v] is None]
                if gone:
                    say(f'No reachable plate for: {", ".join(gone)}: parking. Put the plates within reach.')
                    break
                spot = spots['uncertain']  # until the verdict: a lost or moved brick goes there
            else:
                spot = mv.spot_in(plates, a.plate, b['xy'], rng)
            if spot is None:
                say(f'No reachable {"" if a.plate == "any" else a.plate + " "}plate seen any more: parking.')
                break
            idx = n_done + 1
            say(f'[brick {idx}] {describe(b)}')
            t_b = time.time()
            mv.survey_to_load()
            n_miss = int(sum(np.linalg.norm(np.asarray(b['xy']) - m) < 0.03 for m in misses))
            ik_plan = None
            if a.grasp == 's4' and n_miss in (2, 3):  # s4 missed twice here: the IK teacher's grasp for tries 3 and 4
                ik_plan, why_ik = plan_for(teacher, mv, b, rng)
                if ik_plan is None:
                    say(f'  (no IK grasp for it: {why_ik}; s4 again)')
            if ik_plan is not None:
                say(f'  try {n_miss + 1}: the IK teacher\'s grasp')
                teacher.go_above(arm, ik_plan['start_xyz'], ik_plan['start_yaw'], ik_plan['grip_open'], ik_plan['q0'],
                                 final=ik_plan['ticks'][0], path=ik_plan['approach'])
                held, g, ginfo = mv.grasp(ik_plan)
            elif a.grasp == 's4':
                held, g, ginfo = mv.grasp_s4(b, pol, g4, cams, n_miss)
            else:
                teacher.go_above(arm, plan['start_xyz'], plan['start_yaw'], plan['grip_open'], plan['q0'],
                                 final=plan['ticks'][0], path=plan['approach'])
                held, g, ginfo = mv.grasp(plan)
            with open(a.out / 'runs' / f'{run_id}_grasp_b{idx:02d}_{datetime.now():%H%M%S}.csv', 'w', newline='') as f_:
                w_ = csv.writer(f_)
                w_.writerow(['t', 'phase', 'z_plan_cm', 'z_command_cm', 'z_measured_cm'])
                w_.writerows(getattr(mv, 'trace', []))
            if not held:
                fails += 1
                misses.append(np.asarray(b['xy'], float))
                say(f'  MISSED (gripper {g:.1f}; held means {HOLD_MIN:.0f}-{HOLD_MAX:.0f}): {ginfo}')
                arm.move(np.append(arm.cmd[:5], mv.grip_ticks(a.grip_open)), 0.4)
                teacher.rise(arm)
                mv.joint_move(mv.pose(LOAD), 2.0, 0.04, 'up to the loading pose')
                if fails >= a.max_fails:
                    say(f'{fails} failures in a row: parking. Look at the bricks and the log.')
                    break
                continue
            say(f'  held (gripper {g:.1f}): {ginfo}')
            teacher.relax_grip(arm)
            teacher.rise(arm)
            mv.joint_move(mv.pose(LOAD), 2.0, TRANSIT_MIN_Z + BRICK_HANG, 'up to the loading pose')
            mv.joint_move(np.append(st_ticks[:5], arm.cmd[5]), 3.0, TRANSIT_MIN_Z + BRICK_HANG, 'to the station')
            mv.hold(np.append(st_ticks[:5], arm.cmd[5]))
            g0 = mv.gripper_median(5)

            def in_jaws(gg):  # something between the jaws
                return HOLD_MIN <= gg <= HOLD_MAX + 5
            turned = None
            if in_jaws(g0):
                shots, turned = capture(a, arm, kin, cams, mv, groups, run_id, idx, b, g, say)
            else:
                shots = []
                say(f'  the brick is gone (gripper {g0:.1f} at the station, {g:.1f} after the lift): no pictures')
            g1 = mv.gripper_median(5)
            slipped = bool(shots) and (not in_jaws(g1) or abs(g1 - g0) > GRIP_DROP or (turned is not None and turned < 0.6))
            if shots:
                finish_brick(a, run_id, idx, b, shots, slipped, g0, g1, turned, say)
            verdict = worst = scores = None
            if insp is not None:
                scores = [insp.score(side_crop(side, b['colour'], a.side_roi)[0]) for _, _, _, side, _, _ in shots]
                verdict, worst = insp.verdict(scores)
                if slipped and verdict == 'good':
                    verdict = 'uncertain'  # the brick moved in the jaws: its views may not show every face
                spot = spots[verdict]
                plate_of = {'good': a.good_plate, 'defect': a.defect_plate, 'uncertain': a.uncertain_plate}
                say(f'  PatchCore: worst of {len(scores)} views {worst:.3f} (good <= {insp.clean_max:.3f}, defect >= '
                    f'{insp.defect_min:.3f}) -> {verdict.upper()}: {plate_of[verdict]} plate'
                    + (' (moved in the jaws)' if slipped else '') if scores else
                    f'  no pictures: {verdict.upper()} -> {plate_of[verdict]} plate')
            mv.joint_move(mv.pose(LOAD), 3.0, TRANSIT_MIN_Z + BRICK_HANG, 'station -> loading pose')
            if True:  # always over the plate and open: a brick that moved in the jaws may still be held
                mv.drop_into(spot)
                mv.joint_move(mv.pose(LOAD), 2.0, 0.04, 'up to the loading pose')
            done.append(np.asarray(b['xy'], float))
            n_done += 1
            fails = fails + 1 if not shots else 0
            results.append(dict(brick=idx, colour=b['colour'], shape=b['shape'], xy_cm=np.round(b['xy'] * 100, 1).tolist(),
                                pictures=len(shots), slipped=slipped, gripper=round(g, 1), seconds=round(time.time() - t_b, 1),
                                verdict=verdict, worst_score=None if worst is None else round(worst, 4),
                                scores=None if scores is None else [round(x, 4) for x in scores],
                                temp_c=C.read_temp(bus, 6) if not a.offline else None))
            say(f'  brick {idx} done in {time.time() - t_b:.0f} s: {len(shots)} pictures'
                + (' (flagged: may have moved in the jaws)' if slipped else '') + f'; {n_done} bricks in {(time.time() - t_run) / 60:.1f} min')
            if fails >= a.max_fails:
                say(f'{fails} failures in a row: parking.')
                break
    except KeyboardInterrupt:
        say('\nStopped: up, through the loading pose to the rest pose.')
    except Exception as ex:
        say(f'ERROR: {type(ex).__name__}: {ex} -> parking')
        raise
    finally:
        if arm.torque:
            mv.park()
        if cams is not None:
            try:
                rec = cams.stop_video()
                if rec:
                    say(f'top camera video: {rec[0]}, {rec[1]} frames ({rec[1] / 30:.0f} s at 30 fps)'
                        + (f', {rec[2]} frames dropped (encoder behind)' if rec[2] else ''))
            except Exception as ex:
                say(f'(top camera video: {type(ex).__name__}: {ex})')
            cams.close()
        try:
            bus.ser.close()
        except Exception:
            pass
        if results:
            n = sum(r['pictures'] for r in results)
            say(f'[{run_id}] {len(results)} bricks, {n} pictures of class "{a.label}" in {a.out}/raw/{a.label}; crops in '
                f'{a.out}/crops/{a.label}; sheets in {a.out}/sheets/{a.label}')
            (a.out / 'runs' / f'{run_id}.json').write_text(json.dumps(
                {'run': run_id, 'label': a.label, 'offline': bool(a.offline), 'bricks': results,
                 'rolls': parse_list(a.rolls), 'tilts': parse_list(a.tilts), 'settle_s': a.settle,
                 'top_video': getattr(a, 'top_video', None)}, indent=1))
        logf.close()


def plan_for(teacher, mv, b, rng):
    """The IK teacher's centred grasp plan for a found brick, plus the checks of the way there: (plan, None) or
    (None, why)."""
    brick = {'name': f"{b['colour']} {b['shape']}", 'colour': b['colour'], 'xy': np.asarray(b['xy'], float),
             'yaw_long': float(b['yaw']), 'px': b['px']}
    # The plan takes its IK seed and its jaw direction (of the symmetric ones) from the nearest operator grasp. For a
    # red 2x2 at (22.9, -1.2) cm at 23:34 that direction needed an IK branch change in the piece (a 5.2 deg joint step,
    # refused); the next nearest grasp's direction (still square to the brick) gave 0.8 deg. So try the 4 nearest.
    plan, why = None, ''
    near = np.argsort(np.linalg.norm(teacher.seed_xy - brick['xy'], axis=1))[:4]
    for i in near:
        teacher.seed = lambda xy_, key='q_close', i=int(i): (np.array(teacher.seeds[i][key]), teacher.seeds[i])
        try:
            plan = teacher.plan(brick, rng, centred=True)
            plan['seed_rank'] = int(np.where(near == i)[0][0])
            break
        except ValueError as ex:
            why = why or str(ex)
        finally:
            del teacher.seed  # the class's own method again
    if plan is None:
        return None, why
    kin = mv.kin
    qh, down = plan['approach']
    high = kin.rad5_to_ticks(qh, 0.0)
    plan['z_high'] = kin.fk(high)[0][2]
    plan['z_load_high'] = mv.path_min_z(kin.m100_to_ticks(np.r_[LOAD, 0]), high)
    if plan['z_load_high'] < 0.05:
        return None, f"the move LOAD -> above it dips to {plan['z_load_high'] * 100:.1f} cm"
    return plan, None


def capture(a, arm, kin, cams, mv, groups, run_id, idx, b, g_grasp, say):
    """The wrist sweep at the station, tilt by tilt: the tilt's pose (sag corrected there), then every roll; at each
    pose it stands still --settle s, then the side and the hand picture. At the end it goes back to the station pose
    for one more side picture and compares the brick's blob with the one taken there first: a brick that turned in the
    jaws looks different (the gripper reading only sees a change of width). Returns ([(tilt, roll, stem, side, hand,
    meta)], blob IoU or None)."""
    out, ref_mask, home = [], None, None
    fast = max(a.max_step_deg, 2.0 * a.roll_speed / C.FPS)
    clear = TRANSIT_MIN_Z + BRICK_HANG
    for tilt, q, rolls in groups:
        first = q.copy()
        first[4] = q[4] + rolls[0] * TPD
        first[5] = arm.cmd[5]
        turn = np.abs(first[:5] - arm.cmd[:5]).max() / TPD
        mv.joint_move(first, max(1.0, 1.875 * turn / a.roll_speed), clear, f'to tilt {tilt:+.0f} deg', fast)
        corr = mv.hold(first)  # sag corrected at this tilt
        if home is None and tilt == 0:
            home = corr.copy()
            home[4] = q[4]
        for roll in rolls:
            tgt = corr.copy()
            tgt[4] = q[4] + roll * TPD
            turn = abs(tgt[4] - arm.cmd[4]) / TPD
            if turn > 0.5:
                arm.move(tgt, max(0.3, 1.875 * turn / a.roll_speed) / a.speed, fast)
            arm.sleep(a.settle)
            side = cams.side()
            hand = cams.hand()
            top = cams.top()  # we (23:58): the top camera's view too, for every picture
            meas = arm.present()
            if tilt == 0 and roll == 0:
                ref_mask = brick_mask(side, b['colour'], a.side_roi)[0]
            stem = stem_of(run_id, idx, b['colour'], b['shape'], tilt, roll)
            meta = {'label': a.label, 'run': run_id, 'brick': idx, 'brick_key': f"{a.label}/{b['colour']}{b['shape']}",
                    'colour': b['colour'], 'shape': b['shape'], 'table_xy_cm': np.round(b['xy'] * 100, 1).tolist(),
                    'table_yaw_deg': round(float(np.degrees(b['yaw'])), 1), 'top_size_mm': list(b['size_mm']),
                    'gripper_m100_grasp': round(float(g_grasp), 1),
                    'gripper_m100': round(float(kin.ticks_to_m100(meas)[5]), 1), 'tilt_deg': tilt, 'roll_deg': roll,
                    'pose_m100': np.round(kin.ticks_to_m100(meas), 2).tolist(),
                    'jaw_tips_cm': np.round(kin.fk(meas)[0] * 100, 2).tolist(),
                    'time': datetime.now().isoformat(timespec='milliseconds'), 'settle_s': a.settle, 'offline': bool(a.offline)}
            meta['top_video'] = getattr(a, 'top_video', None)  # runs/<run>_top.mp4; its .csv maps cam_frame -> video frame
            meta['top_cam_frame'] = cams.top_frame_no()
            meta['_top'] = top
            out.append((tilt, roll, stem, side, hand, meta))
    if home is None:
        home = np.append(kin.m100_to_ticks(np.r_[STATION, 0])[:5], arm.cmd[5])
    home[5] = arm.cmd[5]
    turn = np.abs(home[:5] - arm.cmd[:5]).max() / TPD
    mv.joint_move(home, max(1.0, 1.875 * turn / a.roll_speed), clear, 'back to the station pose', fast)
    iou = None
    if ref_mask is not None:
        arm.sleep(a.settle)
        iou = mask_iou(ref_mask, brick_mask(cams.side(), b['colour'], a.side_roi)[0])
    return out, iou


def finish_brick(a, run_id, idx, b, shots, slipped, g0, g1, turned, say):
    """Write the brick's pictures, crops, sidecars, index lines and its contact sheet. A crop goes to crops/ only if
    the brick did not move in the jaws and its blob was found in the brick's own colour."""
    raw = a.out / 'raw' / a.label
    crops = a.out / 'crops' / a.label
    sheets = a.out / 'sheets' / a.label
    for d in (raw, crops, sheets):
        d.mkdir(parents=True, exist_ok=True)
    tiles, hows = [], []
    with open(a.out / 'index.csv', 'a', newline='') as f:
        w = csv.writer(f)
        for tilt, roll, stem, side, hand, meta in shots:
            cv2.imwrite(str(raw / f'{stem}_side.png'), side)
            cv2.imwrite(str(raw / f'{stem}_hand.png'), hand)
            top = meta.pop('_top', None)
            if top is not None:
                cv2.imwrite(str(raw / f'{stem}_top.png'), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
            crop, box, how = side_crop(side, b['colour'], a.side_roi)
            ok = True  # crops always; moved_in_jaws and crop_how are in the metadata
            if ok:
                cv2.imwrite(str(crops / f'{stem}.jpg'), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            meta.update(ok=ok, crop_box_xys=list(box), crop_how=how, gripper_before_after_sweep=[round(g0, 1), round(g1, 1)],
                        moved_in_jaws=bool(slipped), blob_iou_after_sweep=None if turned is None else round(turned, 3),
                        files={'side': f'{stem}_side.png', 'hand': f'{stem}_hand.png',
                               'top': f'{stem}_top.png' if top is not None else None,
                               'crop': f'../../crops/{a.label}/{stem}.jpg' if ok else None})
            (raw / f'{stem}.json').write_text(json.dumps(meta, indent=1))
            w.writerow([stem, a.label, run_id, idx, b['colour'], b['shape'], tilt, roll, int(ok),
                        f'crops/{a.label}/{stem}.jpg' if ok else '', f'raw/{a.label}/{stem}_side.png',
                        f'raw/{a.label}/{stem}_hand.png', meta['time']])
            tiles.append((crop, f't{int(tilt)} r{int(roll)}{"" if how == "colour" else " " + how[:3]}'))
            hows.append(how)
    sheet = contact_sheet(tiles, cols=len({r for _, r, *_ in shots}) or 9)
    if sheet is not None:
        cv2.imwrite(str(sheets / f'{run_id}_b{idx:02d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    say(f"  gripper {g0:.1f} -> {g1:.1f} over the sweep, blob IoU before/after {'-' if turned is None else f'{turned:.2f}'}"
        + ('  (may have moved in the jaws: flagged in the metadata, look at the sheet)' if slipped else ''))
    if hows.count('colour') < len(hows):
        say(f"  {len(hows) - hows.count('colour')} of {len(hows)} pictures without a blob of the brick's colour "
            f"(saturated: {hows.count('saturated')}, fixed region: {hows.count('roi')}): no crops for them, look at the sheet")


def recrop(out, label, roi=SIDE_ROI):
    """Cut every crop of a class again from its raw side pictures (after a change of side_crop); the sheets too. Crops
    moved aside by --review stay aside."""
    out = Path(out)
    raw, crops, hidden, sheets = out / 'raw' / label, out / 'crops' / label, out / 'crops_hidden' / label, out / 'sheets' / label
    crops.mkdir(parents=True, exist_ok=True)
    sheets.mkdir(parents=True, exist_ok=True)
    groups, n = {}, 0
    for f in sorted(raw.glob('*.json')):
        m = json.loads(f.read_text())
        side = cv2.imread(str(raw / m['files']['side']))
        if side is None:
            continue
        crop, box, how = side_crop(side, m.get('colour'), roi)
        dst = (hidden if (hidden / f'{f.stem}.jpg').exists() else crops) / f'{f.stem}.jpg'
        cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        m.update(crop_box_xys=list(box), crop_how=how, crop_margin=CROP_MARGIN, crop_min_side=CROP_MIN_SIDE)
        f.write_text(json.dumps(m, indent=1))
        groups.setdefault((m['run'], m['brick']), []).append((crop, f"t{int(m['tilt_deg'])} r{int(m['roll_deg'])}", m['roll_deg']))
        n += 1
    for (run_id, idx), tiles in groups.items():
        sheet = contact_sheet([(c, t) for c, t, _ in tiles], cols=len({r for *_, r in tiles}) or 9)
        cv2.imwrite(str(sheets / f'{run_id}_b{idx:02d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'{n} crops of "{label}" cut again ({len(groups)} bricks); sheets in {sheets}', flush=True)


def annotate(top_rgb, view, found, plates, hull):
    """The top picture with the grasp area, the plates and the bricks (green = to take, red = left alone)."""
    img = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)
    px = view.map.px(np.asarray(hull, np.float64)).astype(np.int32)
    cv2.polylines(img, [px.reshape(-1, 1, 2)], True, (255, 255, 0), 1)
    for pl in plates:
        pp = view.map.px(pl['poly'].astype(np.float64)).astype(np.int32)
        cv2.polylines(img, [pp.reshape(-1, 1, 2)], True, (200, 200, 200), 2)
        u, v = view.map.px(pl['xy'].astype(np.float64)).astype(int)
        cv2.putText(img, pl['colour'], (int(u), int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for b in found:
        col = (0, 200, 0) if b['why'] is None else (0, 0, 255)
        u, v = view.map.px(np.asarray(b['xy'], np.float64)).astype(int)
        cv2.circle(img, (int(u), int(v)), 6, col, 2)
        cv2.putText(img, f"{b['colour']} {b['shape']}", (int(u) + 9, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        if b['why']:
            cv2.putText(img, b['why'][:40], (int(u) + 9, int(v) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
    return img


# ---------------------------------------------------------------------------------------------------------------
# Review: which crops of a defect class show the mark
# ---------------------------------------------------------------------------------------------------------------
REVIEW_PAGE = '''<!doctype html><html><head><meta charset="utf-8"><title>Sichtung %(label)s</title>
<style>body{font:14px sans-serif;margin:12px;background:#222;color:#eee}h3{margin:18px 0 6px}
.t{display:inline-block;margin:2px;position:relative;cursor:pointer}.t img{width:150px;height:150px;display:block;
border:4px solid #555;opacity:.45}.t input{display:none}.t input:checked+img{border-color:#2c2;opacity:1}
.t span{position:absolute;left:6px;top:4px;font-size:11px;color:#ff0;text-shadow:0 0 2px #000}
button{margin:0 4px;padding:4px 10px}#bar{position:sticky;top:0;background:#222;padding:6px 0;z-index:2}</style></head>
<body><div id="bar"><b>Klasse %(label)s</b>: anklicken, wo die Markierung sichtbar ist (gruen = behalten).
<button onclick="save()">Speichern</button> <span id="msg"></span></div>%(body)s
<script>function all_(g,v){document.querySelectorAll('input[data-g="'+g+'"]').forEach(x=>x.checked=v)}
function save(){const keep=[...document.querySelectorAll('input')].filter(x=>x.checked).map(x=>x.name);
const all=[...document.querySelectorAll('input')].map(x=>x.name);
fetch('save',{method:'POST',body:JSON.stringify({keep:keep,all:all})}).then(r=>r.text()).then(t=>{
document.getElementById('msg').textContent=t})}</script></body></html>'''


def review(out, label, port):
    """A web page on the laptop (localhost:port) with every crop of the class, grouped by brick: tick the crops in
    which the defect can be seen; Save moves the others to crops_hidden/<label>/ (and ticked ones back)."""
    import html
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    out = Path(out)
    raw, shown, hidden = out / 'raw' / label, out / 'crops' / label, out / 'crops_hidden' / label
    metas = []
    for f in sorted(raw.glob('*.json')):
        m = json.loads(f.read_text())
        if m.get('ok'):
            metas.append((f.stem, m))
    if not metas:
        sys.exit(f'no crops of class "{label}" under {out}')
    default_keep = label == 'good'
    rfile = out / 'review' / f'{label}.json'
    reviewed = set(json.loads(rfile.read_text()).get('reviewed', [])) if rfile.exists() else set()

    def where(stem):
        for d in (shown, hidden):
            if (d / f'{stem}.jpg').exists():
                return d
        return None

    def page():
        groups, body = {}, []
        for stem, m in metas:
            groups.setdefault(f"{m['run']} b{m['brick']:02d} {m['colour']} {m['shape']}", []).append((stem, m))
        for gi, (g, items) in enumerate(groups.items()):
            new = any(stem not in reviewed for stem, _ in items)
            body.append(f'<h3>{html.escape(g)}{" (neu)" if new else ""} <button onclick="all_({gi},true)">alle</button>'
                        f'<button onclick="all_({gi},false)">keine</button></h3>')
            for stem, m in items:
                d = where(stem)
                if d is None:
                    continue
                keep = (d == shown) if stem in reviewed else default_keep
                body.append(f'<label class="t"><input type="checkbox" name="{html.escape(stem)}" data-g="{gi}"'
                            f'{" checked" if keep else ""}><img src="img/{html.escape(stem)}.jpg" loading="lazy">'
                            f'<span>t{int(m["tilt_deg"])} r{int(m["roll_deg"])}</span></label>')
        return (REVIEW_PAGE % {'label': html.escape(label), 'body': '\n'.join(body)}).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith('/img/'):
                stem = Path(self.path[5:]).stem
                d = where(stem)
                if d is None:
                    self.send_error(404)
                    return
                data = (d / f'{stem}.jpg').read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.end_headers()
                self.wfile.write(data)
                return
            data = page()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            keep, moved = set(req.get('keep', [])), [0, 0]
            hidden.mkdir(parents=True, exist_ok=True)
            known = {stem for stem, _ in metas}
            for stem in req.get('all', []):
                if stem not in known:
                    continue
                src = where(stem)
                dst = shown if stem in keep else hidden
                if src is not None and src != dst:
                    (src / f'{stem}.jpg').rename(dst / f'{stem}.jpg')
                    moved[dst == hidden] += 1
            reviewed.update(s_ for s_ in req.get('all', []) if s_ in known)
            rfile.parent.mkdir(exist_ok=True)
            rfile.write_text(json.dumps({'time': datetime.now().isoformat(timespec='seconds'), 'reviewed': sorted(reviewed),
                                         'keep': sorted(k for k in keep if k in known)}, indent=1))
            msg = (f'gespeichert: {len(keep)} behalten, {moved[1]} nach crops_hidden verschoben, '
                   f'{moved[0]} zurueckgeholt').encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write(msg)

    srv = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'{len(metas)} crops of "{label}". Open http://localhost:{port} on the laptop (from the Mac: ssh -N -L '
          f'{port}:localhost:{port} intel@<robot-laptop-ip>, then the same address). Ctrl+C ends.', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()


if __name__ == '__main__':
    main()
