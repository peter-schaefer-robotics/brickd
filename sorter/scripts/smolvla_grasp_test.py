#!/usr/bin/env python3
"""Grasp test of a path A SmolVLA checkpoint on the real arm: the policy takes over above a brick, as in training.

    ~/grasp                     # dry run: finds the brick, moves above it, predicts once, parks
    ~/grasp --go                # the policy grasps
    ~/grasp -c s4 --go          # the simulation-trained grasp_release_smolvla_v4: hand camera 256x192 only, radians,
                                # prompt "grasp the brick below the gripper" (sim-to-real try)
    ~/grasp -c f6000 --go       # another checkpoint: f4000 (default), f6000, u6000 or a path
    ~/grasp --go --offset-cm 2  # start 2 cm off the brick in a random direction: how far does the policy correct?
    ~/grasp --go --shift-cm 0.5 -1   # take out a constant start error once seen (cm; x away from the base, y left)
    ~/grasp --teleop --go       # position the follower with the leader arm instead, as when recording
    ~/grasp --selftest          # loads the policy, times predictions; no camera, no arm

(~/grasp is a link to ~/smolvla_grasp_test.py; ~/ik_start.py alone shows what the top camera finds.)

--selftest loads the policy and times a few predictions on blank images; no camera, no arm.
Per trial, from the rest pose: lay ONE brick 20-35 cm in front of the base (nothing else colourful there), Enter. The
top camera finds it (ik_start.py: the colleague's top homography, colour and size; picture in the trial's folder),
the prompt comes from what it sees (or from a brick named on the command line, e.g. ~/grasp orange 2x2 --go), and
after a second Enter the arm moves up in front (the loading pose), above the brick and down to where the training's
grasp pieces start: 4.3 cm high for the policies trained on the recordings, 5.5 cm over the brick's top for the
simulation's; tool down, jaws across the brick. With --teleop the LEADER positions the follower instead: it follows
(slowly until it has caught up) until its open jaws are right above the brick, at the start height (shown live), and
Enter holds it there. The policy then sees the raw top (1280x720) and hand (640x480) images, the joint state and the
prompt, predicts 50 actions and the arm follows the first --horizon of them at 30 Hz, then it predicts again. It
stops when the gripper has been closing for --after-close s (the lift), or after --max-seconds. You answer whether
it got the brick; the arm goes up to the loading pose, Enter opens the gripper, and it parks in the rest pose (the
only place where the torque goes off) for the next trial. Without --go it predicts once from the held pose and
prints the planned motion; the arm only holds still, and parks slowly when you quit.

Safety as in station_shots.py (same driver, kinematics and calibration): every step clamped to --max-step-deg and
the calibrated range, a floor guard (--floor-cm, -1 cm: the recorded grasps reach -0.6 cm on this kinematics, so the
runner's 0.5 cm stopped the descent and froze all joints), torque limited, Ctrl+C parks the arm. Studio must not use
the arm or cameras.
Log: ~/so101-data/grasp_tests/<date>.csv (a line per trial, plus its first top frame) and per trial
<date>/<time>_t<n>/steps.csv (per step: the policy's action, the command sent, the measured joints, floor hold,
gripper height; the hand image's age per prediction) with the images each prediction saw.
"""
import argparse
import csv
import json
import os
import signal
import threading
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import station_shots as ss  # noqa: E402  (re-starts with ~/so101-vla-env's Python if needed)
import ik_start as iks  # noqa: E402
import arm_view as av  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from so101_real_deploy import JOINTS, LEADER_SERIAL, map_leader_to_follower_ticks  # noqa: E402

TOP_SERIAL = '349222060289'
MODELS = Path.home() / 'so101-models'
SHORT = {'f4000': 'peter_smolvla_pathA_filtered_step4000', 'f6000': 'peter_smolvla_pathA_filtered_step6000',
         'u6000': 'peter_smolvla_pathA_unfiltered_step6000', 's4': 'peter_smolvla_sim_grasp_release_v4'}
SIM_PROMPT = 'grasp the brick below the gripper'
# Where the grasp pieces start, as gripper height on this script's readout (the runner's kinematics, the recording
# calibration): the 103 recorded grasps 3.0-5.3 cm (middle half), median 4.3; the lowest point of a grasp median 0.3.
START_REAL = 'recorded starts: 3-5.5 cm, typically 4.3'
START_SIM = 'simulation starts 5.5 cm over the brick top: about 7.5 cm for a Duplo brick'
GRIP_START = 28.0  # gripper opening at the start (m100): the recorded grasps start at 26 (median), the leader's open ~32
# Survey pose (m100: pan, lift, elbow, wrist flex, roll): turned away from the top camera (to the robot's right) and
# high, gripper at about (7, -18, 37) cm: seen from the camera, no part of the arm lies over the table x 12-40 cm,
# y -15..15 cm (the rest pose's gripper lies there at 2.9 cm and hides bricks behind it). Reached through the
# loading pose; the way between the two stays 12.9 cm above the table or higher.
SURVEY = np.array([60.0, -60.0, 40.0, 0.0, -2.1])
# where the recorded grasps were (gripper frame when the leader closed, middle half): x 24.8-31.7 cm out from the base's
# turning axis, y -4.5..3.1 cm; nearer the base the arm's pose is outside what the policy saw (trials at x 16-20 failed)
TRAIN_AREA = 'x 23-33 cm from the base\'s turning axis, at most 6 cm to the side'
# where the simulation-trained s4 grasps well (sort run 2026-12-05 22:39-22:59, 30 tries): x 21-28 cm, |y| <= 6.5 cm
# 14 of 17 held; outside 6 of 13 (x >= 29: 3 of 7, the start is often out of reach with the tool near vertical)
S4_AREA = 'x 21-28 cm from the base\'s turning axis, at most 6.5 cm to the side'
SIM_GRIP = (-0.17, 1.745)  # the simulator's gripper joint range (rad), laid linearly onto the real 0..100:
#                            the operators' open 32-35 -> 0.45-0.50 rad (the sim's grasp opening 0.45), closed 0-2 -> -0.13
# Tick of the simulator's joint zero: the runner's FK convention (the same menagerie so101.xml; its gripper lies on the
# real jaws, and the IK start solves in it). The middle of the calibrated range ('mid', --sim-zero mid), used before,
# is 6.5 deg (pan), 6.7 deg (elbow), 3.8 deg (wrist flex) off and put every target of the simulation policy
# (+2.6, -1.9, +1.4) cm off (the sim-smolvla-test session, offline on the 20:53 trials).
SIM_ZERO = 2047.0
SIM_CLOSE = 22.0       # the simulation counts a gripper command under grasp_open - 0.2 rad (21.9 here) as gripping,
#                        then closes fully (pipeline.py); s4 commands only 14-22 at the bottom
SIM_GRIP_START = 32.0  # the simulation's start opening, 0.45 rad
SIM_CLOSE_Z = 2.0      # cm: close fully only this low (the simulation grips at 0.8-1.3 cm; higher up the closed
#                        jaws would come down on the brick)
SIM_HORIZON = 20       # actions per chunk in the simulation (its PolicyRunner: n_action_steps 20)
GRIP_HOLDING = 6.0     # measured gripper (m100) above this after the lift: a brick is in the jaws (2x2 ~17, 1x2 ~9.5)
GRIP_ON_BRICK = 25.0   # ... and below this (open jaws read 30-40)
MAX_TRIES = 3          # grasps per brick (counted by where it lies) before it is skipped
RESCUE_Z, RESCUE_S = 2.0, 1.5   # cm, s: the policy has held the jaws this low this long without closing: close by script
SCRIPT_GRASP_Z = 0.007  # m: --scripted closes the gripper frame here (the simulation's teacher: 12 mm under a brick's top)
# Sorting (--sort): carry the brick to a plate and release it there with the policy's own release skill
SIM_RELEASE_PROMPT = 'release the brick into the box'   # the simulation's release prompt
SIM_CARRY, REAL_CARRY = 0.14, 0.10   # m: the simulation releases from its carry height (CARRY_HEIGHT 0.14)
PLATE_BIN = {'pink': 'pink', 'cyan': 'blue', 'green': 'green'}   # plate colour -> the recordings' bin name
BIN_OF_BRICK = {'green': 'green', 'blue': 'cyan'}                # brick colour -> plate (others: pink)


def sim_zero(lo, hi):
    return (lo + hi) / 2 if SIM_ZERO == 'mid' else SIM_ZERO


def m100_to_sim(m, cal):
    """Real normalised units -> the simulator's radians: ticks from the calibration, zero at SIM_ZERO; the gripper
    laid linearly onto its joint range."""
    out = np.zeros(6, np.float32)
    for i, j in enumerate(JOINTS[:5]):
        lo, hi = float(cal[j]['range_min']), float(cal[j]['range_max'])
        out[i] = ((m[i] + 100) / 200 * (hi - lo) + lo - sim_zero(lo, hi)) * 2 * np.pi / 4096
    out[5] = SIM_GRIP[0] + m[5] / 100 * (SIM_GRIP[1] - SIM_GRIP[0])
    return out


def sim_to_m100(r, cal):
    out = np.zeros(6, np.float32)
    for i, j in enumerate(JOINTS[:5]):
        lo, hi = float(cal[j]['range_min']), float(cal[j]['range_max'])
        out[i] = ((r[i] * 4096 / (2 * np.pi) + sim_zero(lo, hi)) - lo) / (hi - lo) * 200 - 100
    out[5] = (r[5] - SIM_GRIP[0]) / (SIM_GRIP[1] - SIM_GRIP[0]) * 100
    return out


def hw_of(shape):
    """(height, width) of an image feature stored as (C, H, W) or (H, W, C)."""
    shape = tuple(int(s) for s in shape)
    return shape[:2] if shape[-1] in (1, 3, 4) and shape[0] not in (1, 3, 4) else shape[1:3]


def checkpoint_path(name):
    for c in (Path(os.path.expanduser(name)), MODELS / SHORT.get(name, name), MODELS / f'peter_smolvla_pathA_{name}'):
        if (c / 'config.json').exists():
            return str(c)
    raise SystemExit(f'no checkpoint "{name}": use f4000, f6000, u6000 or a folder with config.json')


def prompt_for(words):
    """'red 2x2' -> 'pick up the red 2x2 brick' (as in training); a full 'pick up ...' stays as it is."""
    text = ' '.join(words).strip()
    if text.startswith('pick up'):
        return text
    if not text.endswith(('brick', 'plate', 'slope')):
        text += ' brick'
    return f'pick up the {text}'


class Policy:
    """A LeRobot policy checkpoint (as lerobot-train writes it), loaded the way the lab's runner does."""

    def __init__(self, path, device, cal):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        # OpenVINO backend (opt-in): SO101_POLICY_BACKEND=openvino (or --backend openvino) runs
        # <checkpoint>/openvino/model.xml, the policy's action sampling exported with flow noise as an input
        # (sorter's modal_export.py, or scripts/smolvla_ov_export.py on the laptop), on SO101_OV_DEVICE (GPU) at
        # SO101_OV_PRECISION (default f32; f16 is what the chain and ~/sort_demo run for s4: 0.007 max error on 24
        # real frames, 51 ms vs 143 ms PyTorch XPU; openvino#40374 reports GPU f16 wrong for another SmolVLA on
        # Panther Lake, so check each new IR first). Pre- and post-processing stay LeRobot's. Anything else, or no IR
        # next to the checkpoint: PyTorch as before.
        self.ov = None
        ir = Path(path) / 'openvino' / 'model.xml'
        if os.environ.get('SO101_POLICY_BACKEND', '').lower() == 'openvino' and ir.exists():
            device = 'cpu'  # LeRobot's processors run on the CPU; the IR runs on the OpenVINO device
        if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            device = 'cpu'
        self.device, self.bf16 = device, device in ('xpu', 'cuda')
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        if os.environ.get('SO101_POLICY_BACKEND', '').lower() == 'openvino' and ir.exists():
            import openvino as ov
            ov_dev = os.environ.get('SO101_OV_DEVICE', 'GPU')
            prec = os.environ.get('SO101_OV_PRECISION', 'f32')
            cache = os.path.expanduser(os.environ.get('SO101_OV_CACHE', '~/so101-bench/ov_cache'))
            compiled = ov.Core().compile_model(str(ir), ov_dev, {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': prec,
                                                                 'CACHE_DIR': cache})
            self.ov = compiled.create_infer_request()
            # each input port has several names (the export set the LeRobot key; get_any_name may return another)
            known = set(self.cfg.image_features) | {'observation.state', 'observation.language.tokens',
                                                    'observation.language.attention_mask', 'flow_noise'}
            ports = {next(n for n in p.get_names() if n in known): p for p in compiled.inputs}
            self.ov_names = list(ports)
            self.ov_len = {n: p.get_partial_shape()[-1].get_length() for n, p in ports.items()}
            self.ov_noise = ports['flow_noise'].get_partial_shape().to_shape()
            self.ov_rng = np.random.default_rng()
            self.device, self.bf16 = f'OpenVINO {ov_dev} {prec}', False
            self.policy = None
        else:
            self.policy = get_policy_class(self.cfg.type).from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.cfg, pretrained_path=path,
                                                       preprocessor_overrides={'device_processor': {'device': device}})
        keys = list(self.cfg.image_features)  # trained with top -> camera1, hand -> camera2
        top = [k for k in keys if k.endswith(('camera1', '.top'))]
        hand = [k for k in keys if k.endswith(('camera2', '.hand', '.wrist'))]
        if not hand:
            raise SystemExit(f'no hand camera input in {keys}')
        self.keys = [top[0] if top else None, hand[0]]
        # picture size per camera: the simulation runs store (C, H, W), the real ones (H, W, C) as in the dataset's
        # info (reading those as C, H, W squeezed every picture to 3 px wide: the policy saw nothing in the first tests)
        self.hw = {k: hw_of(self.cfg.image_features[k].shape) for k in keys}
        # trained in the simulator: hand camera only, 256x192, joints in radians
        self.sim = not top and self.hw[hand[0]] == (192, 256)
        self.cal = cal

    def chunk(self, top, hand, state, prompt):
        imgs = {k: im for k, im in zip(self.keys, (top, hand)) if k}
        if self.sim:
            state = m100_to_sim(state, self.cal)
        batch = {'observation.state': torch.as_tensor(state, dtype=torch.float32), 'task': prompt}
        for k, im in imgs.items():
            h, w = self.hw[k]
            if im.shape[:2] != (h, w):
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            batch[k] = torch.as_tensor(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        batch = self.pre(batch)
        if self.ov is not None:
            feed = {}
            for name in self.ov_names:
                if name == 'flow_noise':
                    feed[name] = self.ov_rng.standard_normal(tuple(self.ov_noise)).astype(np.float32)
                    continue
                v = batch[name]
                v = v.cpu().numpy()
                if name.startswith('observation.language') and v.shape[-1] < self.ov_len[name]:  # IR: fixed length
                    v = np.pad(v, [(0, 0)] * (v.ndim - 1) + [(0, self.ov_len[name] - v.shape[-1])])
                feed[name] = v.astype(np.float32) if v.dtype == np.float64 else v
            out = torch.from_numpy(np.asarray(self.ov.infer(feed)[0]).copy())
            out = self.post(out)
        else:
          with torch.inference_mode():
            if self.bf16:
                with torch.autocast(self.device, dtype=torch.bfloat16):
                    out = self.policy.predict_action_chunk(batch)
            else:
                out = self.policy.predict_action_chunk(batch)
          out = self.post(out)
        out = out.float().cpu().numpy() if hasattr(out, 'cpu') else np.asarray(out, np.float32)
        out = out.reshape(-1, out.shape[-1])[:, :6]
        return np.array([sim_to_m100(x, self.cal) for x in out]) if self.sim else out


class Cameras:
    """Top RealSense colour 1280x720 and the hand camera 640x480, RGB, as Studio recorded them.

    The hand camera is read all the time in a thread and grab() waits for a frame read after it was called. Reading
    it only on demand (as before) returned what the V4L2 queue had kept from before the last chunk: the policy saw
    the hand view of up to a second earlier next to the current joints. hand_age_ms is the age of the returned hand
    frame from the driver's timestamp (None if the driver gives none)."""

    def __init__(self):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(TOP_SERIAL)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
        self.pipe.start(cfg)
        self.cfg = cfg
        self.hand = cv2.VideoCapture(ss.find_hand_video(), cv2.CAP_V4L2)
        self.hand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.hand.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.hand.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latest, self.cond, self.running = (None, 0.0, 0.0), threading.Condition(), True
        self.hand_age_ms = None
        self.reader = threading.Thread(target=self._read_hand, daemon=True)
        self.reader.start()
        for _ in range(30):
            self.grab()

    def _read_hand(self):
        while self.running:
            ok, frame = self.hand.read()
            if not ok:
                time.sleep(0.01)
                continue
            stamp = self.hand.get(cv2.CAP_PROP_POS_MSEC)  # V4L2 buffer time, CLOCK_MONOTONIC, ms
            with self.cond:
                self.latest = (frame, time.monotonic(), stamp)
                self.cond.notify_all()

    def top_frame(self):
        """The next top frame. The RealSense once stopped delivering (21:45, 'Frame didn't arrive within 3000'): wait
        again, then restart its stream once, before giving up."""
        for attempt in range(3):
            try:
                return np.asanyarray(self.pipe.wait_for_frames(3000).get_color_frame().get_data()).copy()
            except RuntimeError as ex:
                print(f'  (top camera: {ex}; {"restarting its stream" if attempt == 1 else "waiting again"})', flush=True)
                if attempt == 1:
                    try:
                        self.pipe.stop()
                    except RuntimeError:
                        pass
                    time.sleep(1.0)
                    self.pipe.start(self.cfg)
        raise RuntimeError('the top camera gives no picture (waited twice, restarted once): check its cable')

    def grab(self):
        t0 = time.monotonic()
        for _ in range(2):  # RealSense hands out its latest frame set; the second one is new
            top = self.top_frame()
        with self.cond:
            fresh = self.cond.wait_for(lambda: self.latest[1] > t0, timeout=1.0)
            hand, _, stamp = self.latest
        if not fresh or hand is None:
            raise RuntimeError('hand camera gives no picture')
        self.hand_age_ms = round(time.monotonic() * 1000 - stamp) if stamp and stamp > 0 else None
        return top, cv2.cvtColor(hand, cv2.COLOR_BGR2RGB)

    def close(self):
        self.running = False
        self.reader.join(timeout=1.0)
        self.pipe.stop()
        self.hand.release()


class Leader:
    """The leader arm (passive, torque off), mapped onto the follower's calibrated ranges as Studio's teleop does."""

    def __init__(self, calib):
        self.bus = ss.SafeSTS3215(ss.find_serial_port(LEADER_SERIAL, '/dev/ttyACM0'))
        self.bus.disable_torque_all()
        self.cal = json.loads(Path(calib).read_text())

    def target(self, follower_cal):
        return map_leader_to_follower_ticks(self.bus.read_positions_ticks(), self.cal, follower_cal)


def teleop_until_enter(arm, leader, hz, max_step_deg, hint=''):
    """The follower follows the leader until Enter; at 1 deg per step until it has caught up (within 5 deg). Shows
    the gripper's height twice a second (the runner's kinematics, 0 = about the table)."""
    done = threading.Event()
    threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
    caught_up, n = False, 0
    while not done.is_set():
        t0 = time.time()
        target = leader.target(arm.kin.cal)
        caught_up = caught_up or np.abs(target - arm.cmd).max() / ss.TICKS_PER_DEG < 5
        safe, _ = arm.kin.filter_safe_ticks(arm.cmd, target, max_step_deg if caught_up else 1.0)
        arm.bus.write_goal_positions_ticks(safe)
        arm.cmd = safe
        n += 1
        if n % max(1, int(hz / 2)) == 0:
            z = float(arm.kin.fk_xyz(arm.present())[2]) * 100
            print(f'\r  gripper height {z:4.1f} cm   {hint}   ', end='', flush=True)
        time.sleep(max(0.0, 1.0 / hz - (time.time() - t0)))
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('brick', nargs='*', help='colour and shape, e.g. red 2x2 (asked before each trial if left out)')
    p.add_argument('-c', '--checkpoint', default='f4000', help='f4000 (default), f6000, u6000 or a path')
    p.add_argument('--go', action='store_true', help='move the arm (default: dry run)')
    p.add_argument('--selftest', action='store_true', help='load the policy and time predictions only')
    p.add_argument('--device', default='xpu')
    p.add_argument('--backend', choices=('torch', 'openvino'),
                   help='policy runtime (default: $SO101_POLICY_BACKEND, else torch). openvino needs <checkpoint>/openvino/'
                        'model.xml (scripts/smolvla_ov_export.py); without one the policy runs on PyTorch')
    p.add_argument('--ov-device', help='OpenVINO device for --backend openvino (default $SO101_OV_DEVICE, else GPU)')
    p.add_argument('--ov-precision', choices=('f16', 'f32'),
                   help='OpenVINO inference precision (default $SO101_OV_PRECISION, else f32)')
    p.add_argument('--horizon', type=int, default=None,
                   help='actions executed per prediction (default 25; 20 for a simulation-trained policy, as there)')
    p.add_argument('--max-seconds', type=float, default=10.0)
    p.add_argument('--after-close', type=float, default=2.0, help='keep going this long after the gripper closes')
    p.add_argument('--hz', type=float, default=30.0)
    p.add_argument('--max-step-deg', type=float, default=4.0, help='per control step (30 Hz: 120 deg/s at most)')
    p.add_argument('--torque-pct', type=int, default=60)
    p.add_argument('--floor-cm', type=float, default=-1.0,
                   help='floor guard: hold the arm where the gripper would go below this height (the runner\'s '
                        'kinematics). Its 0.5 cm stopped the descent: the recorded grasps go down to -0.6, median 0.3')
    p.add_argument('--calib', type=Path, default=Path.home() / 'so101-lab/calibration/latest_follower_arm.json')
    p.add_argument('--leader-calib', type=Path, default=Path.home() / 'so101-lab/calibration/latest_leader_arm.json')
    p.add_argument('--teleop', action='store_true', help='position the follower with the leader arm instead of by IK')
    p.add_argument('--teleop-step-deg', type=float, default=3.0, help='follower speed limit while following the leader')
    p.add_argument('--shift-cm', type=float, nargs=2, default=[0.0, 0.0], metavar=('X', 'Y'),
                   help='IK start: move the start by this much (cm; x away from the base, y to its left) to take out a '
                        'constant error once seen')
    p.add_argument('--offset-cm', type=float, default=0.0,
                   help='IK start: this far off the brick in a random direction (to measure how far the policy corrects)')
    p.add_argument('--brick-height-mm', type=float, default=19.2, help='Duplo brick 19.2, plate 9.6')
    p.add_argument('--map', default='fitted', choices=('fitted', 'refit', 'old'),
                   help='top camera -> table: fitted = to the 78 recorded grasps (ik_teacher, 6 mm; default), refit = the '
                        '09:46 homography in today\'s joint readings, old = the 09:46 homography as it is (53 mm off)')
    p.add_argument('--view-port', type=int, default=8790, help='web view port on the laptop (0 = none)')
    p.add_argument('--sim-zero', default='2047', choices=('2047', 'mid'),
                   help='joint zero handed to a simulation-trained policy: tick 2047 (default, the FK convention) or the middle of the calibrated range')
    p.add_argument('--no-survey', action='store_true',
                   help='look for the brick from the rest pose (its lying gripper hides some table) instead of the survey pose')
    p.add_argument('--trials', type=int, default=10, help='IK mode: stop after this many trials (Ctrl+C any time)')
    p.add_argument('--scripted', action='store_true',
                   help='fallback without a policy: IK straight down, close, up; scripted release (same loop, same sorting)')
    p.add_argument('--release', default='policy', choices=('policy', 'script'),
                   help='--sort: release by the policy (falls back to script after 2 failures) or always by script')
    p.add_argument('--any-zone', action='store_true',
                   help='s4: also try bricks outside its work zone (x 21-28 cm, at most 6.5 cm to the side); by default '
                        'they are named once ("please move") and left alone')
    p.add_argument('--no-rescue-close', action='store_true',
                   help='never close by script when the policy hovers low without closing (for comparing policies)')
    p.add_argument('--sort', action='store_true',
                   help='after a grasp carry the brick to a plate and release it there with the policy (end to end)')
    p.add_argument('--bin', default='colour', choices=('colour', 'pink', 'cyan', 'green'),
                   help='--sort: the plate (colour: green -> green, blue -> cyan, others -> pink)')
    p.add_argument('--no-settle', action='store_true',
                   help='do not hold the arm still while the jaws close (the policy lifts while closing: bricks slipped)')
    p.add_argument('--no-centre', action='store_true',
                   help='hand the start over as the camera map puts it, without centring the brick on the hand picture')
    p.add_argument('--xml', type=Path, default=Path.home() / 'so101-lab/assets/so101/menagerie/so101.xml')
    p.add_argument('--log', type=Path, default=Path.home() / f'so101-data/grasp_tests/{datetime.now():%Y-%m-%d}.csv')
    a = p.parse_args()
    global SIM_ZERO
    SIM_ZERO = 'mid' if a.sim_zero == 'mid' else 2047.0

    a.checkpoint = checkpoint_path(a.checkpoint)
    prompt = prompt_for(a.brick) if a.brick else ''
    for key, val in (('SO101_POLICY_BACKEND', a.backend), ('SO101_OV_DEVICE', a.ov_device), ('SO101_OV_PRECISION', a.ov_precision)):
        if val:  # the flags override the environment (the chain sets its defaults there); unset: as before
            os.environ[key] = val
    t0 = time.time()
    pol = Policy(a.checkpoint, a.device, json.loads(a.calib.read_text()))
    a.horizon = a.horizon or (SIM_HORIZON if pol.sim else 25)
    if pol.sim:
        prompt = SIM_PROMPT
        print(f'simulation-trained policy: hand camera only, radians, prompt "{prompt}"')
    print(f'policy {pol.cfg.type} on {pol.device} (bf16 {pol.bf16}), cameras {pol.keys}, loaded in {time.time() - t0:.1f} s')
    if a.selftest:
        top, hand = np.zeros((720, 1280, 3), np.uint8), np.zeros((480, 640, 3), np.uint8)
        times = []
        for _ in range(4):
            t = time.time()
            acts = pol.chunk(top, hand, ss.REST.astype(np.float32), prompt or 'pick up the red 2x2 brick')
            times.append(time.time() - t)
        print(f'chunk {acts.shape}, prediction time first {times[0]:.2f} s, then {np.mean(times[1:]):.2f} s; '
              f'first action {np.round(acts[0], 1)}')
        return

    arm = ss.Arm(a)
    arm.kin.floor_z_m = a.floor_cm / 100
    hint = START_SIM if pol.sim else START_REAL
    leader = Leader(a.leader_calib) if a.teleop else None
    cams = Cameras()
    vs, views = None, {}
    if not a.teleop:
        solver = iks.IK(arm.kin)
        K_cur, K640 = iks.color_intrinsics(cams.pipe), iks.color_intrinsics(cams.pipe, 640, 480)
        views['old'] = iks.TopView(K_cur, K640)  # the colleague's 09:46 homography
        try:
            views['refit'] = iks.TopView(K_cur, K640, iks.refit_homography(solver, json.loads(a.calib.read_text())))
        except Exception as ex:
            print(f'  (no refit of the 09:46 homography: {ex})')
        try:
            views['fitted'] = iks.fitted_view(views['old'])
        except Exception as ex:
            print(f'  (no map fitted to the recorded grasps in ~/ik_teacher: {ex})')
        if a.map not in views:
            sys.exit(f'map "{a.map}" not available, only: {", ".join(views)}')
        view = views[a.map]
        print(f'IK start on the {a.map} map ({", ".join(views)} available); '
              f'start {"5.5 cm over the brick top" if pol.sim else "4.3 cm high (recorded starts)"}'
              + (f', shifted {a.shift_cm} cm' if any(a.shift_cm) else '')
              + (f', {a.offset_cm} cm off in a random direction' if a.offset_cm else ''), flush=True)
        if a.view_port:
            try:
                vs = av.ViewServer(a.view_port)
                print(f'web view: http://localhost:{a.view_port} on the laptop (from the Mac: ssh -N -L '
                      f'{a.view_port}:localhost:{a.view_port} intel@<laptop>, then the same address)', flush=True)
            except OSError as ex:
                print(f'  (no web view: {ex})')

    def fk_path(acts):
        return [arm.kin.fk_xyz(arm.kin.m100_to_ticks(x)) for x in acts]
    rng = np.random.default_rng()
    a.log.parent.mkdir(parents=True, exist_ok=True)
    new = not a.log.exists()
    trial, missed, records = 0, [], []
    release_state = {'mode': 'script' if a.scripted else a.release, 'policy_fails': 0}
    exhausted_said, unreach_key = False, None  # say each 'tried out' / 'out of reach' state once, not every 3 s
    area = S4_AREA if pol.sim and not a.scripted else TRAIN_AREA
    in_area = ((lambda x_, y_: 0.21 <= x_ <= 0.28 and abs(y_) <= 0.065) if pol.sim and not a.scripted
               else (lambda x_, y_: 0.23 <= x_ <= 0.33 and abs(y_) <= 0.06))
    zone_only = pol.sim and not a.scripted and not a.any_zone  # s4 held 14 of 17 inside its zone, 6 of 13 outside
    survey = not a.teleop and not a.no_survey  # look for the brick from the survey pose, not from rest
    centre = not a.teleop and not a.no_centre and (not pol.sim or a.scripted)  # centre the start on the hand picture
    at_survey = False
    close_thr = SIM_CLOSE if pol.sim else 10.0  # gripper command that counts as closing
    g0 = SIM_GRIP_START if pol.sim else GRIP_START  # opening at the start
    now = arm.kin.ticks_to_m100(arm.present())
    if np.abs(now[:5] - ss.REST[:5]).max() > 15:
        sys.exit(f'Start from the rest pose (now {np.round(now, 1)}): park the arm first, e.g. with station_shots.py q.')

    settle = not a.no_settle
    rescue = not a.no_rescue_close and not a.scripted
    settle_thr = SIM_CLOSE if pol.sim else 20.0  # the jaws start closing (real data: open ~26-34, closed ~1)
    settle_z = SIM_CLOSE_Z if pol.sim else 3.0   # cm: only this low, never in the air

    def plates_in(top_rgb):
        """The plates (the IK teacher's colour test) as table polygons: [{colour, xy (centre), poly}]."""
        try:
            import ik_teacher_lib as itl  # on the path once the fitted map is loaded (~/ik_teacher)
        except ImportError:
            return []
        out = []
        for pl in itl.find_plates(cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR))[0]:
            pts = pl['hull'].reshape(-1, 2).astype(np.float64)
            if hasattr(view, 'map'):
                poly = view.map.xy(pts)
            else:
                q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), view.H_td).reshape(-1, 2)
                poly = np.array([view.to_xy(u, v) for u, v in q])
            out.append(dict(colour=pl['colour'], xy=poly.mean(0), poly=poly.astype(np.float32)))
        return out

    def in_plate(xy, plates_, margin=0.02):
        return any(cv2.pointPolygonTest(pl['poly'].reshape(-1, 1, 2), (float(xy[0]), float(xy[1])), True) > -margin
                   for pl in plates_)

    def wait_for_brick():
        """One brick lying still outside the plates: found twice 1 s apart within 5 mm (a hand that still places it
        moves). Returns the bricks, the picture, the table view and the plates."""
        last, since, said = None, None, False
        while True:
            top_ = cams.grab()[0]
            try:
                found, td_, _ = iks.find_bricks(top_, view, a.brick_height_mm / 1000)
            except RuntimeError as ex:  # the fitted map's drift check: the camera moved too far
                if not said:
                    print(f'  {ex} (try --map refit)', flush=True)
                    said = True
                found, td_ = [], None
            plates_ = plates_in(top_) if found else []
            found = [b_ for b_ in found if not in_plate(b_['xy'], plates_)]
            if found:
                xy = found[0]['xy']
                if last is not None and np.linalg.norm(xy - last) < 0.005:
                    if time.time() - since >= 1.0:
                        return found, top_, td_, plates_
                else:
                    last, since = xy, time.time()
            else:
                last = None
            time.sleep(0.3)

    def grip_settle(max_s=0.8):
        """Hold the arm where it is, shut the jaws and wait until they stop (on the brick or empty). The policy lifts
        while it closes; bricks held by half-closed jaws slipped out (21:49 and 21:50, gripper 17 -> 2 while lifting)."""
        cmd = arm.cmd.copy()
        cmd[5] = arm.kin.m100_to_ticks(np.r_[np.zeros(5), ss.GRIP_CLOSED])[5]
        arm.bus.write_goal_positions_ticks(cmd)
        arm.cmd = cmd
        t0, prev, still = time.time(), None, 0
        while time.time() - t0 < max_s:
            time.sleep(1.0 / a.hz)
            g = float(arm.kin.ticks_to_m100(arm.present())[5])
            still = still + 1 if prev is not None and abs(g - prev) < 0.5 else 0
            prev = g
            if still >= 3 and time.time() - t0 > 0.25:
                break
        return prev if prev is not None else float('nan')

    def set_down(xy, z_grip):
        """Put the held brick back near where it lay (up to 1.5 cm off, inside the recorded grasp area), let go
        6 mm above where it was gripped, and go up again."""
        lo_xy, hi_xy = ([0.22, -0.05], [0.27, 0.05]) if pol.sim else ([0.24, -0.05], [0.31, 0.05])  # s4 grasps at x 21-27
        xy = np.clip(np.asarray(xy, float) + rng.uniform(-0.015, 0.015, 2), lo_xy, hi_xy)
        jaw = solver.pose(arm.cmd)[1][:, 2]
        z_drop = max((z_grip if z_grip is not None else 0.5) / 100 + 0.006, 0.010)
        hi, _ = solver.solve(np.r_[xy, 0.08], jaw, arm.cmd, vertical=0.02)
        lo, _ = solver.solve(np.r_[xy, z_drop], jaw, hi)
        hi[5] = lo[5] = arm.cmd[5]
        arm.move(hi, 1.2)
        arm.move(lo, 0.8)
        lo[5] = hi[5] = arm.ticks(ss.LOAD, ss.GRIP_OPEN)[5]
        arm.move(lo, 0.4)
        arm.move(hi, 0.6)

    def scripted_grasp(plan_):
        """--scripted (the fallback without a policy): from the start straight down to SCRIPT_GRASP_Z, close held still,
        up to 6 cm. Returns the gripper frame's height (cm) where it closed."""
        xy, jaw, q = plan_['target'][:2], plan_['jaw'], arm.cmd.copy()
        for z in np.linspace(float(arm.kin.fk_xyz(q)[2]), SCRIPT_GRASP_Z, 5)[1:]:
            nq, _ = solver.solve(np.r_[xy, z], jaw, q)
            nq[5] = q[5]
            arm.move(nq, 0.35)
            q = nq
        arm.hold_at(q, tries=2)
        g = grip_settle()
        zc = float(arm.kin.fk_xyz(arm.present())[2]) * 100
        up, _ = solver.solve(np.r_[xy, 0.06], jaw, arm.cmd)
        up[5] = arm.cmd[5]
        arm.move(up, 0.8)
        print(f'    scripted grasp: closed at {zc:.1f} cm, jaws at {g:.0f}', flush=True)
        return zc

    def summary():
        if not records:
            return
        n_ok = sum(r['got'] for r in records)
        bricks_ = {}
        for r in records:  # one brick per spot (2 cm)
            key = next((k for k in bricks_ if np.linalg.norm(np.subtract(k, r['xy_cm'])) < 2.0), tuple(r['xy_cm']))
            bricks_.setdefault(key, []).append(r)
        done = sum(any(r['got'] for r in rs) for rs in bricks_.values())
        rel = [r['sorted'] for r in records if r['sorted'] and ' plate, ' in r['sorted']]
        print(f"\nSummary: {len(records)} grasps, {n_ok} held ({n_ok / len(records):.0%} per try); {done} of {len(bricks_)} "
              f"bricks taken within {MAX_TRIES} tries; rescue closes {sum(r['rescued'] for r in records)}; "
              f"releases {len(rel)} ({sum('policy' in x for x in rel)} by the policy, {sum('script' in x for x in rel)} by script)")
        for r in records:
            print(f"  {r['trial']:>2} {r['brick']:<11} at {r['xy_cm']} cm: {'held' if r['got'] else 'missed':<6} "
                  f"{'(rescue close) ' if r['rescued'] else ''}{r['sorted'] or ''}")
        out = a.log.parent / f"{a.log.stem}_summary_{datetime.now():%H%M%S}.json"
        out.write_text(json.dumps(dict(checkpoint=Path(a.checkpoint).name, sort=a.sort, scripted=a.scripted,
                                       release=release_state, records=records), indent=1))
        print(f'  saved {out}', flush=True)

    def carry_and_release(brick, plates_):
        """--sort: carry the held brick to its plate at carry height (up, in to x 22.5 cm, over the plate's centre),
        then the policy's release skill as in the simulation (prompt; done when the jaws are open and it is back up);
        if it does not open within 5 s or drifts more than 7 cm off the plate, open there by script."""
        want = a.bin if a.bin != 'colour' else BIN_OF_BRICK.get(brick['colour'], 'pink')
        cands = [pl for pl in plates_ if pl['colour'] == want] or plates_
        if not cands:
            print('  no plate seen: putting the brick back instead', flush=True)
            set_down(brick['xy'], None)
            return 'no plate'
        plate = min(cands, key=lambda pl: np.linalg.norm(pl['xy'] - brick['xy']))
        top_carry = SIM_CARRY if pol.sim else REAL_CARRY
        # where to let go: the plate's centre, else (a far plate) its part nearest the base, 3.5 cm inside the rim
        poly = plate['poly'].reshape(-1, 1, 2)
        grid = [(x, y) for x in np.arange(poly[..., 0].min(), poly[..., 0].max(), 0.01)
                for y in np.arange(poly[..., 1].min(), poly[..., 1].max(), 0.01)
                if cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= 0.035]
        spots = [plate['xy']] + [np.array(p_) for p_ in sorted(grid, key=lambda p_: np.hypot(*p_))[:20]]
        found = None
        for spot in spots:
            for c in (top_carry, top_carry - 0.02, top_carry - 0.04, top_carry - 0.06):  # lower where it cannot reach high
                if solver.solve(np.r_[spot, c], None, arm.cmd, vertical=0.008)[1]['err_mm'] < 12:
                    found = (np.asarray(spot, float), c)
                    break
            if found:
                break
        if found is None:
            print(f"  the {plate['colour']} plate at {np.round(plate['xy'] * 100, 1)} cm is out of reach: putting the brick back",
                  flush=True)
            set_down(brick['xy'], None)
            return 'plate out of reach'
        drop, carry = found
        plate = dict(plate, xy=drop)  # the release targets this spot
        rprompt = SIM_RELEASE_PROMPT if pol.sim else f"put the brick in the {PLATE_BIN.get(plate['colour'], plate['colour'])} bin"
        q = arm.cmd.copy()
        here = arm.kin.fk_xyz(q)
        for pnt in (np.r_[here[:2], carry], np.r_[0.225, here[1], carry], np.r_[plate['xy'], carry]):
            nq, info = solver.solve(pnt, None, q, vertical=0.008)
            nq[5] = q[5]  # still closed
            arm.move(nq, 1.2)
            q = nq
        print(f"  over the {plate['colour']} plate at {np.round(plate['xy'] * 100, 1)} cm: release, prompt \"{rprompt}\"", flush=True)
        if vs:
            vs.note(phase=f"releasing over the {plate['colour']} plate")
        t0, how = time.time(), 'script'
        open_thr = (0.45 - 0.1 - SIM_GRIP[0]) / (SIM_GRIP[1] - SIM_GRIP[0]) * 100 if pol.sim else 25.0
        while time.time() - t0 < 5.0 and how == 'script' and release_state['mode'] == 'policy':
            top_, hand_ = cams.grab()
            acts = pol.chunk(top_, hand_, arm.kin.ticks_to_m100(arm.present()), rprompt)
            for x in acts[:a.horizon]:
                tick0 = time.time()
                safe, _ = arm.kin.filter_safe_ticks(arm.cmd, arm.kin.m100_to_ticks(x), a.max_step_deg)
                arm.bus.write_goal_positions_ticks(safe)
                arm.cmd = safe
                meas = np.asarray(arm.present(), dtype=np.float64)
                pos = arm.kin.fk_xyz(meas)
                if np.linalg.norm(pos[:2] - plate['xy']) > 0.07:
                    break  # drifting off the plate: let go by script
                if arm.kin.ticks_to_m100(meas)[5] > open_thr and pos[2] > carry - 0.03:
                    how = 'policy'
                    break
                time.sleep(max(0.0, 1.0 / a.hz - (time.time() - tick0)))
            else:
                continue
            break
        if how == 'script' and release_state['mode'] == 'policy':
            release_state['policy_fails'] += 1
            if release_state['policy_fails'] >= 2:
                release_state['mode'] = 'script'
                print('  the learned release failed twice: releasing by script from now on', flush=True)
        if how == 'script':  # open over the plate's centre
            nq, _ = solver.solve(np.r_[plate['xy'], carry], None, arm.cmd, vertical=0.008)
            nq[5] = arm.cmd[5]
            arm.move(nq, 0.8)
            nq[5] = arm.ticks(ss.LOAD, ss.GRIP_OPEN)[5]
            arm.move(nq, 0.5)
        print(f"  released into the {plate['colour']} plate ({'by the policy' if how == 'policy' else 'by script'})", flush=True)
        return f"{plate['colour']} plate, {how}"

    def hang_up(*_):  # run over ssh and the connection dropped: park as on Ctrl+C (nothing left to print to)
        sys.stdout = sys.stderr = open(os.devnull, 'w')
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, hang_up)
    try:
        while True:
            trial += 1
            arm.torque_on()  # holds where it is (rest, or the survey pose between trials)
            if survey and not at_survey:  # out of the rest pose through the loading pose, then turned away and high
                arm.move(arm.ticks(ss.LOAD, g0), 2.0)
                arm.move(arm.ticks(SURVEY, g0), 1.8)
                at_survey = True
            stamp = f'{datetime.now():%H%M%S}'
            tdir = a.log.parent / a.log.stem / f'{stamp}_t{trial}'  # this trial's pictures and logs
            tdir.mkdir(parents=True, exist_ok=True)
            if a.teleop:
                words = [] if pol.sim else input(f'\n[trial {trial}] Brick (colour shape, e.g. red 2x2){" [Enter = " + prompt + "]" if prompt else ""}: ').split()
                if words:
                    prompt = prompt_for(words)
                if not prompt:
                    print('  name the brick, e.g. red 2x2')
                    trial -= 1
                    continue
                print(f'  prompt: "{prompt}"')
                print(f'[trial {trial}] Move the LEADER: follower right above the brick, square to it, gripper open '
                      f'(leader trigger), at the start height of its training ({hint}). Enter when it is there:', flush=True)
                teleop_until_enter(arm, leader, a.hz, a.teleop_step_deg, hint)  # the follower now holds this pose
            else:
                if unreach_key is None:
                    print(f'\n[trial {trial}] waiting for one brick lying still in front of the base ({area}; '
                          'nothing else colourful there). Ctrl+C ends.', flush=True)
                bricks, top, td, plates = wait_for_brick()  # the arm is up and turned away (or parked): it hides nothing
                seen = {a.map: bricks[0] if bricks else None}
                for name, v in views.items():  # where the other maps put it, for the web view
                    if name != a.map:
                        try:
                            other = iks.find_bricks(top, v, a.brick_height_mm / 1000)[0]
                            seen[name] = other[0] if other else None
                        except Exception:
                            seen[name] = None
                offset = np.zeros(2)
                if a.offset_cm:
                    ang = rng.uniform(0, 2 * np.pi)
                    offset = a.offset_cm / 100 * np.array([np.cos(ang), np.sin(ang)])
                plan = None
                tried = lambda c: sum(np.linalg.norm(c['xy'] - f) < 0.02 for f in missed)  # misses at this spot
                left = [c for c in bricks if tried(c) < MAX_TRIES]
                if not left:
                    if not exhausted_said:
                        print(f'  every brick left had {MAX_TRIES} tries: they stay; lay new ones (Ctrl+C ends)', flush=True)
                        exhausted_said = True
                    time.sleep(3.0)
                    trial -= 1
                    continue
                exhausted_said = False
                if zone_only:  # s4: only bricks in its work zone are tried; the others are named once, not tried
                    inside = [c for c in left if in_area(*c['xy'])]
                    if not inside:
                        key = ('zone',) + tuple(sorted((round(c['xy'][0] * 100), round(c['xy'][1] * 100)) for c in left))
                        if key != unreach_key:
                            print(f'  outside the work zone ({area}), please move: '
                                  + '; '.join(iks.describe(c) for c in left), flush=True)
                        unreach_key = key
                        time.sleep(3.0)
                        trial -= 1
                        continue
                    if len(inside) < len(left) and unreach_key is None:
                        print('  not tried, outside the work zone: '
                              + '; '.join(iks.describe(c) for c in left if not in_area(*c['xy'])), flush=True)
                    left = inside
                mid = np.array([0.245, 0.0]) if pol.sim and not a.scripted else np.array([0.28, 0.0])  # s4 grasps best at x 21-28
                bricks = sorted(left, key=lambda c: (tried(c), float(np.linalg.norm(c['xy'] - mid))))  # fewest misses, then nearest its middle
                for i_b, cand in enumerate(bricks):  # the brick nearest the middle that the arm can start over
                    plan = iks.plan_start(solver, cand, pol.sim and not a.scripted, arm.ticks(ss.LOAD, g0), offset,
                                          np.array(a.shift_cm) / 100, a.brick_height_mm / 1000)
                    if plan['err_mm'] <= 10:
                        bricks = [cand] + bricks[:i_b] + bricks[i_b + 1:]
                        break
                cv2.imwrite(str(tdir / 'detect.jpg'), iks.draw(top, view, bricks, td, plan))
                if vs:
                    fmt = lambda b: f'x {b["xy"][0] * 100:.1f}, y {b["xy"][1] * 100:.1f} cm ({b["colour"]} {b["shape"]})' if b else '-'
                    vs.update(top=top, hand=None, view=view, map=a.map, bricks=seen, brick_height=a.brick_height_mm / 1000,
                              target=plan['target'] if plan else None, path=None, close_index=None,
                              gripper=arm.kin.fk_xyz(arm.present()), lines=[f'trial {trial}: brick found, arm parked'])
                    vs.note(trial=trial, phase='brick found, arm parked', map=a.map,
                            **{f'brick by {n}': fmt(b) for n, b in seen.items()},
                            **{'IK target': f'{np.round(plan["target"] * 100, 1)} cm' if plan else '-',
                               'gripper (FK)': '-', 'hand: brick vs training start': '-', 'policy plan': '-'})
                if not bricks:
                    print(f'  no brick found (picture: {tdir / "detect.jpg"}): one brick, 20-35 cm in front of the base, '
                          'nothing else colourful there.')
                    trial -= 1
                    continue
                b = bricks[0]
                key = tuple(sorted((round(c['xy'][0] * 100), round(c['xy'][1] * 100)) for c in bricks))
                quiet = plan['err_mm'] > 10 and key == unreach_key  # the same unreachable bricks as 3 s ago
                if len(bricks) > 1 and not quiet:
                    print(f'  {len(bricks)} bricks seen, taking the nearest to the middle that can be reached: '
                          + '; '.join(iks.describe(x) for x in bricks))
                if not pol.sim and not a.brick:
                    prompt = prompt_for([b['colour'], b['shape']])
                if not quiet:
                    print(f'  {iks.describe(b)}\n  start: gripper frame at {np.round(plan["target"] * 100, 1)} cm, IK error '
                          f'{plan["err_mm"]:.1f} mm, tool {plan["tilt_deg"]:.0f} deg off vertical; prompt "{prompt}"', flush=True)
                if plan['err_mm'] > 10:
                    if not quiet:
                        print('  the start is out of the arm\'s reach with the tool down: lay the brick nearer the middle '
                              f'({area}). Waiting until the bricks change.', flush=True)
                    unreach_key = key
                    time.sleep(3.0)
                    trial -= 1
                    continue
                unreach_key = None
                x, y = b['xy']
                if not in_area(x, y):
                    print(f'  note: outside where it grasps well ({area}; here x {x * 100:.0f}, '
                          f'y {y * 100:.0f} cm)', flush=True)
                arm.move(arm.ticks(ss.LOAD, g0), 1.8)  # up in front first
                at_survey = False
                arm.move(plan['high'], 1.2)
                arm.move(plan['start'], 1.0)
                arm.hold_at(plan['start'], tries=2)  # take out the sag
                ref = iks.hand_ref(f"{b['colour']} {b['shape']}")
                cen = None
                if centre:
                    if vs:
                        vs.update(hand=cams.grab()[1], hand_ref=ref, lines=[f'trial {trial}: centring on the hand picture'])
                    cen = iks.centre_on_brick(arm, solver, plan, b['colour'], ref, lambda: cams.grab()[1],
                                              say=lambda s: print(s, flush=True))
                    fmt_px = lambda v: '-' if v is None else f'{v:.0f}'
                    print(f"  centring: {cen['note'] or 'done'}; brick {fmt_px(cen['err_px_before'])} -> "
                          f"{fmt_px(cen['err_px_after'])} px from the training start; moved "
                          f"{np.round(np.array(cen['shift']) * 100, 1)} cm", flush=True)
                at = arm.kin.fk_xyz(arm.present()) * 100
                print(f'  at the start: gripper frame {np.round(at, 1)} cm (target {np.round(plan["target"] * 100, 1)})', flush=True)
                if vs:
                    top_now, hand_now = cams.grab()
                    p = iks.hand_brick(hand_now, b['colour'])
                    off = (f'{p[0] - ref[0]:+.0f} px right, {p[1] - ref[1]:+.0f} px down' if p is not None
                           else 'no brick in the hand picture')
                    vs.update(top=top_now, hand=hand_now, hand_ref=ref, gripper=at / 100,
                              lines=[f'trial {trial}: at the start pose'])
                    vs.note(phase='at the start pose', **{'gripper (FK)': f'{np.round(at, 1)} cm',
                                                          'hand: brick vs training start': off,
                                                          'centring': (cen['note'] or f"moved {np.round(np.array(cen['shift']) * 100, 1)} cm")
                                                          if cen else 'off'})
                (tdir / 'start.json').write_text(json.dumps({
                    'brick': {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in b.items() if k != 'box'},
                    'target_cm': np.round(plan['target'] * 100, 2).tolist(), 'reached_cm': np.round(at, 2).tolist(),
                    'ik_error_mm': round(plan['err_mm'], 1), 'offset_cm': np.round(offset * 100, 2).tolist(),
                    'shift_cm': list(a.shift_cm), 'prompt': prompt, 'map': a.map, 'survey': survey,
                    'centring': {k: v for k, v in cen.items() if k != 'ticks'} if cen else None}, indent=1))
            top, hand = cams.grab()
            state = arm.kin.ticks_to_m100(arm.present())
            if not a.go:
                t = time.time()
                acts = pol.chunk(top, hand, state, prompt)
                dt = time.time() - t
                z = [arm.kin.fk_xyz(arm.kin.m100_to_ticks(x))[2] * 100 for x in (state, acts[min(24, len(acts) - 1)], acts[-1])]
                print(f'present {np.round(state, 1)}\nfirst   {np.round(acts[0], 1)}\nstep 25 {np.round(acts[min(24, len(acts) - 1)], 1)}'
                      f'\nlast    {np.round(acts[-1], 1)}\ngripper height now / after 25 / after 50: {z[0]:.1f} / {z[1]:.1f} / '
                      f'{z[2]:.1f} cm; gripper command first/last {acts[0][5]:.0f}/{acts[-1][5]:.0f}; prediction {dt:.2f} s')
                if vs:
                    close = next((i for i, x in enumerate(acts) if x[5] < close_thr), None)
                    path = fk_path(acts)
                    vs.update(top=top, hand=hand, path=path, close_index=close, gripper=arm.kin.fk_xyz(arm.present()),
                              lines=[f'trial {trial}: dry run, the plan of one prediction (cyan)'])
                    vs.note(phase='dry run: planned', **{'policy plan': (
                        f'lowest {min(p[2] for p in path) * 100:.1f} cm, closes at step {close}' if close is not None
                        else f'lowest {min(p[2] for p in path) * 100:.1f} cm, no close within 50 steps')})
                again = input('Enter = park and try again, q = park and quit: ').strip() != 'q'
                if not again:
                    break
                if survey:  # back up to the survey pose for the next brick
                    arm.move(arm.ticks(ss.LOAD, g0), 1.5)
                    arm.move(arm.ticks(SURVEY, g0), 1.8)
                    at_survey = True
                else:
                    arm.park_and_release()  # slowly back to rest, torque off there
                continue
            cv2.imwrite(str(a.log.parent / f'{stamp}_t{trial}_top.jpg'), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
            steps = open(tdir / 'steps.csv', 'w', newline='')  # per step: what the policy asked, what was sent, where the arm was
            sw = csv.writer(steps)
            sw.writerow(['t', 'prediction', 'step', 'hand_age_ms', *[f'policy_{j}' for j in JOINTS],
                         *[f'sent_{j}' for j in JOINTS], *[f'measured_{j}' for j in JOINTS],
                         'floor_hold', 'z_sent_cm', 'z_measured_cm'])
            start, closed_at, chunks, lat = time.time(), None, 0, []
            holds, n_steps, z_low, z_close, lag, z_first = 0, 0, 99.0, None, [], None
            if a.scripted:  # fallback without a policy: straight down, close (held still), up
                z_close = scripted_grasp(plan)
                closed_at, z_low, lat = time.time(), z_close, [0.0]
            settled_in = None  # the prediction in which the jaws were closed and held
            low_since, rescued = None, False
            while time.time() - start < a.max_seconds and not a.scripted:
                top, hand = cams.grab()
                state = arm.kin.ticks_to_m100(arm.present())
                cv2.imwrite(str(tdir / f'p{chunks:02d}_hand.jpg'), cv2.cvtColor(hand, cv2.COLOR_RGB2BGR))
                if not pol.sim:
                    cv2.imwrite(str(tdir / f'p{chunks:02d}_top.jpg'),
                                cv2.cvtColor(cv2.resize(top, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
                t = time.time()
                acts = pol.chunk(top, hand, state, prompt)
                lat.append(time.time() - t)
                if vs:
                    close = next((i for i, x in enumerate(acts) if x[5] < close_thr), None)
                    vs.update(top=top, hand=hand, path=fk_path(acts), close_index=close,
                              lines=[f'trial {trial}: prediction {chunks}'])
                    vs.note(phase=f'running, prediction {chunks}',
                            **{'policy plan': f'closes at step {close}' if close is not None else 'no close in this chunk'})
                for i, x in enumerate(acts[:a.horizon]):
                    tick0 = time.time()
                    if (pol.sim and closed_at is not None) or settled_in == chunks or rescued:
                        x = x.copy()  # closed stays closed: the simulation's pipeline; or the rest of this chunk after the settle
                        x[5] = ss.GRIP_CLOSED
                    safe, floor = arm.kin.filter_safe_ticks(arm.cmd, arm.kin.m100_to_ticks(x), a.max_step_deg)
                    arm.bus.write_goal_positions_ticks(safe)
                    arm.cmd = safe
                    meas = np.asarray(arm.present(), dtype=np.float64)
                    z_sent, z_meas = (float(arm.kin.fk_xyz(v)[2]) * 100 for v in (safe, meas))
                    holds, n_steps, z_low = holds + int(bool(floor)), n_steps + 1, min(z_low, z_meas)
                    lag.append(float(np.abs(safe[:5] - meas[:5]).max()) / ss.TICKS_PER_DEG)
                    sw.writerow([round(tick0 - start, 3), chunks, i, cams.hand_age_ms if i == 0 else '',
                                 *np.round(x, 2), *np.round(arm.kin.ticks_to_m100(safe), 2),
                                 *np.round(arm.kin.ticks_to_m100(meas), 2), int(bool(floor)), round(z_sent, 2), round(z_meas, 2)])
                    if x[5] < close_thr and z_first is None:
                        z_first = z_meas  # where the policy first asked to close
                    if x[5] < close_thr and closed_at is None and (not pol.sim or z_meas <= SIM_CLOSE_Z):
                        closed_at, z_close = time.time(), z_meas
                    if settle and settled_in is None and x[5] < settle_thr and z_meas <= settle_z:
                        settled_in, g_set = chunks, grip_settle()  # hold still and shut the jaws before it lifts
                        if closed_at is None:
                            closed_at, z_close = time.time(), z_meas
                        print(f'    gripping at {z_meas:.1f} cm: held still, jaws stopped at {g_set:.0f}', flush=True)
                    if rescue and closed_at is None:  # low and not closing: close by script (late/no-close misses)
                        low_since = (low_since or time.time()) if z_meas <= RESCUE_Z else None
                        if low_since and time.time() - low_since >= RESCUE_S:
                            g_set, settled_in, rescued = grip_settle(), chunks, True
                            closed_at, z_close = time.time(), z_meas
                            print(f'    no close from the policy {RESCUE_S:.1f} s below {RESCUE_Z:.0f} cm: closed by script '
                                  f'(jaws at {g_set:.0f})', flush=True)
                    if vs and i % 6 == 0:
                        vs.update(gripper=arm.kin.fk_xyz(meas))
                    time.sleep(max(0.0, 1.0 / a.hz - (time.time() - tick0)))
                chunks += 1
                if closed_at and time.time() - closed_at > a.after_close:
                    break
            steps.close()
            took = time.time() - start
            closing = '-' if z_close is None else f'{z_close:.1f} cm'
            if pol.sim and z_first is not None:
                closing += f' (first asked at {z_first:.1f} cm; closes fully only below {SIM_CLOSE_Z:.0f} cm)'
            print(f'  floor guard held the arm on {holds} of {n_steps} steps; lowest gripper height {z_low:.1f} cm '
                  f'(recorded grasps: median 0.3 cm); the gripper began closing at {closing}; joint lag mean '
                  f'{np.mean(lag or [0]):.1f} / max {np.max(lag or [0]):.1f} deg; hand image age {cams.hand_age_ms} ms\n'
                  f'  log: {tdir}', flush=True)
            g_now = float(arm.kin.ticks_to_m100(arm.present())[5])
            z_now = float(arm.kin.fk_xyz(arm.present())[2]) * 100
            if not a.teleop and closed_at is not None and GRIP_HOLDING <= g_now <= GRIP_ON_BRICK and z_now <= 2.5:
                # the jaws hold something but the policy did not lift: lift by script, then judge
                here = arm.kin.fk_xyz(arm.cmd)
                up, _ = solver.solve(np.r_[here[:2], 0.06], solver.pose(arm.cmd)[1][:, 2], arm.cmd, vertical=0.02)
                up[5] = arm.cmd[5]
                arm.move(up, 0.8)
                g_now = float(arm.kin.ticks_to_m100(arm.present())[5])
                z_now = float(arm.kin.fk_xyz(arm.present())[2]) * 100
                print(f'    lifted by script: gripper {g_now:.0f}, {z_now:.1f} cm up', flush=True)
            # the jaws were closed (an open gripper reads 30-40, also above GRIP_HOLDING) and stopped on a brick, lifted
            got = closed_at is not None and GRIP_HOLDING <= g_now <= GRIP_ON_BRICK and z_now > 2.5
            if a.teleop:
                ok = input(f'  ran {took:.1f} s, {chunks} predictions ({np.mean(lat):.2f} s each). Got the brick? y/n: ').strip().lower()
            else:
                ok = 'y' if got else 'n'
                print(f'  ran {took:.1f} s, {chunks} predictions ({np.mean(lat):.2f} s each); gripper at {g_now:.0f} '
                      f'(on a 2x2 about 17, empty about 2), {z_now:.1f} cm up: {"GOT THE BRICK" if got else "missed"}', flush=True)
            with open(a.log, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['time', 'checkpoint', 'prompt', 'trial', 'success', 'seconds', 'predictions', 'prediction_s'])
                    new = False
                w.writerow([datetime.now().isoformat(timespec='seconds'), Path(a.checkpoint).name, prompt, trial, ok == 'y',
                            round(took, 1), chunks, round(float(np.mean(lat)), 2)])
            if not a.teleop:  # no hands needed: put a held brick back where it lay, then look again
                sorted_ = None
                if not got:
                    missed.append(np.asarray(b['xy'], float))
                    q_open = arm.cmd.copy()  # let go of whatever is half held before going up
                    q_open[5] = arm.ticks(ss.LOAD, ss.GRIP_OPEN)[5]
                    arm.move(q_open, 0.4)
                if got and a.sort:
                    sorted_ = carry_and_release(b, plates)
                    with open(a.log.parent / f'{a.log.stem}_sort.csv', 'a', newline='') as f:
                        csv.writer(f).writerow([datetime.now().isoformat(timespec='seconds'), Path(a.checkpoint).name,
                                                trial, f"{b['colour']} {b['shape']}", sorted_])
                elif got:
                    set_down(b['xy'], z_close)
                records.append(dict(trial=trial, brick=f"{b['colour']} {b['shape']}", xy_cm=np.round(np.asarray(b['xy']) * 100, 1).tolist(),
                                    got=bool(got), rescued=bool(not a.scripted and rescued), scripted=bool(a.scripted),
                                    close_cm=None if z_close is None else round(float(z_close), 1), sorted=sorted_,
                                    seconds=round(time.time() - start, 1)))
                arm.move(arm.ticks(ss.LOAD, g0), 1.5)
                arm.move(arm.ticks(SURVEY, g0) if survey else arm.ticks(ss.LOAD, g0), 1.8)
                at_survey = survey
                if trial >= a.trials:
                    print(f'  {a.trials} trials done.', flush=True)
                    break
                continue
            arm.move(arm.ticks(ss.LOAD, arm.kin.ticks_to_m100(arm.cmd)[5]), 3.0)
            input('  At the loading pose. Hold the brick, Enter opens the gripper: ')
            arm.move(arm.ticks(ss.LOAD, ss.GRIP_OPEN), 1.0)
            if survey:  # up and away again: the next brick can be laid and seen
                arm.move(arm.ticks(SURVEY, g0), 2.5)
                at_survey = True
                ask = '  At the survey pose. Lay the next brick (only that one), hands out of the picture, then Enter; q = quit: '
            else:
                arm.park_and_release()  # rest pose, torque off: ready to be guided again
                ask = ('  Parked. Lay the next brick (only that one), hands out of the picture, then Enter; q = quit: '
                       if not a.teleop else '  Parked. Enter = next trial, q = quit: ')
            if input(ask).strip() == 'q':
                break
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        try:
            summary()
        except Exception as ex:  # the summary must never keep the arm from parking
            print(f'(no summary: {ex})')
        arm.park_and_release()
        cams.close()
        arm.bus.ser.close()
        if leader:
            leader.bus.ser.close()
        if vs:
            vs.close()


if __name__ == '__main__':
    main()
