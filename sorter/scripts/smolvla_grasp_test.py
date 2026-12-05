#!/usr/bin/env python3
"""Grasp test of a path A SmolVLA checkpoint on the real arm: the policy takes over above a brick, as in training.

    ~/smolvla_grasp_test.py --checkpoint ~/so101-models/peter_smolvla_pathA_filtered_step4000 --selftest
    ~/smolvla_grasp_test.py --checkpoint ... --prompt "pick up the red 2x2 brick"          # dry run
    ~/smolvla_grasp_test.py --checkpoint ... --prompt "pick up the red 2x2 brick" --go     # moves the arm

--selftest loads the policy and times a few predictions on blank images; no camera, no arm.
Per trial, from the rest pose: the arm is free (torque off), only the gripper is held open; you guide the arm by
hand until the open jaws are about 5 cm above a brick, square to it (the start of the grasp pieces in training), and
KEEP HOLDING IT while you press Enter: the arm then holds itself and you let go. The policy then sees the raw top (1280x720) and hand (640x480) images, the joint state and the
prompt, predicts 50 actions and the arm follows the first --horizon of them at 30 Hz, then it predicts again. It
stops when the gripper has been closing for --after-close s (the lift), or after --max-seconds. You answer whether
it got the brick; the arm goes up to the loading pose, Enter opens the gripper, and it parks in the rest pose (the
only place where the torque goes off) for the next trial. Without --go it predicts once from the held pose and
prints the planned motion; the arm only holds still, and parks slowly when you quit.

Safety as in station_shots.py (same driver, kinematics and calibration): every step clamped to --max-step-deg and
the calibrated range, a floor guard, torque limited, Ctrl+C parks the arm. Studio must not use the arm or cameras.
Log: ~/so101-data/grasp_tests/<date>.csv with the first frames of each trial.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import station_shots as ss  # noqa: E402  (re-starts with ~/so101-vla-env's Python if needed)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

TOP_SERIAL = '349222060289'


class Policy:
    """A LeRobot policy checkpoint (as lerobot-train writes it), loaded the way the lab's runner does."""

    def __init__(self, path, device):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            device = 'cpu'
        self.device, self.bf16 = device, device in ('xpu', 'cuda')
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.device = device
        self.policy = get_policy_class(self.cfg.type).from_pretrained(path, config=self.cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.cfg, pretrained_path=path,
                                                       preprocessor_overrides={'device_processor': {'device': device}})
        keys = list(self.cfg.image_features)  # trained with top -> camera1, hand -> camera2
        top = [k for k in keys if k.endswith(('camera1', '.top'))]
        hand = [k for k in keys if k.endswith(('camera2', '.hand', '.wrist'))]
        if not top or not hand:
            raise SystemExit(f'cannot tell the top and hand inputs apart in {keys}')
        self.keys = [top[0], hand[0]]

    def chunk(self, top, hand, state, prompt):
        imgs = {self.keys[0]: top, self.keys[1]: hand}
        batch = {'observation.state': torch.as_tensor(state, dtype=torch.float32), 'task': prompt}
        for k, im in imgs.items():
            h, w = self.cfg.image_features[k].shape[1:]
            if im.shape[:2] != (h, w):
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            batch[k] = torch.as_tensor(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        batch = self.pre(batch)
        with torch.inference_mode():
            if self.bf16:
                with torch.autocast(self.device, dtype=torch.bfloat16):
                    out = self.policy.predict_action_chunk(batch)
            else:
                out = self.policy.predict_action_chunk(batch)
        out = self.post(out)
        out = out.float().cpu().numpy() if hasattr(out, 'cpu') else np.asarray(out, np.float32)
        return out.reshape(-1, out.shape[-1])[:, :6]


class Cameras:
    """Top RealSense colour 1280x720 and the hand camera 640x480, RGB, as Studio recorded them."""

    def __init__(self):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(TOP_SERIAL)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
        self.pipe.start(cfg)
        self.hand = cv2.VideoCapture(ss.find_hand_video(), cv2.CAP_V4L2)
        self.hand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.hand.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(30):
            self.grab()

    def grab(self):
        for _ in range(2):  # the newest frames
            top = np.asanyarray(self.pipe.wait_for_frames(3000).get_color_frame().get_data()).copy()
            ok, hand = self.hand.read()
        if not ok:
            raise RuntimeError('hand camera gives no picture')
        return top, cv2.cvtColor(hand, cv2.COLOR_BGR2RGB)

    def close(self):
        self.pipe.stop()
        self.hand.release()


def gripper_open_only(arm, grip_m100):
    """Torque on the gripper servo alone, holding it at grip_m100; the arm stays free to be guided by hand."""
    ticks = int(round(float(arm.kin.m100_to_ticks(np.append(ss.REST[:5], grip_m100))[5])))
    arm.bus._txrx(6, 0x03, [42, ticks & 0xFF, (ticks >> 8) & 0xFF], 0)
    arm.bus._txrx(6, 0x03, [40, 1], 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--prompt', default='pick up the red 2x2 brick')
    p.add_argument('--go', action='store_true', help='move the arm (default: dry run)')
    p.add_argument('--selftest', action='store_true', help='load the policy and time predictions only')
    p.add_argument('--device', default='xpu')
    p.add_argument('--horizon', type=int, default=25, help='actions executed per prediction')
    p.add_argument('--max-seconds', type=float, default=10.0)
    p.add_argument('--after-close', type=float, default=2.0, help='keep going this long after the gripper closes')
    p.add_argument('--hz', type=float, default=30.0)
    p.add_argument('--max-step-deg', type=float, default=4.0, help='per control step (30 Hz: 120 deg/s at most)')
    p.add_argument('--torque-pct', type=int, default=60)
    p.add_argument('--calib', type=Path, default=Path.home() / 'so101-lab/calibration/latest_follower_arm.json')
    p.add_argument('--xml', type=Path, default=Path.home() / 'so101-lab/assets/so101/menagerie/so101.xml')
    p.add_argument('--log', type=Path, default=Path.home() / f'so101-data/grasp_tests/{datetime.now():%Y-%m-%d}.csv')
    a = p.parse_args()

    t0 = time.time()
    pol = Policy(os.path.expanduser(a.checkpoint), a.device)
    print(f'policy {pol.cfg.type} on {pol.device} (bf16 {pol.bf16}), cameras {pol.keys}, loaded in {time.time() - t0:.1f} s')
    if a.selftest:
        top, hand = np.zeros((720, 1280, 3), np.uint8), np.zeros((480, 640, 3), np.uint8)
        times = []
        for _ in range(4):
            t = time.time()
            acts = pol.chunk(top, hand, ss.REST.astype(np.float32), a.prompt)
            times.append(time.time() - t)
        print(f'chunk {acts.shape}, prediction time first {times[0]:.2f} s, then {np.mean(times[1:]):.2f} s; '
              f'first action {np.round(acts[0], 1)}')
        return

    arm = ss.Arm(a)
    cams = Cameras()
    a.log.parent.mkdir(parents=True, exist_ok=True)
    new = not a.log.exists()
    trial = 0
    now = arm.kin.ticks_to_m100(arm.present())
    if np.abs(now[:5] - ss.REST[:5]).max() > 15:
        sys.exit(f'Start from the rest pose (now {np.round(now, 1)}): park the arm first, e.g. with station_shots.py q.')
    try:
        while True:
            trial += 1
            arm.bus.disable_torque_all()  # only ever in the rest pose
            arm.torque = False
            gripper_open_only(arm, ss.GRIP_OPEN)
            input(f'\n[trial {trial}] Guide the arm by hand: open jaws ~5 cm above the brick, square to it. '
                  'KEEP HOLDING it and press Enter; then let go: ')
            arm.torque_on()  # holds the pose the hand put it in
            top, hand = cams.grab()
            state = arm.kin.ticks_to_m100(arm.present())
            if not a.go:
                t = time.time()
                acts = pol.chunk(top, hand, state, a.prompt)
                dt = time.time() - t
                z = [arm.kin.fk_xyz(arm.kin.m100_to_ticks(x))[2] * 100 for x in (state, acts[min(24, len(acts) - 1)], acts[-1])]
                print(f'present {np.round(state, 1)}\nfirst   {np.round(acts[0], 1)}\nstep 25 {np.round(acts[min(24, len(acts) - 1)], 1)}'
                      f'\nlast    {np.round(acts[-1], 1)}\ngripper height now / after 25 / after 50: {z[0]:.1f} / {z[1]:.1f} / '
                      f'{z[2]:.1f} cm; gripper command first/last {acts[0][5]:.0f}/{acts[-1][5]:.0f}; prediction {dt:.2f} s')
                again = input('Enter = park and try again, q = park and quit: ').strip() != 'q'
                arm.park_and_release()  # slowly back to rest, torque off there
                if not again:
                    break
                continue
            cv2.imwrite(str(a.log.parent / f'{datetime.now():%H%M%S}_t{trial}_top.jpg'), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
            start, closed_at, chunks, lat = time.time(), None, 0, []
            while time.time() - start < a.max_seconds:
                top, hand = cams.grab()
                state = arm.kin.ticks_to_m100(arm.present())
                t = time.time()
                acts = pol.chunk(top, hand, state, a.prompt)
                lat.append(time.time() - t)
                chunks += 1
                for x in acts[:a.horizon]:
                    tick0 = time.time()
                    safe, floor = arm.kin.filter_safe_ticks(arm.cmd, arm.kin.m100_to_ticks(x), a.max_step_deg)
                    arm.bus.write_goal_positions_ticks(safe)
                    arm.cmd = safe
                    if x[5] < 10 and closed_at is None:
                        closed_at = time.time()
                    time.sleep(max(0.0, 1.0 / a.hz - (time.time() - tick0)))
                if closed_at and time.time() - closed_at > a.after_close:
                    break
            took = time.time() - start
            ok = input(f'  ran {took:.1f} s, {chunks} predictions ({np.mean(lat):.2f} s each). Got the brick? y/n: ').strip().lower()
            with open(a.log, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['time', 'checkpoint', 'prompt', 'trial', 'success', 'seconds', 'predictions', 'prediction_s'])
                    new = False
                w.writerow([datetime.now().isoformat(timespec='seconds'), a.checkpoint, a.prompt, trial, ok == 'y',
                            round(took, 1), chunks, round(float(np.mean(lat)), 2)])
            arm.move(arm.ticks(ss.LOAD, arm.kin.ticks_to_m100(arm.cmd)[5]), 3.0)
            input('  At the loading pose. Hold the brick, Enter opens the gripper: ')
            arm.move(arm.ticks(ss.LOAD, ss.GRIP_OPEN), 1.0)
            arm.park_and_release()  # rest pose, torque off: ready to be guided again
            if input('  Parked. Enter = next trial, q = quit: ').strip() == 'q':
                break
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        arm.park_and_release()
        cams.close()
        arm.bus.ser.close()


if __name__ == '__main__':
    main()
