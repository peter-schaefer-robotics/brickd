#!/usr/bin/env python3
"""Station pictures for the defect classifier (YOLO11n-cls) and PatchCore, taken by the arm instead of by hand.

    ~/so101-vla-env/bin/python ~/station_shots.py --label good --brick g2x2a          # dry run: checks, plan only
    ~/so101-vla-env/bin/python ~/station_shots.py --label good --brick g2x2a --go     # moves the arm

The arm starts from its rest pose (as at the start of every recorded episode) and rises to a loading pose about
13 cm above the table in front of it (episode 65 just after the lift). The gripper opens, you put the brick between
the jaws and press Enter, it closes. The arm moves in joint space to the station pose of the recordings: the hold of
episode 65, the most typical of the 50 station holds in episodes 44-102 (forward kinematics: the gripper stays above
11.8 cm on the way). The sorter should use the same joint pose, so its pictures match these. At the station the
measured pose is corrected until it matches (the arm sags a few cm under its weight otherwise), then the wrist turns
in --step-deg steps over +-roll-deg (default 150, nearly to both end stops, at most --roll-speed deg/s); at each
step the arm stands still for --settle seconds and the side and hand cameras save a picture. Then it goes back to the loading pose; Enter opens the gripper. Next take: Enter (same brick gripped
anew), or `b <name>` (new brick), `l <label>` (new class), q quits and parks the arm.

Pictures: ~/so101-data/stills/station_<date>/<label>/<brick>_t<take>_r<roll>_{side,hand}.png, list in shots.csv.

Safety:
- the servo driver and kinematics of the lab's runner (~/so101-lab/scripts/so101_real_deploy.py): torque limited
  to --torque-pct, every step clamped to --max-step-deg and the calibrated range, a forward-kinematics floor guard;
- the calibration the episodes were recorded with, latest_follower_arm.json (= Studio's "SO101 Follower 2");
- before anything moves: the present pose must lie within --tolerance of the recorded rest pose (otherwise the
  calibration is wrong or the arm is not parked) and the whole path must stay above 2 cm (forward kinematics);
- torque goes on with the goal at the present position (no jump); on Ctrl+C or an error the arm goes back to the
  rest pose slowly, and the torque is switched off only there.
Studio must not use the arm or the cameras meanwhile (no teleop, no recording, no camera view).
"""
import argparse
import csv
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

try:  # needs mujoco, pyserial and pyrealsense2: on the robot laptop only ~/so101-vla-env has all three
    import mujoco  # noqa: F401
except ModuleNotFoundError:
    VLA = Path.home() / 'so101-vla-env/bin/python'
    if VLA.exists() and Path(sys.prefix).resolve() != VLA.parent.parent.resolve():  # another environment
        os.execv(str(VLA), [str(VLA), *sys.argv])  # start again with that Python
    sys.exit('This needs mujoco, pyserial and pyrealsense2: run it with ~/so101-vla-env/bin/python')

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / 'so101-lab/scripts'))
from so101_real_deploy import (FOLLOWER_SERIAL, SIDE_CAM_SERIAL, SafetyKinematics, SafeSTS3215,  # noqa: E402
                               find_hand_video, find_serial_port)

# LeRobot normalised units (-100..100, gripper 0..100) in the recording calibration, from NoDepth_1705
REST = np.array([-4.3, -97.1, 99.3, 70.0, -2.1, 1.8])          # frame 0 of episodes 44-102 (median; spread < 4)
LOAD = np.array([-7.8, -26.5, 14.2, 98.8, -3.7])              # episode 65 just after the lift: 13 cm above the table
STATION = np.array([-50.9, 20.8, -7.4, 28.6, -5.7])            # episode 65, hold 14.4-19.0 s (medoid of 50 holds)
GRIP_OPEN, GRIP_CLOSED = 35.0, 2.0                             # leader command: open ~32, closed on a brick ~1
TICKS_PER_DEG = 4096.0 / 360.0


class Arm:
    def __init__(self, a):
        self.kin = SafetyKinematics(a.xml, a.calib, floor_z_m=0.005)
        self.bus = SafeSTS3215(find_serial_port(FOLLOWER_SERIAL, '/dev/ttyACM1'))
        self.a, self.torque, self.cmd = a, False, None

    def present(self):
        return self.bus.read_positions_ticks()

    def torque_on(self):
        cur = self.present()
        self.bus.set_torque_limit_pct(self.a.torque_pct)
        self.bus.write_goal_positions_ticks(cur)  # goal = present position first: nothing jumps
        for sid in range(1, 7):
            self.bus._txrx(sid, 0x03, [40, 1], 0)  # Torque_Enable
        self.torque, self.cmd = True, cur

    def move(self, target_ticks, seconds, max_step_deg=None):
        """Min-jerk in joint space from the last command to target_ticks; every step through the safety filter."""
        step = max_step_deg or self.a.max_step_deg
        start, n = self.cmd.copy(), max(2, int(seconds * self.a.hz))
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            safe, floor = self.kin.filter_safe_ticks(self.cmd, start + (target_ticks - start) * s, step)
            if floor:
                raise RuntimeError('floor guard: the next step would take the gripper below the table')
            self.bus.write_goal_positions_ticks(safe)
            self.cmd = safe
            time.sleep(1.0 / self.a.hz)
        for _ in range(int(0.8 * self.a.hz)):  # let the clamped steps catch up with the target
            if np.abs(self.cmd - target_ticks).max() < 1:
                break
            safe, _ = self.kin.filter_safe_ticks(self.cmd, target_ticks, step)
            self.bus.write_goal_positions_ticks(safe)
            self.cmd = safe
            time.sleep(1.0 / self.a.hz)

    def hold_at(self, target_ticks, tries=4, tol=8.0, max_fix=60.0):
        """Correct the sag: command target + (target - measured) for the four arm joints until the measured pose is
        within tol ticks. Returns the corrected command, the base for the wrist steps."""
        cmd = target_ticks.copy()
        for _ in range(tries):
            time.sleep(0.3)
            err = target_ticks[:4] - self.present()[:4]
            if np.abs(err).max() <= tol:
                break
            cmd[:4] = cmd[:4] + np.clip(err, -max_fix, max_fix)
            self.move(cmd, 0.4)
        return cmd

    def ticks(self, body, grip):
        return self.kin.m100_to_ticks(np.append(body, grip))

    def park_and_release(self):
        """Back to the rest pose slowly, through the loading pose (high); torque off only there."""
        if self.torque:
            try:
                grip = self.kin.ticks_to_m100(self.cmd)[5]
                self.move(self.ticks(LOAD, grip), 4.0)
                self.move(self.ticks(REST[:5], grip), 4.0)
            finally:
                self.bus.disable_torque_all()
                self.torque = False


class Cameras:
    def __init__(self):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(SIDE_CAM_SERIAL)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        self.pipe.start(cfg)
        self.hand = cv2.VideoCapture(find_hand_video(), cv2.CAP_V4L2)
        self.hand.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.hand.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.hand.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(30):  # exposure settles
            self.grab()

    def grab(self):
        for _ in range(3):  # drop queued frames: the picture is from now
            side = self.pipe.wait_for_frames(3000).get_color_frame()
            ok, hand = self.hand.read()
        return np.asanyarray(side.get_data()).copy(), hand if ok else None

    def close(self):
        self.pipe.stop()
        self.hand.release()


def path_min_z(kin, start_m100, end_m100):
    return min(kin.fk_xyz(kin.m100_to_ticks(start_m100 + (end_m100 - start_m100) * t))[2] for t in np.linspace(0, 1, 41))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--label', required=True, help='class: good, circle, cross, mark, tape, stain')
    p.add_argument('--brick', required=True, help='a name for the physical brick, e.g. g2x2a')
    p.add_argument('--go', action='store_true', help='move the arm (default: dry run)')
    p.add_argument('--roll-deg', type=float, default=150.0, help='wrist turns +- this much, kept 10 deg off the end stops')
    p.add_argument('--step-deg', type=float, default=20.0)
    p.add_argument('--roll-speed', type=float, default=150.0, help='wrist speed between pictures, deg/s')
    p.add_argument('--settle', type=float, default=0.2, help='seconds standing still before each picture')
    p.add_argument('--torque-pct', type=int, default=60)
    p.add_argument('--max-step-deg', type=float, default=1.5, help='per control step (30 Hz: 45 deg/s at most)')
    p.add_argument('--hz', type=float, default=30.0)
    p.add_argument('--tolerance', type=float, default=12.0, help='start pose vs recorded rest pose, normalised units')
    p.add_argument('--calib', type=Path, default=Path.home() / 'so101-lab/calibration/latest_follower_arm.json')
    p.add_argument('--xml', type=Path, default=Path.home() / 'so101-lab/assets/so101/menagerie/so101.xml')
    p.add_argument('--out', type=Path, default=Path.home() / f'so101-data/stills/station_{datetime.now():%Y-%m-%d}')
    a = p.parse_args()

    arm = Arm(a)
    now = arm.kin.ticks_to_m100(arm.present())
    off = np.abs(now[:5] - REST[:5])
    print('present pose', np.round(now, 1), '| recorded rest pose', REST, '| largest difference', off.max().round(1))
    if off.max() > a.tolerance:
        sys.exit('The arm is not in the rest pose of the recordings, or the calibration does not fit. Park it (e.g. '
                 'Studio teleop, then close Studio\'s session) and start again.')
    station_m100, load_m100 = np.append(STATION, GRIP_CLOSED), np.append(LOAD, GRIP_CLOSED)
    zmin = min(path_min_z(arm.kin, np.append(now[:5], GRIP_CLOSED), load_m100),
               path_min_z(arm.kin, load_m100, station_m100)) * 100
    xyz = arm.kin.fk_xyz(arm.kin.m100_to_ticks(station_m100)) * 100
    station_roll = arm.kin.m100_to_ticks(np.append(STATION, GRIP_CLOSED))[4]
    lo, hi = arm.kin.cmin[4] + 10 * TICKS_PER_DEG, arm.kin.cmax[4] - 10 * TICKS_PER_DEG
    k = int(a.roll_deg // a.step_deg)  # symmetric around 0 (the recorded orientation), as far as the range allows
    rolls = [i * a.step_deg for i in range(-k, k + 1) if lo <= station_roll + i * a.step_deg * TICKS_PER_DEG <= hi]
    if not rolls:
        sys.exit('No wrist step lies inside the calibrated range.')
    print(f'station gripper at {np.round(xyz, 1)} cm; lowest point on the way rest -> load -> station {zmin:.1f} cm; '
          f'wrist steps {[int(r) for r in rolls]} deg (end stops at {round((lo - station_roll) / TICKS_PER_DEG - 10)} and '
          f'+{round((hi - station_roll) / TICKS_PER_DEG + 10)} deg)')
    if zmin < 2.0:
        sys.exit('The planned path dips below 2 cm: not moving.')
    cams = Cameras()
    side, hand = cams.grab()
    print('side camera', side.shape, '| hand camera', None if hand is None else hand.shape)
    if not a.go:
        cv2.imwrite('/tmp/station_dryrun_side.png', side)
        print('Dry run done: nothing moved. Picture of the side camera now: /tmp/station_dryrun_side.png. Add --go.')
        cams.close()
        return

    def last_take(label, brick):  # numbering goes on across runs: nothing is overwritten
        takes = [int(m.group(1)) for f in (a.out / label).glob(f'{brick}_t*_r*_side.png')
                 if (m := re.match(rf'{re.escape(brick)}_t(\d+)_r', f.name))]
        return max(takes, default=0)

    label, brick = a.label, a.brick
    take = last_take(label, brick)
    log = a.out / 'shots.csv'
    a.out.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text('time,label,brick,take,roll_deg,side,hand,pose\n')
    try:
        arm.torque_on()
        arm.move(arm.ticks(LOAD, GRIP_CLOSED), 4.0)
        while True:
            take += 1
            folder = a.out / label
            folder.mkdir(parents=True, exist_ok=True)
            arm.move(arm.ticks(arm.kin.ticks_to_m100(arm.cmd)[:5], GRIP_OPEN), 1.0)
            input(f'[{label} / {brick} / take {take}] Put the brick between the jaws, hands away, then Enter: ')
            arm.move(arm.ticks(arm.kin.ticks_to_m100(arm.cmd)[:5], GRIP_CLOSED), 1.0)
            station = arm.ticks(STATION, GRIP_CLOSED)
            arm.move(station, 3.0)
            station = arm.hold_at(station)  # sag corrected
            fast = max(a.max_step_deg, 2.0 * a.roll_speed / a.hz)  # only the wrist turns now
            prev = 0.0
            for r in rolls:
                target = station.copy()
                target[4] = station[4] + r * TICKS_PER_DEG
                arm.move(target, max(0.15, abs(r - prev) / a.roll_speed), fast)
                time.sleep(a.settle + 0.002 * abs(r - prev))  # stand still; a long turn needs longer to arrive
                prev = r
                side, hand = cams.grab()
                stem = f'{brick}_t{take}_r{int(r):+d}'
                cv2.imwrite(str(folder / f'{stem}_side.png'), side)
                if hand is not None:
                    cv2.imwrite(str(folder / f'{stem}_hand.png'), hand)
                pose = ' '.join(f'{v:.1f}' for v in arm.kin.ticks_to_m100(arm.present()))
                with open(log, 'a', newline='') as f:
                    csv.writer(f).writerow([datetime.now().isoformat(timespec='seconds'), label, brick, take, int(r),
                                            f'{label}/{stem}_side.png', f'{label}/{stem}_hand.png', pose])
            print(f'  {len(rolls)} pictures in {folder}')
            arm.move(station, max(0.3, abs(prev) / a.roll_speed), fast)
            arm.move(arm.ticks(LOAD, GRIP_CLOSED), 3.0)
            input('  Back at the loading pose. Hold the brick, Enter opens the gripper: ')
            arm.move(arm.ticks(LOAD, GRIP_OPEN), 1.0)
            cmd = input('  Enter = same brick again | b <name> = new brick | l <label> = new class | q = quit: ').strip()
            if cmd.startswith('b '):
                brick = cmd[2:].strip()
                take = last_take(label, brick)
            elif cmd.startswith('l '):
                label = cmd[2:].strip()
                take = last_take(label, brick)
            elif cmd == 'q':
                break
    except KeyboardInterrupt:
        print('\nStopped: back to the rest pose.')
    finally:
        arm.park_and_release()
        cams.close()
        arm.bus.ser.close()
        print(f'Pictures in {a.out}')


if __name__ == '__main__':
    main()
