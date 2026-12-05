#!~/so101-vla-env/bin/python
"""Summary of the simulation-policy (s4) grasp trials on the real arm, from the grasp test's logs. No arm, no camera.

    ~/so101-vla-env/bin/python sim_trials_report.py [--since 21:50] [--day 2026-12-05]

Per trial: brick (fitted map) and where the start was reached; the hand picture at the first prediction against where
a brick right below the gripper appears in the simulator's wrist camera at that height; the descent (lowest gripper
height and where it was, against the brick); where the policy first asked to close (command < 22) and where the
gripper was closed fully; success as answered. Gripper positions from the measured joints through the runner's
kinematics (zero at tick 2047)."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

H = Path.home()
J = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
SIM_REF = (0.57, 0.42)  # brick centre (fraction of the picture) right below the gripper frame at the s4 start, sim render


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--since', default='21:50')
    p.add_argument('--day', default='2026-12-05')
    p.add_argument('--checkpoint', default='sim_grasp_release')
    a = p.parse_args()
    G = H / 'so101-data/grasp_tests'
    cal = json.loads((H / 'so101-lab/calibration/latest_follower_arm.json').read_text())
    lo = np.array([cal[j]['range_min'] for j in J], float)
    hi = np.array([cal[j]['range_max'] for j in J], float)
    m = mj.MjModel.from_xml_path(str(H / 'so101-lab/assets/so101/menagerie/so101.xml'))
    d = mj.MjData(m)
    qidx = [m.jnt_qposadr[m.joint(j).id] for j in J[:5]]
    site = m.site('gripperframe').id

    def fk(m100):
        t = (np.asarray(m100[:5], float) + 100) / 200 * (hi[:5] - lo[:5]) + lo[:5]
        d.qpos[qidx] = (t - 2047) * 2 * np.pi / 4096
        mj.mj_kinematics(m, d)
        return d.site_xpos[site] * 100

    def tilt(m100):  # the tool axis (the site's x) against straight down, degrees
        fk(m100)
        return float(np.degrees(np.arccos(np.clip(-d.site_xmat[site].reshape(3, 3)[2, 0], -1, 1))))

    HUE = {'orange': ((0, 20), (165, 180)), 'red': ((0, 20), (165, 180)), 'yellow': ((20, 35),), 'green': ((40, 90),),
           'blue': ((95, 130),)}

    def brick_blob(rgb, colour):  # the largest blob of the brick's colour (the blue and pink bowls are saturated too)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue = hsv[..., 0]
        hues = np.zeros(hue.shape, bool)
        for a_, b_ in HUE.get(colour, ((0, 180),)):
            hues |= (hue >= a_) & (hue <= b_)
        mask = ((hsv[..., 1] >= 110) & (hsv[..., 2] >= 60) & hues).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [c for c in cs if cv2.contourArea(c) > 800]
        if not cs:
            return None
        mo = cv2.moments(max(cs, key=cv2.contourArea))
        return mo['m10'] / mo['m00'], mo['m01'] / mo['m00']
    rows = list(csv.reader(open(G / f'{a.day}.csv')))[1:]
    since = a.since.replace(':', '')
    trials = [r for r in rows if a.checkpoint in r[1] and r[0][11:19].replace(':', '') >= since + '00'[:6 - len(since)]]
    dirs = sorted(x for x in (G / a.day).glob('*_t*') if x.name[:6] >= since.ljust(6, '0') and (x / 'steps.csv').exists())
    ok_n = n_s4 = 0
    for dd in dirs:
        s = json.loads((dd / 'start.json').read_text()) if (dd / 'start.json').exists() else {}
        if s.get('prompt') and 'below the gripper' not in s['prompt']:
            continue
        st = list(csv.DictReader(open(dd / 'steps.csv')))
        if len(st) < 2:  # still running
            print(f'\n{dd.name}: running')
            continue
        n_s4 += 1
        meas = np.array([[float(r[f'measured_{j}']) for j in J] for r in st])
        pol = np.array([float(r['policy_gripper']) for r in st])
        sent = np.array([float(r['sent_gripper']) for r in st])
        xyz = np.array([fk(q) for q in meas])
        lo_i = int(np.argmin(xyz[:, 2]))
        first = next((i for i, g in enumerate(pol) if g < 22), None)
        full = next((i for i, g in enumerate(sent) if g <= 3), None)
        b = s.get('brick', {})
        bxy = np.array(b.get('xy', [np.nan, np.nan])) * 100
        hand = dd / 'p00_hand.jpg'
        off = '-'
        if hand.exists():
            im = cv2.cvtColor(cv2.imread(str(hand)), cv2.COLOR_BGR2RGB)
            bl = brick_blob(im, b.get('colour', 'orange'))
            if bl:
                h_, w_ = im.shape[:2]
                off = f'{bl[0] - SIM_REF[0] * w_:+4.0f} px right, {bl[1] - SIM_REF[1] * h_:+4.0f} px down'
            else:
                off = 'no brick seen'
        ans = [r for r in trials if r[0][11:19].replace(':', '') >= dd.name[:6]]
        ok = ans[0][4] if ans else '?'
        ok_n += ok == 'True'
        miss = xyz[lo_i, :2] - bxy
        print(f"\n{dd.name}: {b.get('colour', '?')} {b.get('shape', '?')} at ({bxy[0]:.1f}, {bxy[1]:.1f}) cm; start reached "
              f"{s.get('reached_cm')}, tool {tilt(meas[0]):.0f} deg off vertical -> success {ok}")
        print(f'  hand p00 vs sim start view: {off}')
        print(f'  descent: {xyz[0, 2]:.1f} -> lowest {xyz[lo_i, 2]:.1f} cm at step {lo_i}, there {np.round(miss, 1)} cm from the brick '
              f'({np.hypot(*miss):.1f}); {len(st)} steps')
        print(f'  close: first asked at step {first} (z {xyz[first, 2]:.1f} cm)' if first is not None else '  close: never asked (< 22)',
              end='')
        print(f', closed fully at step {full} (z {xyz[full, 2]:.1f} cm)' if full is not None else ', never closed fully')
    print(f'\n{ok_n} of {n_s4} s4 trials successful')


if __name__ == '__main__':
    main()
