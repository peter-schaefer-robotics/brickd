#!~/so101-vla-env/bin/python
"""Joint-zero check of the simulation-trained SmolVLA (s4), no arm and no camera: its plans on recorded hand pictures
and joint states, with the joints handed over in two conventions.

    ~/so101-vla-env/bin/python sim_policy_check.py 205337_t1 205433_t2 205613_t3 [--preds 0 2 4] [--samples 3]

mid:  zero at the middle of each joint's calibrated range (LeRobot's degree mode; the grasp test's first try);
2047: zero at tick 2047 (the runner's forward kinematics; with it the FK gripper lies on the real jaws in the camera
      pictures, and the simulator's joints are the same menagerie model's).
The gripper is laid onto the simulator's range linearly in both (SIM_GRIP).

Per trial and prediction (the hand picture pNN_hand.jpg and the joints measured just before it, from steps.csv), each
convention runs --samples times (flow matching draws noise). The plan is judged in the true geometry (runner FK): the
step where the gripper command first drops below 22 (the simulator's own gripping mark, 0.25 rad), the lowest gripper height, the height after 25 and 50
steps, and the planned move in x/y against the brick's direction. The brick's position comes from the trial's first
top picture through the map fitted to the recorded grasps (~/ik_teacher); the gripper frame at the start from FK.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '~')
import smolvla_grasp_test as g  # noqa: E402

H = Path.home()
G = H / 'so101-data/grasp_tests'
TWO_PI = 2 * np.pi


def _zero(cal, j, zero):
    lo, hi = float(cal[j]['range_min']), float(cal[j]['range_max'])
    return lo, hi, (lo + hi) / 2 if zero == 'mid' else float(zero)


def m100_to_sim_at(m, cal, zero):
    """Real normalised units -> simulator radians with the joint zero at tick `zero` (or 'mid', the range's middle)."""
    out = np.zeros(6, np.float32)
    for i, j in enumerate(g.JOINTS[:5]):
        lo, hi, z = _zero(cal, j, zero)
        out[i] = ((m[i] + 100) / 200 * (hi - lo) + lo - z) * TWO_PI / 4096
    out[5] = g.SIM_GRIP[0] + m[5] / 100 * (g.SIM_GRIP[1] - g.SIM_GRIP[0])
    return out


def sim_to_m100_at(r, cal, zero):
    out = np.zeros(6, np.float32)
    for i, j in enumerate(g.JOINTS[:5]):
        lo, hi, z = _zero(cal, j, zero)
        out[i] = ((r[i] * 4096 / TWO_PI + z) - lo) / (hi - lo) * 200 - 100
    out[5] = (r[5] - g.SIM_GRIP[0]) / (g.SIM_GRIP[1] - g.SIM_GRIP[0]) * 100
    return out


def m100_to_sim_2047(m, cal):
    return m100_to_sim_at(m, cal, 2047)


def sim_to_m100_2047(r, cal):
    return sim_to_m100_at(r, cal, 2047)


CONVENTIONS = {'mid': (lambda m, c: m100_to_sim_at(m, c, 'mid'), lambda r, c: sim_to_m100_at(r, c, 'mid')),
               '2047': (m100_to_sim_2047, sim_to_m100_2047)}


def brick_xy(trial, day):
    """The brick on the table from the trial's first top picture (fitted map), or None."""
    top = G / f'{trial}_top.jpg'
    if not top.exists():
        return None
    try:
        sys.path.insert(0, str(H / 'ik_teacher'))
        from ik_teacher_lib import FittedTopView
        view = FittedTopView(H / 'ik_teacher/ik_teacher_calib.json', H / 'ik_teacher/ref_top.jpg')
        rgb = cv2.cvtColor(cv2.imread(str(top)), cv2.COLOR_BGR2RGB)
        bricks, _, _ = g.iks.find_bricks(rgb, view)
        return np.asarray(bricks[0]['xy'], float) if bricks else None
    except Exception as ex:  # drift check failed, or no map
        print(f'  ({trial}: no brick from the top picture: {ex})')
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('trials', nargs='+', help='trial folders, e.g. 205337_t1')
    p.add_argument('--day', default='2026-12-05')
    p.add_argument('-c', '--checkpoint', default='s4')
    p.add_argument('--preds', type=int, nargs='*', default=[0, 2, 4])
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--device', default='xpu')
    p.add_argument('--out', type=Path, default=H / 's4check/sim_policy_check.json')
    a = p.parse_args()

    cal_path = H / 'so101-lab/calibration/latest_follower_arm.json'
    cal = json.loads(cal_path.read_text())
    pol = g.Policy(g.checkpoint_path(a.checkpoint), a.device, cal)
    if not pol.sim:
        sys.exit('not a simulation-trained checkpoint')
    kin = g.ss.SafetyKinematics(H / 'so101-lab/assets/so101/menagerie/so101.xml', cal_path)
    fk = lambda m: kin.fk_xyz(kin.m100_to_ticks(np.asarray(m, float)))
    results = []
    for t in a.trials:
        d = G / a.day / t
        rows = list(csv.DictReader(open(d / 'steps.csv')))
        brick = brick_xy(t, a.day)
        print(f'\n=== {t}: brick (fitted map) {None if brick is None else np.round(brick * 100, 1)} cm')
        for n in a.preds:
            img = d / f'p{n:02d}_hand.jpg'
            mine = [r for r in rows if int(r['prediction']) == n]
            if not img.exists() or not mine:
                continue
            before = [r for r in rows if int(r['prediction']) == n - 1]
            src = before[-1] if before else mine[0]  # the joints just before this prediction
            state = np.array([float(src[f'measured_{j}']) for j in g.JOINTS], np.float32)
            hand = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
            here = fk(state)
            blob = g.av.hand_blob(hand)
            bdir = None if brick is None else (brick - here[:2]) * 100
            print(f'p{n:02d}: gripper {np.round(here * 100, 1)} cm, gripper cmd {state[5]:.0f}; brick from here '
                  f'{"-" if bdir is None else np.round(bdir, 1)} cm; hand blob '
                  f'{"-" if not blob else f"({blob[0][0]:.0f}, {blob[0][1]:.0f}) px of {hand.shape[1]}x{hand.shape[0]}"}')
            for name, (to_sim, from_sim) in CONVENTIONS.items():
                g.m100_to_sim, g.sim_to_m100 = to_sim, from_sim
                runs = []
                for _ in range(a.samples):
                    acts = pol.chunk(None, hand, state, g.SIM_PROMPT)
                    xyz = np.array([fk(x) for x in acts])
                    close = next((i for i, x in enumerate(acts) if x[5] < 22), 99)
                    runs.append(dict(close=close, zmin=float(xyz[:, 2].min() * 100), z25=float(xyz[24, 2] * 100),
                                     z50=float(xyz[-1, 2] * 100), move25=((xyz[24, :2] - here[:2]) * 100).tolist(),
                                     move50=((xyz[-1, :2] - here[:2]) * 100).tolist(), grip0=float(acts[0][5]),
                                     sim_state=to_sim(state, cal).tolist()))
                c = np.array([r['close'] for r in runs])
                m50 = np.mean([r['move50'] for r in runs], 0)
                toward = '' if bdir is None else (
                    f'  toward brick {np.dot(m50, bdir) / max(np.linalg.norm(bdir), 1e-6):+5.1f} of {np.linalg.norm(bdir):.1f} cm')
                print(f'  {name:>4}: close@ {",".join(str(x) for x in c):>9}  z min {np.mean([r["zmin"] for r in runs]):4.1f}  '
                      f'z25 {np.mean([r["z25"] for r in runs]):4.1f}  z50 {np.mean([r["z50"] for r in runs]):4.1f}  '
                      f'move50 {np.round(m50, 1)} cm{toward}  grip0 {np.mean([r["grip0"] for r in runs]):.0f}')
                results.append(dict(trial=t, pred=n, conv=name, state=state.tolist(), here=(here * 100).tolist(),
                                    brick=None if brick is None else (brick * 100).tolist(), runs=runs))
    a.out.write_text(json.dumps(results, indent=1))
    print(f'\nsaved {a.out}')


if __name__ == '__main__':
    main()
