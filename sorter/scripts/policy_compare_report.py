#!~/so101-vla-env/bin/python
"""Evaluation of policy_compare.py (GRAB+, s4, s4new and Pi0.5 on fixed spots, human in the loop). No arm, no camera.

    ~/so101-vla-env/bin/python ~/compare/policy_compare_report.py            # the newest policy_compare_<date>.csv
    ~/so101-vla-env/bin/python ~/compare/policy_compare_report.py --log X.csv

Success (the same physical criterion for every policy, judged by the operator): the brick lifted clear (>= 2.5 cm) and
held until the script set it down (3 s for a run by hand), and no intervention during the run. Runs repeated because
of a wrong detection or prompt are listed but not counted. The script's own verdict (jaws shut, gripper 6-25 after
the lift) is shown next to it for the runs it made. Per run from the grasp test's logs: where the top camera put the
brick (against its spot), the IK start's error, the hand picture against the policy's start view, the lowest point,
where the policy first asked to close and where the jaws were shut, the gripper at the end, and a failure class:
  no close    the policy never asked to close          too high   it asked above the height the jaws are shut at
  empty       the jaws shut on nothing (missed/pushed)  lost       held something after the close, not at the end
  fell later / intervened / not run   from the operator's answers
Then per policy: successes, failure classes, interventions; inside (Z) and outside (O) the zone; per brick size; and
for every pair of policies the slots where only one of them succeeded, with an exact sign test.
"""
import argparse
import csv
import json
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

H = Path.home()
G = H / 'so101-data/grasp_tests'
J = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
KIND = {'GRAB+': 'sim', 's4': 'sim', 's4new': 'sim', 'xo': 'sim', 'Pi0.5': 'real', 'pi0.5_real_v3': 'real', 'A': 'real'}
REF = {'sim': (0.57, 0.42), 'real': (0.57, 0.62)}  # brick centre in the hand picture at the training start
CLOSE = {'sim': (22.0, 2.0), 'real': (10.0, 3.0)}  # command that counts as closing; highest z the jaws are shut at
HUE = {'orange': ((0, 20), (165, 180)), 'red': ((0, 20), (165, 180)), 'yellow': ((20, 35),), 'green': ((40, 90),),
       'blue': ((95, 130),)}
SPOTS = {'Z1': (22.0, 0.0), 'Z2': (25.0, 0.0), 'Z3': (28.0, 0.0), 'Z4': (23.5, 4.0), 'Z5': (26.5, 4.0),
         'Z6': (23.5, -4.0), 'Z7': (26.5, -4.0), 'Z8': (25.0, -6.0),
         'O1': (30.5, 0.0), 'O2': (19.5, -7.5), 'O3': (25.0, -8.5), 'O4': (29.0, 3.5)}
REAL_RANGE = {'Z2', 'Z3', 'Z5', 'Z7', 'O1', 'O4'}  # inside the operators' grasps (x 24.8-31.7, |y| <= ~4.5)


class Kin:
    def __init__(self):
        cal = json.loads((H / 'so101-lab/calibration/latest_follower_arm.json').read_text())
        self.lo = np.array([cal[j]['range_min'] for j in J], float)
        self.hi = np.array([cal[j]['range_max'] for j in J], float)
        self.m = mj.MjModel.from_xml_path(str(H / 'so101-lab/assets/so101/menagerie/so101.xml'))
        self.d = mj.MjData(self.m)
        self.qidx = [self.m.jnt_qposadr[self.m.joint(j).id] for j in J[:5]]
        self.site = self.m.site('gripperframe').id

    def xyz(self, m100):
        t = (np.asarray(m100[:5], float) + 100) / 200 * (self.hi[:5] - self.lo[:5]) + self.lo[:5]
        self.d.qpos[self.qidx] = (t - 2047) * 2 * np.pi / 4096
        mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site] * 100


def blob(rgb, colour):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hues = np.zeros(hsv.shape[:2], bool)
    for lo, hi in HUE.get(colour, ((0, 180),)):
        hues |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
    mask = ((hsv[..., 1] >= 110) & (hsv[..., 2] >= 60) & hues).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if 800 < cv2.contourArea(c) < 60000]  # a brick, not a bowl
    if not cs:
        return None
    mo = cv2.moments(max(cs, key=cv2.contourArea))
    return mo['m10'] / mo['m00'], mo['m01'] / mo['m00']


def analyse(tdir, kind, kin):
    s = json.loads((tdir / 'start.json').read_text()) if (tdir / 'start.json').exists() else {}
    rows = list(csv.DictReader(open(tdir / 'steps.csv'))) if (tdir / 'steps.csv').exists() else []
    b = s.get('brick', {})
    r = dict(trial=tdir.name, seen=f"{b.get('colour', '?')} {b.get('shape', '?')}", prompt=s.get('prompt', ''),
             xy=(np.array(b.get('xy', [np.nan, np.nan])) * 100).round(1).tolist(), ik_mm=s.get('ik_error_mm'))
    hand = tdir / 'p00_hand.jpg'
    if hand.exists():
        im = cv2.cvtColor(cv2.imread(str(hand)), cv2.COLOR_BGR2RGB)
        c = blob(im, b.get('colour', 'orange'))
        h, w = im.shape[:2]
        r['hand_px'] = None if c is None else [round(c[0] - REF[kind][0] * w), round(c[1] - REF[kind][1] * h)]
    if len(rows) < 2:
        r['cls'] = 'no steps'
        return r
    meas = np.array([[float(x[f'measured_{j}']) for j in J] for x in rows])
    pg = np.array([float(x['policy_gripper']) for x in rows])
    sg = np.array([float(x['sent_gripper']) for x in rows])
    z = np.array([kin.xyz(q)[2] for q in meas])
    thr, _ = CLOSE[kind]
    first = next((i for i, g in enumerate(pg) if g < thr), None)
    full = next((i for i, g in enumerate(sg) if g <= 3.0), None)
    lo = int(np.argmin(z))
    ts = np.array([float(x['t']) for x in rows])
    lift = None if full is None else next((i for i in range(full, len(z)) if z[i] >= z[full] + 2.0), None)
    r.update(t_close=None if full is None else round(float(ts[full]), 1), t_lift=None if lift is None else round(float(ts[lift]), 1))
    r.update(z_low=round(float(z[lo]), 1), z_ask=None if first is None else round(float(z[first]), 1),
             z_shut=None if full is None else round(float(z[full]), 1), jaw_end=round(float(meas[-1, 5]), 1),
             miss_cm=None if np.isnan(r['xy'][0]) else round(float(np.hypot(*(kin.xyz(meas[lo])[:2] - r['xy']))), 1))
    if full is None:
        r['cls'] = 'too high' if first is not None else 'no close'
    elif r['jaw_end'] < 6:
        after = meas[full + 3:, 5]
        r['cls'] = 'lost' if len(after) and after[0] >= 6 else 'empty'
    elif r['jaw_end'] > 25:
        r['cls'] = 'opened again'
    else:
        r['cls'] = 'held, not up' if z[-1] <= 2.5 else 'held, judged miss'
    return r


def sign_test(a, b):
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--log', help='a policy_compare_<date>.csv (default: the newest)')
    p.add_argument('--incumbent', default='GRAB+', help='the policy the demo chain uses now (for the decision rule)')
    a = p.parse_args()
    log = Path(a.log) if a.log else max(G.glob('policy_compare_*.csv'), key=lambda f: f.stat().st_mtime)
    print(f'log: {log}')
    kin, runs = Kin(), []
    for row in csv.DictReader(open(log)):
        s0, s1 = (datetime.fromisoformat(row[k]) for k in ('start', 'end'))
        day, t0 = f'{s0:%Y-%m-%d}', f'{s0:%H%M%S}'
        t1 = f'{s1:%H%M%S}' if s1.date() == s0.date() else '235959'
        r = dict(row, kind=KIND.get(row['policy'], 'sim'), flags=[], auto=None)
        if row['run'] == 'manual':  # run by hand: only the operator's answer
            r['cls'] = 'by hand'
        else:
            dirs = sorted(d for d in (G / day).glob('*_t*') if d.is_dir() and t0 <= d.name[:6] <= t1 and (d / 'steps.csv').exists())
            verdicts = [x for x in csv.reader(open(G / f'{day}.csv')) if x and x[0][:4].isdigit()
                        and t0 <= x[0][11:19].replace(':', '') <= t1]
            r['auto'] = bool(verdicts) and verdicts[-1][4] == 'True'
            r['latency'] = float(verdicts[-1][7]) if verdicts and len(verdicts[-1]) > 7 and verdicts[-1][7] else None
            r.update(analyse(dirs[-1], r['kind'], kin) if dirs else dict(cls='brick not found / not reached'))
            if r['auto']:
                r['cls'] = 'auto: held'
        iv = row['intervention'].strip()
        r['repeated'] = iv.endswith('(repeated)')
        r['ok'] = row['operator'].startswith('held') and not iv
        r['result'] = ('repeated' if r['repeated'] else f'intervened: {iv}' if iv else
                       {'held': 'HELD', 'missed': 'missed', 'fell': 'fell'}[row['operator'].split()[0]]
                       + (' (auto)' if 'auto' in row['operator'] else ''))
        if r.get('seen') and r['seen'] != row['brick'] and not r['seen'].startswith('?'):
            r['flags'].append(f"seen as {r['seen']}" + (f" (prompt '{r['prompt']}')" if r['kind'] == 'real' else ''))
        if r.get('ik_mm') is not None and r['ik_mm'] > 5:
            r['flags'].append(f"start {r['ik_mm']:.0f} mm off")
        if r.get('xy') and not np.isnan(r['xy'][0]) and row['spot'] in SPOTS:
            off = float(np.hypot(*np.subtract(r['xy'], SPOTS[row['spot']])))
            if off > 1.5:
                r['flags'].append(f'brick {off:.1f} cm off its spot')
        runs.append(r)

    print(f"\n{'block':<9} {'slot':>4} {'spot':>4} {'policy':>6} {'brick':<11} {'hand px':<11} {'z low':>5} {'ask':>5} "
          f"{'shut':>5} {'jaw':>5} {'close s':>7} {'lift s':>6} {'chunk s':>7}  operator / script")
    for r in runs:
        print(f"{r['block'] + r['round']:<9} {r['slot']:>4} {r['spot']:>4} {r['policy']:>6} {r['brick']:<11} "
              f"{str(r.get('hand_px', '-')):<11} {r.get('z_low', '-')!s:>5} {r.get('z_ask', '-')!s:>5} "
              f"{r.get('z_shut', '-')!s:>5} {r.get('jaw_end', '-')!s:>5} {r.get('t_close', '-')!s:>7} {r.get('t_lift', '-')!s:>6} "
              f"{r.get('latency', '-')!s:>7}  {r['result']} / {r['cls']}"
              f"{' (' + '; '.join(r['flags']) + ')' if r['flags'] else ''}")
    counted = [r for r in runs if r['block'] != 'warmup' and not r['repeated']]
    policies = list(dict.fromkeys(r['policy'] for r in counted))
    print()
    for pol in policies:
        rs = [r for r in counted if r['policy'] == pol]
        kinds = {}
        for r in rs:
            kinds[r['cls']] = kinds.get(r['cls'], 0) + 1
        auto = [r for r in rs if r['auto'] is not None]
        agree = sum(r['auto'] == r['operator'].startswith('held') for r in auto)
        part = lambda f: f"{sum(r['ok'] for r in rs if f(r))}/{sum(1 for r in rs if f(r))}"
        inz = lambda r: 21 <= float(r['x_cm']) <= 28 and abs(float(r['y_cm'])) <= 6.5  # the sim policies' zone, by position
        print(f"{pol:>6}: {sum(r['ok'] for r in rs)}/{len(rs)}   zone {part(inz)}, outside "
              f"{part(lambda r: not inz(r))}; 2x2 {part(lambda r: '2x2' in r['brick'])}, 2x4 "
              f"{part(lambda r: '2x4' in r['brick'])}, 1x2 {part(lambda r: '1x2' in r['brick'])}; real-data range "
              f"{part(lambda r: r['spot'] in REAL_RANGE)}; interventions {sum(bool(r['intervention']) for r in rs)}\n"
              f"        script classes: {', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}; script verdict agrees "
              f"with the operator in {agree} of {len(auto)}")
    for pol in policies:
        rs = [r for r in counted if r['policy'] == pol]
        mean = lambda k: np.mean([r[k] for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else float('nan')
        print(f'{pol:>6}: time to close {mean("t_close"):.1f} s, to lift {mean("t_lift"):.1f} s, chunk {mean("latency"):.2f} s '
              f'(means over the runs that got there)')
    out = log.with_name(log.stem + '_runs.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['block', 'slot', 'spot', 'brick', 'policy', 'start', 'end', 'run_s', 't_close_s', 't_lift_s', 'chunk_s',
                    'script_verdict', 'operator', 'success', 'class', 'z_low_cm', 'jaw_end'])
        for r in runs:
            run_s = (datetime.fromisoformat(r['end']) - datetime.fromisoformat(r['start'])).total_seconds()
            w.writerow([r['block'], r['slot'], r['spot'], r['brick'], r['policy'], r['start'], r['end'], round(run_s),
                        r.get('t_close'), r.get('t_lift'), r.get('latency'), r.get('auto'), r['operator'], r['ok'],
                        r['cls'], r.get('z_low'), r.get('jaw_end')])
    print(f'per-run table for the presentation: {out}')
    slots = {}
    for r in counted:
        slots.setdefault((r['block'], r['round'], r['slot']), {})[r['policy']] = r['ok']
    print()
    for x, y in combinations(policies, 2):
        both = [v for v in slots.values() if x in v and y in v]
        only_x, only_y = sum(v[x] and not v[y] for v in both), sum(v[y] and not v[x] for v in both)
        print(f'{x} vs {y}: {len(both)} slots, both {sum(v[x] and v[y] for v in both)}, only {x} {only_x}, only {y} {only_y}, '
              f'neither {sum(not v[x] and not v[y] for v in both)}; sign test p = {sign_test(only_x, only_y):.2f}')
    print(f'\nrules fixed beforehand (incumbent: {a.incumbent}):')
    for x in policies:
        if x == a.incumbent:
            continue
        both = [v for v in slots.values() if x in v and a.incumbent in v]
        wins, losses = sum(v[x] and not v[a.incumbent] for v in both), sum(v[a.incumbent] and not v[x] for v in both)
        print(f'  {x} replaces {a.incumbent} only if it wins the differing slots by at least 4:0 -> {wins}:{losses} '
              f'{"MET" if wins >= 4 and losses == 0 else "not met"}')
    if 's4' in policies and 's4new' in policies:  # does the retraining help?
        both = [v for v in slots.values() if 's4' in v and 's4new' in v]
        wins, losses = sum(v['s4new'] and not v['s4'] for v in both), sum(v['s4'] and not v['s4new'] for v in both)
        print(f'  s4new replaces s4 only if it wins the differing slots by at least 4:0 -> {wins}:{losses} '
              f'{"MET" if wins >= 4 and losses == 0 else "not met"}')
    pi = [r for r in counted if r['policy'] == 'Pi0.5']
    if pi:
        z = [r for r in pi if r['spot'][0] == 'Z']
        ok = sum(r['ok'] for r in z) >= 7 and len(z) >= 8 and not any(r['intervention'] for r in pi) and \
            all(r['run'] == 'script' for r in pi)
        print(f"  Pi0.5 joins the demo only with >= 7 of 8 in the zone, no intervention and a script runner -> "
              f"{sum(r['ok'] for r in z)}/{len(z)} in the zone, {sum(bool(r['intervention']) for r in pi)} interventions, "
              f"{'script' if all(r['run'] == 'script' for r in pi) else 'by hand'}: {'MET' if ok else 'not met'}")
    print('notes: the top map is fitted to the operators\' grasp points (real-data policies may profit slightly); '
          '12 slots per policy only separate large differences; the operator knows which policy runs')


if __name__ == '__main__':
    main()
