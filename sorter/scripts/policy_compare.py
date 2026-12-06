#!~/so101-vla-env/bin/python
"""GRAB+, s4, the retrained s4 (s4new) and Pi0.5 on the real arm, with a human in the loop: the same bricks on the same
fixed spots, every spot grasped by all four policies one after the other, in the orders of a Williams square.

    ~/so101-vla-env/bin/python ~/compare/policy_compare.py warmup     # one uncounted run per policy (check it all works)
    ~/so101-vla-env/bin/python ~/compare/policy_compare.py --s4new ~/so101-models/<folder>   # main block: 12 x 4 = 48 runs
    ~/so101-vla-env/bin/python ~/compare/policy_compare.py onebytwo   # 3 slots with the blue 1x2 (12 runs), if there is time
    ~/so101-vla-env/bin/python ~/compare/policy_compare.py --without Pi0.5   # leave a policy out
    ~/so101-vla-env/bin/python ~/compare/policy_compare.py --from 7   # resume a block at slot 7
    ~/so101-vla-env/bin/python ~/compare/policy_compare.py --round 2  # the main block again
    ~/so101-vla-env/bin/python ~/compare/policy_compare.py --spots    # only draw the spots onto the reference top picture

Per run you lay the named brick on its spot (studs up, edges square to the table's front edge, a 2x4 with its long
side left-right), hands out, Enter. The policy grasps it: one run of ~/grasp --trials 1 (from the rest pose: survey,
detect, IK start, the policy's chunks, hold-still close, the script's verdict, a held brick set down near its spot,
park); the slot's brick is named on the command line, so a real-data policy gets a fixed prompt. Pi0.5 runs the same
way through ~/grasp_pi05.py (its own start pose); without it, by hand from Studio, as the operator sheet says. After each run you
answer: held? (y = lifted clear, >= 2.5 cm, and held until it was set down, or 3 s by hand; n; f = held, then fell),
and did you intervene during the run? (Enter = no; s = stopped it by a stop rule; p = moved or held the brick;
a = helped the arm or gripper; d = detection or prompt wrong: the run is repeated once and the spoiled one does not
count; or a few words). Re-laying the brick between runs is not an intervention.

Success, the same for every policy: your "held" and no intervention. The script's own verdict is kept next to it.
Stop a run (Ctrl+C) only by the stop rules: the arm presses on the table, the gripper leaves the brick by more than
about 5 cm, it heads for a bowl, the station or a person, or nothing happens for 10 s.
Fixed beforehand: a challenger replaces the policy the demo uses only if it wins the slots where the two differ by at
least 4:0; Pi0.5 joins only with >= 7 of 8 in the zone, no intervention and a script runner; Pi0.5 is left out after
0 of its first 4.

Order: each slot runs all four policies back to back, in the rows of a Williams square (each row three times in the
main block): every policy is first, second, third and fourth 3 times and directly follows every other policy 3 times;
outside the zone, among the 2x2s inside and among the 2x4s inside every policy holds every place once (--round 2
reverses every order). All script runs are without the
emergency close (--no-rescue-close).
Log: ~/so101-data/grasp_tests/policy_compare_<date>.csv; evaluate with policy_compare_report.py.
"""
import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

H = Path.home()
GRASP = H / 'grasp'
COMMON = ['--go', '--trials', '1', '--no-rescue-close']
# name -> how to run one grasp; cmd None = run by hand (the operator types the result)
POLICIES = {
    'GRAB+': dict(cmd=[str(GRASP), '-c', str(H / 'so101-models/grabplus_latest'), *COMMON]),
    's4': dict(cmd=[str(GRASP), '-c', 's4', *COMMON]),
    # end-to-end policies, from their own home pose, through Julian's chain (one brick on the table): xo = XO navigates
    # to the brick itself, grasps, carries to the station and a plate (bash ~/chain_policy.sh xo); the wrapper starts
    # the sort over the chain's API and waits until the chain is idle again
    'xo': dict(chain=True, cmd=None, how='chain: bash ~/chain_policy.sh xo (page http://<robot-laptop-ip>:18800)'),
    # pi0.5_real_v3: Julian's Pi0.5 on ~100 real episodes (checkpoint ~/so101-models/real_v3b/ckpt_005855_best): only by hand through a runner Julian approves
    # (his own v3 runner drove the arm into the table at 04:00); the operator starts the pick there
    'pi0.5_real_v3': dict(cmd=None, how="pi0.5_real_v3 (Julian's Pi0.5, checkpoint real_v3b/ckpt_005855_best): start the pick on the runner Julian approved, from its "
                                   'own home pose; stop it by the stop rules'),
    # s4 retrained with +50 % simulation data (s4-retrain session); its folder comes from --s4new
    's4new': dict(cmd=[str(GRASP), '-c', '{s4new}', *COMMON]),
    # Pi0.5 runs through ~/grasp_pi05.py when it and ~/pi05_studio_policy.py are on the laptop (set in main; the
    # brick's words are appended, so its prompt is the slot's, not the detection's); by hand from Studio otherwise.
    'Pi0.5': dict(cmd=None, how='Studio: model pi05_pathA_early_lora32, prompt "pick up the {brick} brick"; start with '
                                'the leader 5.5 cm over the table, 1.3 cm further out than the brick, gripper closed; '
                                'stop when it is lifted, at most 10 s (Studio needs we\'s Hugging Face token for '
                                'the gated PaliGemma tokenizer; the script runner does not)'),
}
# spots (cm): x out from the base's turning axis, y to its left. Z = inside the zone where the sim policies grasped
# (x 21-28, |y| <= 6.5), O = outside it
SPOTS = {'Z1': (22.0, 0.0), 'Z2': (25.0, 0.0), 'Z3': (28.0, 0.0), 'Z4': (23.5, 4.0), 'Z5': (26.5, 4.0),
         'Z6': (23.5, -4.0), 'Z7': (26.5, -4.0), 'Z8': (25.0, -6.0),
         'O1': (30.5, 0.0), 'O2': (19.5, -7.5), 'O3': (25.0, -8.5), 'O4': (29.0, 3.5)}
# O2 is off the parked gripper (the rest pose's gripper frame lies at x 18.3, y -0.5, 2.9 cm high); O4 is the routing
# boundary (x 29). The real-data range (the operators' grasps, x 24.8-31.7, |y| <= ~4.5) covers Z2 Z3 Z5 Z7 O1 O4.
REAL_RANGE = {'Z2', 'Z3', 'Z5', 'Z7', 'O1', 'O4'}
# the five bricks of the real recordings (Pi0.5's prompts name them): orange, red, green 2x2, green 2x4, blue 1x2
NAMES = list(POLICIES)  # GRAB+, s4, s4new, Pi0.5
# Williams square for four policies: every policy once in every place of each row set, and every policy directly
# follows every other one exactly once per square
WILLIAMS = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
# Any three policies (e.g. GRAB+, s4, Pi0.5; or s4v5, s4v5b, s4) go through all six orders, each twice in the main
# block (PERM3_IDX on the order given; each policy 4x first, second and third, near balanced inside/outside and per
# size). Four go through the Williams square. Two policies alone (--only A B, e.g. s4new s4
# as a later block) take turns in ABBA order over the slots (each first 6x; 2:2 in every group of four).
PERM3_IDX = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]  # for GRAB+, s4, Pi0.5: G-s4-P, G-P-s4, ...
# (spot, brick, row of the Williams square, order of the three): each row three times in the main block, and within
# each group of four slots (outside the zone; 2x2 inside; 2x4 inside) every row once, so there every policy is first,
# second, third and fourth once (a second round reverses every order)
BLOCKS = {
    'main': [('Z2', 'orange 2x2', 1, 0), ('Z1', 'green 2x4', 2, 3), ('O1', 'red 2x2', 0, 4), ('Z5', 'green 2x4', 3, 1),
             ('Z6', 'green 2x2', 2, 2), ('O3', 'green 2x4', 1, 5), ('Z3', 'orange 2x2', 3, 3), ('Z8', 'green 2x4', 0, 0),
             ('O2', 'green 2x4', 2, 1), ('Z7', 'red 2x2', 0, 4), ('Z4', 'green 2x4', 1, 5), ('O4', 'orange 2x2', 3, 2)],
    'onebytwo': [('Z2', 'blue 1x2', 0, 0), ('Z5', 'blue 1x2', 1, 3), ('Z7', 'blue 1x2', 2, 4)],
    # the 30-minute benchmark (user, 6.12. ~11:55): 3 bricks per policy, inside every policy's zone and the real-data
    # range; the order rotates per slot
    'quick': [('Z2', 'orange 2x2', 0, 0), ('Z5', 'green 2x4', 1, 3), ('Z7', 'red 2x2', 2, 4)],
    'warmup': [('Z2', 'orange 2x2', 0, 0)],
}
S4NEW = [str(H / 'so101-models/s4new_latest')]  # set by --s4new
CHAIN_URL = ['http://127.0.0.1:18800']  # the chain's page on the laptop (--chain-url)
DROP_AFTER = {'Pi0.5': 4}  # fixed beforehand: a challenger with 0 of its first 4 held is left out
INTERVENTIONS = {'s': 'stopped the run', 'p': 'moved or held the brick', 'a': 'helped the arm or gripper',
                 'd': 'detection or prompt wrong'}


TABLE = H / 'compare/table_bricks.json'  # [{"x", "y", "colour", "shape"}] from where_bricks.py: the 'table' block
AT = [None]  # (x, y) cm of the brick this run targets (table block): every command goes through grasp_at.py
RUN_LIMIT = [90.0]  # s: a run that is still waiting (e.g. a start out of reach) gets Ctrl+C (it parks itself)


def auto_verdict(since):
    """The grasp test's own verdict for the run that began at `since` (its CSV line), or None."""
    f = H / f'so101-data/grasp_tests/{since:%Y-%m-%d}.csv'
    if not f.exists():
        return None
    rows = [r for r in csv.reader(open(f)) if r and r[0][:4].isdigit() and r[0] >= since.isoformat(timespec='seconds')]
    return (rows[-1][4] == 'True') if rows else None


def table_block():
    import json as js
    bricks = js.loads(TABLE.read_text())
    slots = []
    for i, b in enumerate(bricks):
        name = f'B{i + 1}'
        SPOTS[name] = (float(b['x']), float(b['y']))
        slots.append((name, f"{b['colour']} {b['shape']}", i % 4, [0, 3, 4, 2, 5, 1][i % 6]))
    return slots


def order(slot, k, active, round_no=1):
    """The policies' order for slot number k: the Williams row with all four, the six orders with the three without
    s4new, ABBA with two, the Williams row's order otherwise; a second round reverses it."""
    _, _, row, perm3 = slot
    active = list(active)
    if len(active) == 4:
        o = [active[i] for i in WILLIAMS[row]]
    elif len(active) == 3:  # the six orders of the three, as positions in `active`
        o = [active[i] for i in PERM3_IDX[perm3]]
    elif len(active) == 2:
        o = active if (k - 1) % 4 in (0, 3) else active[::-1]
    else:  # five or more: rotate by two places per slot
        r = (2 * (k - 1)) % len(active)
        o = active[r:] + active[:r]
    return o if round_no % 2 else o[::-1]


def pi05_scripted():
    """Pi0.5 runs from a script: ~/grasp_pi05.py (~/grasp with Studio's Pi0.5 through pi05_studio_policy.py in Studio's
    container; its own start pose, gripper closed, no centring) next to the Pi0.5 server's client."""
    return (H / 'grasp_pi05.py').exists() and (H / 'pi05_studio_policy.py').exists()


def arm_free():
    out = subprocess.run('fuser /dev/ttyACM* /dev/video* 2>/dev/null', shell=True, capture_output=True, text=True)
    return not out.stdout.strip()


def draw_spots(out=H / 'compare/spots.jpg', zoom=3):
    """The spots (a 2x2's outline each) on the reference top picture, cut out around them and enlarged."""
    import cv2
    import numpy as np
    sys.path.insert(0, str(H / 'ik_teacher'))
    from ik_teacher_lib import TopMap
    m = TopMap(H / 'ik_teacher/ik_teacher_calib.json')
    img = cv2.imread(str(H / 'ik_teacher/ref_top.jpg'))
    corners = m.px(np.array([[x / 100, y / 100] for x in (17, 33) for y in (-11, 11)]))
    u0, v0 = np.maximum(np.floor(corners.min(0)).astype(int) - 30, 0)
    u1, v1 = np.ceil(corners.max(0)).astype(int) + 30
    crop = cv2.resize(img[v0:v1, u0:u1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    px = lambda x, y: tuple(int(round(v)) for v in (m.px(np.array([x / 100, y / 100])) - [u0, v0]) * zoom)

    def poly(pts, colour, width=2):
        cv2.polylines(crop, [np.array([px(x, y) for x, y in pts], np.int32)], True, colour, width)
    poly([(21, -6.5), (28, -6.5), (28, 6.5), (21, 6.5)], (255, 200, 0))
    for x in (20, 25, 30):
        cv2.line(crop, px(x, -10), px(x, 10), (150, 150, 150), 1)
        cv2.putText(crop, f'x {x}', px(x, -11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 2)
    cv2.line(crop, px(17, 0), px(33, 0), (150, 150, 150), 1)
    for name, (x, y) in SPOTS.items():
        h, col = 1.59, (0, 0, 255) if name[0] == 'Z' else (200, 0, 200)
        poly([(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)], col, 2)
        u, v = px(x, y)
        cv2.putText(crop, name, (u - 12, v + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
        cv2.putText(crop, name, (u - 12, v + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
    cv2.putText(crop, 'blue frame: zone x 21-28, |y| <= 6.5   red: Z spots   magenta: O spots (outside)', (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), crop)
    print(f'saved {out} ({crop.shape[1]}x{crop.shape[0]})')


def chain_sort(url, timeout=180.0):
    """One sort by the chain (the brick on the table): POST /api/autosort, then wait until its phase is idle again.
    Returns (exit code 0 = idle again / 1 = refused / 2 = timeout, stopped by Ctrl+C)."""
    import json as js
    import urllib.request

    def call(path, body=None):
        req = urllib.request.Request(url + path, data=None if body is None else js.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'}, method='GET' if body is None else 'POST')
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, (js.loads(r.read() or b'{}') if r.status == 200 else {})
    try:
        status, _ = call('/api/autosort', {'by': 'class'})
    except Exception as ex:
        print(f'  the chain did not take the sort: {ex}')
        return 1, False
    t0, busy_seen = time.time(), False
    try:
        while time.time() - t0 < timeout:
            time.sleep(1.0)
            try:
                phase = call('/api/state')[1].get('phase', '')
            except Exception:
                continue
            busy_seen = busy_seen or phase in ('planning', 'running')
            if busy_seen and phase in ('idle', 'asking'):
                return 0, False
        print(f'  the chain is still busy after {timeout:.0f} s (STOP on its page if needed)')
        return 2, False
    except KeyboardInterrupt:
        call('/api/stop', {})
        print('  (Ctrl+C: sent STOP to the chain)', flush=True)
        return 3, True


def run_policy(name, brick):
    """One grasp by the policy; returns (exit code or None, stopped by Ctrl+C, result typed by hand or None)."""
    pol = POLICIES[name]
    if pol.get('chain'):
        return (*chain_sort(CHAIN_URL[0]), None)
    if pol['cmd'] is None:
        print(f'  {name} has no script runner here: {pol["how"].format(brick=brick)}')
        input(f'  Run {name} now by hand (Studio), then Enter here: ')
        return None, False, None
    cmd = [c.format(s4new=S4NEW[0]) for c in pol['cmd']]
    if AT[0] is not None:  # only the brick at this slot (several lie on the table)
        py, at = str(H / 'so101-vla-env/bin/python'), ['--at', f'{AT[0][0]:g}', f'{AT[0][1]:g}']
        if cmd[0] == str(GRASP):
            cmd = [py, str(H / 'compare/grasp_at.py'), *at, *cmd[1:]]
        elif cmd[1].endswith('grasp_pi05.py'):
            cmd = [py, str(H / 'compare/grasp_at.py'), *at, '--pi05', *cmd[2:]]
    proc = subprocess.Popen(cmd + brick.split())  # a fixed prompt for real-data policies
    stopped, t0, nudged = False, time.time(), False
    while True:  # never kill ~/grasp: on Ctrl+C it gets the same signal and parks the arm itself
        try:
            rc = proc.wait(timeout=1.0)
            return rc, stopped, None
        except subprocess.TimeoutExpired:
            if not nudged and time.time() - t0 > RUN_LIMIT[0]:
                import signal
                proc.send_signal(signal.SIGINT)  # as the operator's Ctrl+C: ~/grasp parks the arm and ends
                nudged = True
                print(f'  (still running after {RUN_LIMIT[0]:.0f} s: sent Ctrl+C, it parks the arm)', flush=True)
        except KeyboardInterrupt:
            stopped = True
            print('  (Ctrl+C: ~/grasp parks the arm, waiting for it)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('block', nargs='?', default='main', choices=[*BLOCKS, 'table'],
                   help="main, quick, onebytwo, warmup, or table (the bricks as they lie, from where_bricks.py)")
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--from', dest='first', type=int, default=1, help='first slot of the block')
    p.add_argument('--without', nargs='*', default=[], help='leave these policies out (e.g. s4new until it is ready)')
    p.add_argument('--only', nargs='*', default=[], help='only these policies, in this order, e.g. --only s4new s4 (two: ABBA)')
    p.add_argument('--add', nargs='*', default=[], metavar='NAME=FOLDER',
                   help='more checkpoints run through ~/grasp like s4, e.g. --add s4v5=~/so101-models/X s4v5b=~/so101-models/Y')
    p.add_argument('--s4new', default=S4NEW[0], help='folder of the retrained s4 (default ~/so101-models/s4new_latest)')
    p.add_argument('--chain-url', default=CHAIN_URL[0], help='the chain\'s page, for xo (default %(default)s)')
    p.add_argument('--auto', action='store_true', help='no questions: the script\'s verdict is the result (marked auto), '
                   'runs follow each other after a 3 s countdown (Ctrl+C stops)')
    p.add_argument('--skip-done', action='store_true', help='skip the runs of this block and round already in today\'s log')
    p.add_argument('--spots', action='store_true', help='only draw the spots onto the reference top picture')
    a = p.parse_args()
    CHAIN_URL[0] = a.chain_url
    if a.spots:
        draw_spots()
        return
    S4NEW[0] = str(Path(a.s4new).expanduser())
    if pi05_scripted():  # the same execution and verdict as the others, its own start pose
        POLICIES['Pi0.5'] = dict(cmd=[str(H / 'so101-vla-env/bin/python'), str(H / 'grasp_pi05.py'), *COMMON])
    print(f"Pi0.5 runs {'from the script (~/grasp_pi05.py)' if POLICIES['Pi0.5']['cmd'] else 'by hand from Studio'}")
    for item in a.add:  # e.g. s4v5=~/so101-models/s4_v5: one more policy, run like s4
        name, _, folder = item.partition('=')
        folder = Path(folder).expanduser()
        if not (folder / 'config.json').exists():
            sys.exit(f'--add {item}: no checkpoint (config.json) in {folder}')
        POLICIES[name] = dict(cmd=[str(GRASP), '-c', str(folder), *COMMON])
        NAMES.append(name)
    e2e = ('xo', 'pi0.5_real_v3')  # their own block: --only xo, --only pi0.5_real_v3 (one runner holds the arm at a time)
    active = [n for n in (a.only or [n for n in NAMES if n not in e2e]) if n not in a.without]
    if len([n for n in active if n in e2e]) > 1 or (any(n in e2e for n in active) and len(active) > 1):
        sys.exit('an end-to-end policy runs alone: --only xo, or --only pi0.5_real_v3 (their runners hold the arm)')
    unknown = [n for n in active if n not in POLICIES]
    if unknown or not active:
        sys.exit(f'unknown policies {unknown}: choose from {NAMES}')
    left_out = set(NAMES) - set(active)
    print(f'policies: {", ".join(active)}')
    if 's4new' not in left_out and not (Path(S4NEW[0]) / 'config.json').exists():
        sys.exit(f'no retrained s4 at {S4NEW[0]}: give its folder with --s4new, or leave it out with --without s4new')
    log = H / f'so101-data/grasp_tests/policy_compare_{datetime.now():%Y-%m-%d}.csv'
    new = [not log.exists()]
    tally = {n: [0, 0] for n in POLICIES}  # counted runs, held, this session (for the drop rule)

    def write(row):
        with open(log, 'a', newline='') as f:
            w = csv.writer(f)
            if new[0]:
                w.writerow(['block', 'round', 'slot', 'spot', 'x_cm', 'y_cm', 'brick', 'policy', 'turn', 'start', 'end',
                            'exit', 'run', 'operator', 'intervention'])
                new[0] = False
            w.writerow(row)

    done = set()
    if a.skip_done and log.exists():
        for r in csv.DictReader(open(log)):
            if not r['intervention'].endswith('(repeated)'):
                done.add((r['block'], r['round'], r['slot'], r['policy']))
    print(__doc__.split('\n\n')[2])
    slots = table_block() if a.block == 'table' else BLOCKS[a.block]
    if a.block == 'table':
        print('bricks as they lie: ' + '; '.join(f'{n} {b} at ({SPOTS[n][0]:g}, {SPOTS[n][1]:g}) cm' for n, b, *_ in slots))
    for k in range(a.first, len(slots) + 1):
        spot, brick = slots[k - 1][:2]
        x, y = SPOTS[spot]
        AT[0] = (x, y) if a.block == 'table' else None
        for i, name in enumerate(order(slots[k - 1], k, active, a.round)):
            if name in left_out:
                continue
            for attempt in (1, 2):  # a run spoiled by a wrong detection or prompt is repeated once
                if (a.block, str(a.round), str(k), name) in done:
                    print(f'  slot {k}, {name}: already in the log, skipped')
                    ans = 's'
                elif a.auto:
                    print(f'\n[{a.block} {a.round}, brick {k}/{len(slots)} = {brick} at ({x:g}, {y:+g}) cm, run {i + 1}/{len(active)}: '
                          f'{name}] starts in 3 s (Ctrl+C stops)', flush=True)
                    try:
                        time.sleep(3.0)
                        ans = ''
                    except KeyboardInterrupt:
                        print('  stopped before the run')
                        return
                elif a.block == 'table':
                    ans = input(f'\n[table, brick {k}/{len(slots)} = {brick} at ({x:g}, {y:+g}) cm, run {i + 1}/{len(active)}: '
                                f'{name}] the brick lies where it is (put it back if it was pushed far); hands out, '
                                'Enter = go, s = skip, q = quit: ').strip().lower()
                else:
                    ans = input(f'\n[{a.block} {a.round}, slot {k}/{len(slots)}, run {i + 1}/{len(active)}: {name}] Lay the {brick} '
                            f'{"again " if i or attempt > 1 else ""}on {spot} (x {x:g}, y {y:+g} cm), studs up, hands out; '
                            'Enter = go, s = skip, q = quit: ').strip().lower()
                if ans == 'q':
                    return
                if ans == 's':
                    break
                if POLICIES[name]['cmd'] is not None and not POLICIES[name].get('chain') and not arm_free():
                    print('  the arm or a camera is in use by another program: nothing started (resume with --from)')
                    return
                t0 = datetime.now()
                rc, stopped, _ = run_policy(name, brick)
                t1 = datetime.now()
                held, iv = '', ''
                if a.auto:  # the script's verdict for this run (its log line), as the result
                    got = auto_verdict(t0)
                    held = 'y' if got else 'n'
                    print(f'  auto verdict: {"held" if got else "missed" if got is False else "no verdict (not run to the end)"}')
                while held not in ('y', 'n', 'f'):
                    held = input('  Held? y = lifted clear (>= 2.5 cm) and held until it was set down (or 3 s by hand), '
                                 'n = not, f = held, then fell: ').strip().lower()
                if not a.auto:
                    iv = input('  Intervened during the run? Enter = no, s = stopped it (stop rule), p = moved/held the '
                               'brick, a = helped the arm/gripper, d = detection/prompt wrong (run repeated once), or words: ').strip()
                if stopped and not iv:
                    iv = 's'
                repeat = iv.lower() == 'd' and attempt == 1
                iv_text = INTERVENTIONS.get(iv.lower(), iv) + (' (repeated)' if repeat else '')
                write([a.block, a.round, k, spot, x, y, brick, name, i + 1, t0.isoformat(timespec='seconds'),
                       t1.isoformat(timespec='seconds'), '' if rc is None else rc,
                       'chain' if POLICIES[name].get('chain') else 'manual' if POLICIES[name]['cmd'] is None else 'script',
                       {'y': 'held', 'n': 'missed', 'f': 'fell'}[held] + (' (auto)' if a.auto else ''), iv_text])
                if stopped:
                    print(f'  stopped by Ctrl+C; resume with --from {k}')
                    return
                if not repeat:
                    if a.block != 'warmup':
                        tally[name][0] += 1
                        tally[name][1] += held == 'y' and not iv
                    break
            n_runs, n_held = tally[name]
            if name in DROP_AFTER and n_runs == DROP_AFTER[name] and n_held == 0 and name not in left_out:
                if input(f'  {name}: 0 of {n_runs} held (the drop rule). Enter = leave {name} out from now on, '
                         'k = keep it: ').strip().lower() != 'k':
                    left_out.add(name)
                    print(f'  {name} left out; resume later with --without {name} if you restart')
    print(f'\nBlock {a.block} done. Log: {log}\nEvaluate: ~/so101-vla-env/bin/python ~/compare/policy_compare_report.py')


if __name__ == '__main__':
    main()
