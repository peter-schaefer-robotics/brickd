"""Grid eval results side by side (scripts/modal_skill_segments.py::grid_main output), on the trials all of them ran:
grasp, release and placement rates per brick kind, per distance from the base and inside/outside s4's real-arm zone.

    python scripts/v5_grid_report.py s4=runs/skill_segments/evals/v5cmp_s4_grid_ik.json \
        v5=runs/skill_segments/evals/v5cmp_v5_grid_ik.json [--out runs/v5/grid_report.md]

grasp = held after the lift (grasp_ok) / trials run; release = the policy opened the jaws itself / trials that got
to the release; placed = settled in the target plate / trials run. Zone = x 21-28 cm, |y| <= 6.5 cm (where s4 held
23 of 28 on the real arm).
"""
import argparse
import json
from pathlib import Path

import numpy as np

BANDS = [(0, .20), (.20, .25), (.25, .30), (.30, .35), (.35, .41)]


def load(path):
    rows = json.loads(Path(path).read_text())['rows']
    return {r['seed']: r for r in rows if not r.get('skip')}


def rates(rows):
    n = len(rows)
    g = sum(bool(r.get('grasp_ok')) for r in rows)
    rel = [r for r in rows if 'release_steps' in r]
    by = sum(bool(r.get('released_by_policy')) for r in rel)
    placed = sum(bool(r.get('placed')) for r in rows)
    return n, g, by, len(rel), placed


def cell(rows):
    n, g, by, nrel, placed = rates(rows)
    if not n:
        return '–'
    return f'{g}/{n} ({100 * g / n:.0f} %) · {by}/{nrel} · {placed}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('evals', nargs='+', help='name=path.json')
    p.add_argument('--out')
    a = p.parse_args()
    runs = {k: load(v) for k, v in (e.split('=', 1) for e in a.evals)}
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    names = list(runs)
    groups = {'all': lambda r: True,
              'zone (x 21-28, |y| <= 6.5 cm)': lambda r: .21 <= r['x'] <= .28 and abs(r['y']) <= .065,
              'outside the zone': lambda r: not (.21 <= r['x'] <= .28 and abs(r['y']) <= .065)}
    for lo, hi in BANDS:
        groups[f'r {100 * lo:.0f}-{100 * hi:.0f} cm'] = lambda r, lo=lo, hi=hi: lo <= np.hypot(r['x'], r['y']) < hi
    for kind in sorted({runs[names[0]][s]['kind'] for s in common}):
        groups[kind] = lambda r, kind=kind: r['kind'] == kind
    lines = [f'Trials run by all ({", ".join(names)}): {len(common)}. Cells: grasp held / run (%) · released by the policy '
             '/ reached the release · placed in the plate.', '',
             '| group | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for label, keep in groups.items():
        lines.append(f'| {label} | ' + ' | '.join(cell([runs[n][s] for s in common if keep(runs[n][s])]) for n in names) + ' |')
    errors = {n: sum('error' in runs[n][s] for s in common) for n in names}
    lines += ['', f'Errors: {errors}']
    text = '\n'.join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')


if __name__ == '__main__':
    main()
