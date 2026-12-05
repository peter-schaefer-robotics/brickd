"""Printable episode list for a recording day: which brick, which scene, which bowl and route, and the exact task text.

    python src/sorter/episode_list.py --template recording/bricks.csv   # inventory template, edit it to your bricks
    python src/sorter/episode_list.py recording/bricks.csv              # -> recording/episode_list.html and .csv

The inventory has one row per physical brick: id (its spot on the tray), colour, shape (the words of the task text),
mark (none, circle, cross, line, zigzag, stars, tape, stain), side of the mark (top, side, bottom) and test (y: kept
for testing only). The list balances the bowls (no mark -> green, circle -> pink, any other mark -> blue), the target
bricks, their spot in the field and their turn. About 10 % go straight to the bowl and about a quarter are placed
hard. Every scene has 3-5 bricks, never two of the same colour and shape, and a look-alike of the target (same colour,
other shape) when there is one. The last session (about 13 %) is the test session; only it uses the test bricks.
"""
import argparse
import csv
import html
import math
from pathlib import Path

import numpy as np

SHAPES = ['1x2 brick', '2x2 brick', '2x4 brick', '2x4 plate', 'slope', 'small curved brick', 'curved 2x3 brick', 'long curved brick']
COLOURS = ['red', 'blue', 'yellow', 'green']
REJECT_MARKS = ['cross', 'line', 'zigzag', 'stars', 'tape', 'stain']
BOWL = {'good': 'green bin', 'circle': 'pink bin', 'reject': 'blue bin'}
ROWS, COLS = ['near', 'middle', 'far'], ['left', 'right']   # field cells, seen from behind the robot
CELL_CM = {'near': 'x 16-20', 'middle': 'x 21-25', 'far': 'x 26-30', 'left': 'y +1 to +4', 'right': 'y -1 to -4'}
ON_SIDE = {'slope', 'small curved brick', 'curved 2x3 brick', 'long curved brick'}
FIELDS = ['id', 'colour', 'shape', 'mark', 'side', 'test']


def kind(brick):
    mark = brick['mark'].strip().lower()
    return 'good' if mark in ('', 'none', 'good', '-') else 'circle' if mark == 'circle' else 'reject'


def template(path):
    """Every shape in every colour without a mark, and a third more each with a circle and with other marks."""
    rows, n = [], 0
    for shape in SHAPES:
        for colour in COLOURS:
            n += 1
            rows.append({'id': n, 'colour': colour, 'shape': shape, 'mark': 'none', 'side': '', 'test': ''})
    sides = ['top', 'side', 'bottom', 'top', 'side']
    for i, shape in enumerate(s for s in SHAPES for _ in range(2)):
        n += 1
        rows.append({'id': n, 'colour': COLOURS[(i + 1) % 4], 'shape': shape, 'mark': 'circle', 'side': sides[i % 5],
                     'test': ''})
    for i, shape in enumerate(s for s in SHAPES for _ in range(2)):
        n += 1
        rows.append({'id': n, 'colour': COLOURS[(i + 2) % 4], 'shape': shape, 'mark': REJECT_MARKS[i % 6],
                     'side': sides[(i + 2) % 5], 'test': ''})
    for k in ('good', 'circle', 'reject'):  # two bricks of each kind only for testing
        for brick in [r for r in rows if kind(r) == k][-2:]:
            brick['test'] = 'y'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def read(path):
    with open(path, newline='') as f:
        rows = [{k: (r.get(k) or '').strip() for k in FIELDS} for r in csv.DictReader(f)]
    bad = [r for r in rows if r['shape'] not in SHAPES]
    if bad:
        raise SystemExit(f'unknown shape in {path}: {sorted({r["shape"] for r in bad})}; use one of {SHAPES}')
    return rows


def plan(bricks, count, per_session, seed):
    rng = np.random.default_rng(seed)
    n_test = max(10, round(0.13 * count))
    n_train = count - n_test
    sessions = max(1, math.ceil(n_train / per_session))
    size = math.ceil(n_train / sessions)
    used, cells_used = {b['id']: 0 for b in bricks}, {(r, c): 0 for r in ROWS for c in COLS}
    out, order = [], []
    for row in range(count):
        test = row >= n_train
        session = sessions + 1 if test else row // size + 1
        light = ('A' if row - n_train < n_test / 2 else 'B') if test else ('A' if session % 2 else 'B')
        if not order:
            order = list(rng.permutation(['good', 'circle', 'reject']))
        allowed = [b for b in bricks if test or b['test'] != 'y']
        pool = [b for b in allowed if kind(b) == order[0]] or allowed
        order.pop(0)
        least = min(used[b['id']] for b in pool)
        choices = [b for b in pool if used[b['id']] == least]
        target = choices[rng.integers(len(choices))]
        used[target['id']] += 1
        taken = {(target['colour'], target['shape'])}
        others = []
        look = [b for b in allowed if b['colour'] == target['colour'] and (b['colour'], b['shape']) not in taken]
        if look:
            b = look[rng.integers(len(look))]
            others.append(b)
            taken.add((b['colour'], b['shape']))
        n_bricks = int(rng.integers(3, 6))
        for i in rng.permutation(len(allowed)):
            b = allowed[i]
            if len(others) >= n_bricks - 1:
                break
            if (b['colour'], b['shape']) not in taken:
                others.append(b)
                taken.add((b['colour'], b['shape']))
        least_cell = min(cells_used.values())
        free = [c for c, k in cells_used.items() if k == least_cell]
        cell = free[rng.integers(len(free))]
        cells_used[cell] += 1
        rest = [c for c in cells_used if c != cell]
        spots = [rest[i] for i in rng.permutation(len(rest))[:len(others)]]
        turns = [int(t) for t in rng.choice([0, 30, 60, 90], 1 + len(others))]
        hard = ''
        if rng.random() < 0.25:
            options = ['at the field edge', 'touching another brick'] + (['lying on its side'] if target['shape'] in ON_SIDE else [])
            hard = options[rng.integers(len(options))]
            if hard == 'touching another brick' and others:
                hard = f'touching #{others[0]["id"]}'
                spots[0] = cell
            elif hard == 'at the field edge':
                cell = (rng.choice(['near', 'far']), cell[1])
        route = 'straight to the bowl' if row % 10 == 7 else 'via station'
        task = f'pick up the {target["colour"]} {target["shape"]} and put it in the {BOWL[kind(target)]}'
        out.append({'row': row + 1, 'session': session, 'split': 'test' if test else 'train', 'light': light,
                    'route': route, 'target': target, 'cell': cell, 'turn': turns[0], 'hard': hard, 'task': task,
                    'others': [(b, spot, t) for b, spot, t in zip(others, spots, turns[1:])]})
    return out


def describe(b):
    mark = '' if kind(b) == 'good' else f' ({b["mark"]}{", " + b["side"] if b["side"] else ""})'
    return f'#{b["id"]} {b["colour"]} {b["shape"]}{mark}'


def write(rows, out_html, out_csv):
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['row', 'session', 'split', 'light', 'route', 'target_id', 'colour', 'shape', 'mark', 'mark_side',
                    'bowl', 'task', 'target_spot', 'scene', 'hard', 'studio_episode', 'grasp_ok', 'place_ok',
                    'correction', 'note'])
        for r in rows:
            t = r['target']
            scene = '; '.join(f'{describe(b)}: {s[0]} {s[1]}, {turn} deg' for b, s, turn in r['others'])
            w.writerow([r['row'], r['session'], r['split'], r['light'], r['route'], t['id'], t['colour'], t['shape'],
                        t['mark'], t['side'], BOWL[kind(t)], r['task'], f'{r["cell"][0]} {r["cell"][1]}, {r["turn"]} deg',
                        scene, r['hard'], '', '', '', '', ''])
    e = html.escape
    parts = []
    for session in sorted({r['session'] for r in rows}):
        rs = [r for r in rows if r['session'] == session]
        lights = ' / '.join(sorted({r['light'] for r in rs}))
        body = ''.join(
            f'<tr><td>{r["row"]}</td><td><b>{e(describe(r["target"]))}</b><br>{e(r["cell"][0])} {e(r["cell"][1])}, '
            f'{r["turn"]}&deg;</td><td class=task><span>{e(r["task"])}</span> <button onclick="cp(this)">copy</button>'
            f'</td><td>{"<b>straight</b>" if r["route"].startswith("straight") else "station"}</td><td class=scene>'
            + '<br>'.join(f'{e(describe(b))}: {e(s[0])} {e(s[1])}, {turn}&deg;' for b, s, turn in r['others'])
            + f'</td><td>{e(r["hard"])}</td><td class=fill></td><td>&#9744;</td><td>&#9744;</td><td>&#9744;</td>'
              f'<td>{e(r["light"]) if r["split"] == "test" else ""}</td></tr>' for r in rs)
        kinds = {k: sum(kind(r['target']) == k for r in rs) for k in BOWL}
        parts.append(
            f'<section><h2>Session {session} &middot; {"TEST" if rs[0]["split"] == "test" else "train"} &middot; '
            f'light {lights} &middot; {len(rs)} bricks</h2><p class=dim>green {kinds["good"]}, pink {kinds["circle"]}, '
            f'blue {kinds["reject"]}; straight {sum(r["route"].startswith("straight") for r in rs)}; hard '
            f'{sum(bool(r["hard"]) for r in rs)}</p><table><tr><th>#</th><th>target: spot, turn</th><th>task text '
            '(copy into Studio)</th><th>route</th><th>other bricks: spot, turn</th><th>hard</th><th>Studio ep.</th>'
            '<th>grasp ok</th><th>place ok</th><th>corr.</th><th></th></tr>' + body + '</table></section>')
    legend = ('<p><b>Field</b> (cm from the robot base centre; left/right seen from behind the robot): '
              + ', '.join(f'{k} = {v}' for k, v in CELL_CM.items())
              + '. <b>Turn</b>: the brick\'s long side against the robot\'s forward direction. <b>Studio ep.</b>: the '
                'episode number Studio gives the accepted take. Corrections only when a real grasp failed.</p>')
    page = ('<!doctype html><html><head><meta charset="utf-8"><title>Episode list</title><style>'
            'body{font:12px system-ui,sans-serif;margin:16px;color:#111}table{border-collapse:collapse;width:100%}'
            'td,th{border:1px solid #bbb;padding:3px 5px;vertical-align:top;text-align:left}th{background:#eee}'
            '.task span{font-family:ui-monospace,monospace}.scene{font-size:11px}.fill{min-width:50px}.dim{color:#555}'
            'h2{margin:18px 0 4px;font-size:15px}button{font-size:10px}'
            '@media print{button{display:none}section{page-break-before:always}section:first-of-type{page-break-before:auto}}'
            '</style><script>function cp(b){const t=b.previousElementSibling.textContent;'
            'if(navigator.clipboard&&isSecureContext){navigator.clipboard.writeText(t)}else{const a=document.createElement'
            '("textarea");a.value=t;document.body.appendChild(a);a.select();document.execCommand("copy");a.remove()}'
            'b.textContent="copied";setTimeout(()=>b.textContent="copy",900)}</script></head><body>'
            f'<h1>Episode list</h1>{legend}' + ''.join(parts) + '</body></html>')
    Path(out_html).write_text(page)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inventory', nargs='?', help='bricks CSV (see --template)')
    p.add_argument('--template', help='write an inventory template to this path and stop')
    p.add_argument('--count', type=int, default=150)
    p.add_argument('--per-session', type=int, default=33)
    p.add_argument('--seed', type=int, default=5)
    p.add_argument('--out', help='output stem, default episode_list next to the inventory')
    a = p.parse_args()
    if a.template:
        rows = template(Path(a.template))
        print(f'{a.template}: {len(rows)} bricks; edit it to the bricks you have', flush=True)
        return
    if not a.inventory:
        p.error('give an inventory CSV, or --template to make one')
    bricks = read(a.inventory)
    rows = plan(bricks, a.count, a.per_session, a.seed)
    stem = Path(a.out) if a.out else Path(a.inventory).with_name('episode_list')
    write(rows, stem.with_suffix('.html'), stem.with_suffix('.csv'))
    print(f'{stem}.html and .csv: {len(rows)} bricks in {len({r["session"] for r in rows})} sessions', flush=True)


if __name__ == '__main__':
    main()
