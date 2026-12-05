"""Label and cut recorded episodes by hand in the browser: one take per brick into the pieces the policies train on.

    python cut_episodes.py /path/to/dataset                        # then open http://localhost:8092
    uv run --with pyarrow --with numpy python cut_episodes.py ...   # where LeRobot is not installed

Reads LeRobot datasets as Physical AI Studio writes them (v3.0; v2.1 too). Plays all cameras of an episode in sync
(use Chrome or Firefox: the videos are AV1), plots the leader's gripper and the arm's speed, and suggests five marks
from the pauses the operator makes:

  1 above_brick   stopped ~5 cm above the brick               path A grasp starts
  2 lifted        brick lifted 4-5 cm, pause starts           path B pick and path A grasp end
  3 place_start   leaving the station (or the lift pause)     path B place starts
  4 above_bin     above the bowl, just before opening         path A release starts
  5 released      brick dropped                               place and release end

Labels are clicked in a table, nothing has to be typed while recording: the brick (colour, shape, its mark and on
which side), where it went, the route, and what worked. The prompts follow from them ("pick up the red 2x4 brick",
"put the brick in the green bin"); they can still be edited. An episode is done when the brick and bowl are labelled
and the marks of the parts that worked are set (or when it is discarded).

Keys: space play/pause, left/right one frame (shift: ten), 1-5 set a mark at the playhead, Enter confirm and next,
n/p next/previous episode. Every change is saved at once next to the dataset: <dataset>.cuts.json (everything),
<dataset>.labels.csv (one row per episode) and <dataset>.segments.csv (the pieces: frame ranges, path, prompt).
Correction episodes give no path A pieces; failed parts give none.

Labelling as a team:

    python cut_episodes.py split <dataset> --people anna,ben,carl     # blocks of episodes, prints each one's commands
    python cut_episodes.py pack <dataset> <copy> --episodes 0-29      # light copy: colour videos those episodes need
    python cut_episodes.py <copy> --labeller anna --episodes 0-29     # labels go to <copy>.cuts.anna.json
    python cut_episodes.py merge <dataset> *.cuts.*.json              # one .cuts.json + tables; gaps, double work
"""
import argparse
import csv
import glob
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
import pyarrow.parquet as pq

MARKS = [('above_brick', 'above the brick'), ('lifted', 'lifted'), ('place_start', 'place starts'),
         ('above_bin', 'above the bowl'), ('released', 'released')]
VOCAB = {
    'colour': ['red', 'orange', 'yellow', 'green', 'blue', 'pink', 'purple', 'white', 'black', 'grey', 'brown'],
    'shape': ['1x2 brick', '2x2 brick', '2x4 brick', '2x4 plate', 'slope', 'small curved brick', 'curved 2x3 brick',
              'long curved brick'],
    'mark': ['none', 'circle', 'cross', 'line', 'zigzag', 'stars', 'tape', 'stain'],
    'side': ['top', 'side', 'bottom'],
    'bin': ['green bin', 'pink bin', 'blue bin', 'none'],
}
LABEL_FIELDS = ['colour', 'shape', 'mark', 'side', 'bin']


def runs(mask):
    """(start, end) of every run of True, end exclusive."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def from_task(task):
    """What a Studio task text already says: brick and bowl from "pick up the X and put it in the Y bin", the route
    from "Pick, Inspect, Place"."""
    out = {}
    m = re.match(r'\s*pick up the (.+?)\s+and\s+(?:put|place|drop)\s+it\s+(?:in|into)\s+the\s+(.+?)\s*\.?\s*$', task, re.I)
    if m:
        brick, out['bin'] = m.group(1).lower(), m.group(2).lower()
        shape = next((s for s in sorted(VOCAB['shape'], key=len, reverse=True) if brick.endswith(s)), None)
        if shape:
            out['shape'], out['colour'] = shape, brick[:-len(shape)].strip()
    low = task.lower()
    if 'inspect' in low:
        out['route'] = 'station'
    elif re.search(r'pick\W+place', low):
        out['route'] = 'direct'
    return out


def prompts_for(label):
    pick = ' '.join(['pick up the'] + [w for w in (label.get('colour'), label.get('shape')) if w]) if label.get('shape') else ''
    place = f'put the brick in the {label["bin"]}' if label.get('bin') and label.get('bin') != 'none' else ''
    return pick, place


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        self.fps = float(self.info['fps'])
        feats = self.info['features']
        self.video_keys = [k for k, f in feats.items() if f.get('dtype') == 'video'  # depth maps: no browser plays them
                           and not (f.get('info') or {}).get('is_depth_map') and not k.endswith('_depth')]
        names = (feats.get('action') or feats.get('observation.state') or {}).get('names') or []
        if isinstance(names, dict):
            names = next(iter(names.values()), [])
        names = [str(n) for n in names]
        self.grip = next((i for i, n in enumerate(names) if 'gripper' in n), max(len(names) - 1, 5))
        self.roll = next((i for i, n in enumerate(names) if 'wrist_roll' in n), None)
        self.v3 = str(self.info.get('codebase_version', '')).startswith('v3')
        self.episodes = self.read_episodes()
        self.frames = self.read_frames()

    def read_episodes(self):
        eps = {}
        if self.v3:
            for f in sorted(glob.glob(str(self.root / 'meta/episodes/**/*.parquet'), recursive=True)):
                for row in pq.read_table(f).to_pylist():
                    tasks = row.get('tasks') or ['']
                    videos = {}
                    for k in self.video_keys:
                        c, n = row.get(f'videos/{k}/chunk_index'), row.get(f'videos/{k}/file_index')
                        if c is not None:
                            path = self.info['video_path'].format(video_key=k, chunk_index=c, file_index=n)
                            videos[k] = (path, float(row.get(f'videos/{k}/from_timestamp') or 0))
                    eps[int(row['episode_index'])] = {'length': int(row['length']), 'videos': videos,
                                                      'task': tasks[0] if isinstance(tasks, list) else str(tasks)}
        else:
            size = int(self.info.get('chunks_size', 1000))
            for line in (self.root / 'meta/episodes.jsonl').read_text().splitlines():
                row = json.loads(line)
                i = int(row['episode_index'])
                videos = {k: (self.info['video_path'].format(episode_chunk=i // size, video_key=k, episode_index=i), 0.)
                          for k in self.video_keys}
                eps[i] = {'length': int(row['length']), 'videos': videos, 'task': (row.get('tasks') or [''])[0]}
        return dict(sorted(eps.items()))

    def read_frames(self):
        out = {}
        for f in sorted(glob.glob(str(self.root / 'data/**/*.parquet'), recursive=True)):
            table = pq.read_table(f)
            cols = set(table.column_names)
            ep = np.asarray(table.column('episode_index').to_pylist())
            idx = np.asarray(table.column('frame_index').to_pylist())
            act = np.asarray(table.column('action' if 'action' in cols else 'observation.state').to_pylist(), np.float32)
            state = np.asarray(table.column('observation.state').to_pylist(), np.float32) if 'observation.state' in cols else act
            for e in np.unique(ep):
                sel = np.where(ep == e)[0]
                sel = sel[np.argsort(idx[sel])]
                prev = out.get(int(e))
                part = {'action': act[sel], 'state': state[sel]}
                out[int(e)] = part if prev is None else {k: np.concatenate([prev[k], part[k]]) for k in part}
        return out

    def suggest(self, e):
        """Marks from the pauses and the leader's gripper: the longest inner gripper plateau is the hold."""
        fr, fps = self.frames.get(e), self.fps
        out = {'marks': {k: None for k, _ in MARKS}, 'route': 'station', 'motion_start': 0}
        if fr is None or len(fr['state']) < fps:
            return out
        q, g, n = fr['state'], fr['action'][:, self.grip], len(fr['state'])
        keep = [i for i in range(q.shape[1]) if i not in (self.grip, self.roll)]
        v = np.r_[0, np.linalg.norm(np.diff(q[:, keep], axis=0), axis=1)] * fps
        v = np.convolve(v, np.ones(3) / 3, 'same')
        ref = np.percentile(v, 95)
        if ref <= 0:
            return out
        merged = []  # pauses: under 15 % of the arm's typical speed, well above the joints' reading noise
        for a, b in runs(v < 0.15 * ref):  # joining gaps under 0.3 s (a wrist turn at the station)
            if merged and a - merged[-1][1] < 0.3 * fps:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        pauses = [p for p in merged if p[1] - p[0] >= 0.25 * fps]
        if pauses and pauses[0][0] == 0:
            out['motion_start'] = int(pauses[0][1])
        lo, hi = np.percentile(g, [5, 95])
        if hi - lo < 1e-3:
            return out
        high = g > (lo + hi) / 2
        plateaus = [p for flag in (True, False) for p in runs(high == flag) if p[0] > 0 and p[1] < n]
        if not plateaus:
            return out
        closed, opened = max(plateaus, key=lambda p: p[1] - p[0])
        pad, sec = int(0.15 * fps), lambda f: round(float(f) / fps, 3)
        around = lambda p, f: p[0] - pad <= f <= p[1] + pad
        marks = out['marks']
        before = [p for p in pauses if p[1] <= closed and not around(p, closed)]
        if before:
            marks['above_brick'] = sec(before[-1][1])
        lift = next((p for p in pauses if p[0] >= closed and not around(p, closed) and p[1] <= opened), None)
        if lift:
            marks['lifted'] = sec(lift[0])
            middle = [p for p in pauses if p[0] >= lift[1] and p[1] <= opened and not around(p, opened)]
            station = max(middle, key=lambda p: p[1] - p[0], default=None)
            if station and station[1] - station[0] >= 1.2 * fps:
                marks['place_start'] = sec(station[1])
            else:
                out['route'], marks['place_start'] = 'direct', sec(lift[1])
        bin_pause = [p for p in pauses if p[0] <= opened and (not lift or p[0] >= lift[1])]
        if bin_pause:
            marks['above_bin'] = sec(max(bin_pause[-1][0], opened - int(0.25 * fps)))
        marks['released'] = sec(min(n - 1, opened + int(0.5 * fps)))
        return out


def label_missing(cut):
    """What still has to be clicked before the labels are complete."""
    label = cut.get('label') or {}
    need = ['colour', 'shape', 'mark', 'bin'] + (['side'] if label.get('mark') not in (None, '', 'none') else [])
    return [k for k in need if not label.get(k)]


def table_paths(cuts_path):
    """<stem>.cuts[.<labeller>].json -> <stem>.labels[.<labeller>].csv and <stem>.segments[.<labeller>].csv"""
    m = re.match(r'(.*)\.cuts(\.[^./]+)?\.json$', str(cuts_path))
    stem, who = (m.group(1), m.group(2) or '') if m else (str(cuts_path), '')
    return f'{stem}.labels{who}.csv', f'{stem}.segments{who}.csv'


def write_tables(store, cuts_path):
    labels_csv, segments_csv = table_paths(cuts_path)
    flags = ['route', 'pick_ok', 'place_ok', 'inspected', 'correction', 'disturbed', 'discard']
    with open(labels_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['episode', 'done', 'labeller', 'task'] + LABEL_FIELDS + flags + ['notes', 'pick_prompt',
                                                                                     'place_prompt'] + [k for k, _ in MARKS])
        for e in sorted(store['episodes'], key=int):
            c = store['episodes'][e]
            label = c.get('label') or {}
            w.writerow([e, c.get('done'), c.get('labeller', ''), c.get('task', '')] + [label.get(k, '') for k in LABEL_FIELDS]
                       + [c.get(k, '') for k in flags] + [c.get('notes', ''), c.get('pick_prompt', ''), c.get('place_prompt', '')]
                       + [(c.get('marks') or {}).get(k) for k, _ in MARKS])
    with open(segments_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['episode', 'segment', 'path', 'start_frame', 'end_frame', 'prompt'])
        for e in sorted(store['episodes'], key=int):
            for seg in store['episodes'][e].get('segments', []):
                w.writerow([e, seg['name'], seg['path'], seg['start'], seg['end'], seg['prompt']])


def parse_episodes(spec):
    """'0-29,35,40-44' -> {0..29, 35, 40..44}"""
    out = set()
    for part in filter(None, (x.strip() for x in (spec or '').split(','))):
        a, _, b = part.partition('-')
        out.update(range(int(a), int(b or a) + 1))
    return out


def episode_rows(root):
    """The rows of meta/episodes (v3) without loading any frames."""
    files = sorted(glob.glob(str(Path(root) / 'meta/episodes/**/*.parquet'), recursive=True))
    return sorted((r for f in files for r in pq.read_table(f).to_pylist()), key=lambda r: r['episode_index'])


def ranges(eps):
    """[0,1,2,5,6] -> '0-2,5-6'"""
    out, eps = [], sorted(eps)
    for e in eps:
        if out and e == out[-1][1] + 1:
            out[-1][1] = e
        else:
            out.append([e, e])
    return ','.join(f'{a}-{b}' if b > a else f'{a}' for a, b in out)


def cmd_split(a):
    """Contiguous blocks of episodes, one per person, with the commands each of them runs."""
    root = Path(a.dataset).resolve()
    eps = [r['episode_index'] for r in episode_rows(root)]
    people = [x.strip() for x in a.people.split(',') if x.strip()]
    blocks = [list(b) for b in np.array_split(np.array(eps), len(people))]
    plan = {who: ranges(b) for who, b in zip(people, blocks)}
    out = root.parent / f'{root.name}.assignments.json'
    out.write_text(json.dumps({'dataset': root.name, 'episodes': len(eps), 'assignments': plan}, indent=1))
    print(f'{len(eps)} episodes for {len(people)} people -> {out}')
    for who, spec in plan.items():
        n = len(parse_episodes(spec))
        print(f'\n{who}: episodes {spec} ({n})')
        print(f'  copy for labelling:  python cut_episodes.py pack {root} {root.name}_{who} --episodes {spec}')
        print(f'  label:               python cut_episodes.py {root.name}_{who} --labeller {who} --episodes {spec}')
        print(f'  send back:           {root.name}_{who}.cuts.{who}.json')
    print(f'\nall back in one folder: python cut_episodes.py merge {root} <the .cuts.<name>.json files>')


def cmd_pack(a):
    """A copy for labelling: metadata, joint data and only the colour videos the chosen episodes need, no depth."""
    import shutil
    root, dest = Path(a.dataset).resolve(), Path(a.dest).resolve()
    info = json.loads((root / 'meta/info.json').read_text())
    keys = [k for k, f in info['features'].items() if f.get('dtype') == 'video'
            and not (f.get('info') or {}).get('is_depth_map') and not k.endswith('_depth')]
    want = parse_episodes(a.episodes) if a.episodes else None
    for sub in ('meta', 'data'):
        shutil.copytree(root / sub, dest / sub, dirs_exist_ok=True)
    files = set()
    for r in episode_rows(root):
        if want is None or r['episode_index'] in want:
            for k in keys:
                if r.get(f'videos/{k}/chunk_index') is not None:
                    files.add(info['video_path'].format(video_key=k, chunk_index=r[f'videos/{k}/chunk_index'],
                                                        file_index=r[f'videos/{k}/file_index']))
    for rel in sorted(files):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dest / rel)
    size = sum(f.stat().st_size for f in dest.rglob('*') if f.is_file())
    print(f'{dest}: {len(files)} video files, {size / 1e9:.2f} GB (depth left out)')


def cmd_merge(a):
    """Everyone's .cuts.<name>.json into one .cuts.json with its tables; reports gaps and double work."""
    root = Path(a.dataset).resolve()
    eps = [r['episode_index'] for r in episode_rows(root)]
    merged, origin, clashes = {}, {}, []
    for f in a.files:
        store = json.loads(Path(f).read_text())
        who = store.get('labeller') or re.sub(r'.*\.cuts\.([^./]+)\.json$', r'\1', str(f))
        for e, c in store.get('episodes', {}).items():
            c = dict(c, labeller=c.get('labeller') or who)
            if e in merged:
                clashes.append(f'episode {e}: {origin[e]} and {who}')
                if (c.get('done'), c.get('updated', '')) <= (merged[e].get('done'), merged[e].get('updated', '')):
                    continue
            merged[e], origin[e] = c, who
        print(f'{who}: {sum(bool(c.get("done")) for c in store.get("episodes", {}).values())} done of '
              f'{len(store.get("episodes", {}))} touched ({f})')
    out = Path(a.out) if a.out else root.parent / f'{root.name}.cuts.json'
    store = {'dataset': root.name, 'marks': [k for k, _ in MARKS], 'merged_from': [str(f) for f in a.files],
             'updated': time.strftime('%Y-%m-%dT%H:%M:%S'), 'episodes': dict(sorted(merged.items(), key=lambda x: int(x[0])))}
    if out.exists() and not a.force:
        raise SystemExit(f'{out} exists; --force to overwrite it')
    out.write_text(json.dumps(store, indent=1))
    write_tables(store, out)
    missing = [e for e in eps if str(e) not in merged]
    open_ = [int(e) for e, c in merged.items() if not c.get('done')]
    print(f'-> {out}: {sum(bool(c.get("done")) for c in merged.values())} of {len(eps)} episodes done')
    print(f'   not labelled: {ranges(missing) or "none"}; started, not done: {ranges(open_) or "none"}')
    if clashes:
        print('   labelled twice (kept the finished or newer one): ' + '; '.join(clashes))


class Cuts:
    def __init__(self, data, path):
        self.data, self.path, self.lock = data, Path(path), threading.Lock()
        self.store = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.store.setdefault('episodes', {})
        self.store.update(dataset=data.root.name, fps=data.fps, marks=[k for k, _ in MARKS],
                          segments_help={'pick': 'path B', 'grasp': 'path A', 'place': 'path B', 'release': 'path A'})

    def segments(self, e, cut):
        fps, n = self.data.fps, self.data.episodes[e]['length']
        m = {k: None if cut['marks'].get(k) is None else min(n, int(round(cut['marks'][k] * fps))) for k, _ in MARKS}
        need = (['above_brick', 'lifted'] if cut.get('pick_ok', True) else []) + \
               (['place_start', 'above_bin', 'released'] if cut.get('place_ok', True) else [])
        done = bool(cut.get('discard')) or (not label_missing(cut) and all(m[k] is not None for k in need))
        segs = []
        if cut.get('discard'):
            return segs, done
        pick, place = cut.get('pick_prompt') or '', cut.get('place_prompt') or ''

        def add(name, start, end, prompt, path):
            if prompt and start is not None and end is not None and end > start:
                segs.append({'name': name, 'start': int(start), 'end': int(end), 'prompt': prompt, 'path': path})
        start = self.data.suggest(e)['motion_start']
        if cut.get('pick_ok', True):
            add('pick', start, m['lifted'], pick, 'B')
            if not cut.get('correction'):
                add('grasp', m['above_brick'], m['lifted'], pick, 'A')
        if cut.get('place_ok', True):
            add('place', m['place_start'], m['released'], place, 'B')
            if not cut.get('correction'):
                add('release', m['above_bin'], m['released'], place, 'A')
        return segs, done

    def save(self, e, cut):
        segs, done = self.segments(e, cut)
        with self.lock:
            self.store['episodes'][str(e)] = dict(cut, task=self.data.episodes[e]['task'], segments=segs, done=done,
                                                  labeller=self.store.get('labeller', ''),
                                                  updated=time.strftime('%Y-%m-%dT%H:%M:%S'))
            self.store['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S')
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.store, indent=1))
            os.replace(tmp, self.path)
            self.write_csv()
        return segs, done

    def write_csv(self):
        write_tables(self.store, self.path)

    def summary(self, e):
        c = self.store['episodes'].get(str(e))
        if not c:
            return None
        label = c.get('label') or {}
        return {'label': label, 'route': c.get('route'), 'pick_ok': c.get('pick_ok'), 'place_ok': c.get('place_ok'),
                'correction': c.get('correction'), 'discard': c.get('discard'), 'inspected': c.get('inspected'),
                'done': c.get('done')}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Label and cut episodes</title><style>
body{margin:0;font:14px system-ui,sans-serif;background:#111;color:#e8e8e8}
header{display:flex;gap:8px;align-items:center;padding:8px 12px;background:#1c1c1c;flex-wrap:wrap;position:sticky;top:0;z-index:2}
#vids{display:flex;gap:8px;padding:8px 12px;flex-wrap:wrap}video{height:260px;background:#000;border-radius:4px}
canvas{display:block;margin:0 12px;width:calc(100% - 24px);height:120px;background:#191919;border-radius:4px;cursor:crosshair}
#panel{display:flex;gap:26px;padding:10px 12px;flex-wrap:wrap;align-items:flex-start}
button,select{background:#2a2a2a;color:#eee;border:1px solid #474747;border-radius:4px;padding:4px 9px;cursor:pointer}
.mark{display:flex;gap:8px;align-items:center;margin:4px 0}.mark span{width:120px}.mark a{color:#8cf;width:70px}
input[type=text]{background:#222;color:#eee;border:1px solid #474747;padding:4px}
small,.dim{color:#9a9a9a}#segs div{margin:3px 0;font-family:ui-monospace,monospace;font-size:12px}
#epsel{max-width:520px}.ok{color:#7d7}.warn{color:#fc6}
table.lab{border-collapse:collapse}table.lab td{padding:4px 6px;border-bottom:1px solid #2a2a2a;vertical-align:middle}
table.lab td:first-child{color:#bbb;white-space:nowrap}.chip{margin:2px;padding:3px 8px;border-radius:12px;font-size:13px}
.chip.on{background:#2f6fd6;border-color:#5b8fe8;color:#fff}.chip.miss{border-color:#c90}
.other{width:110px;margin-left:4px}.prompt{width:360px}
table.over{border-collapse:collapse;margin:6px 12px 30px;font-size:12px}table.over td,table.over th{padding:3px 7px;border-bottom:1px solid #2a2a2a;text-align:left}
table.over tr{cursor:pointer}table.over tr.cur{background:#26324a}table.over tr:hover{background:#1f2633}
</style></head><body>
<header><button id=prev>&#9664; p</button><select id=epsel></select><button id=next>n &#9654;</button>
<button id=play>play (space)</button><select id=rate><option>0.5</option><option selected>1</option><option>2</option></select>
<span id=time class=dim></span><button id=confirm>confirm + next (Enter)</button><span id=saved></span></header>
<div id=vids></div><canvas id=plot></canvas>
<div id=panel>
 <div><b>Labels</b> <small>click what happened; orange = still missing</small>
  <table class=lab id=labels></table>
  <button id=sameprev>same brick as previous episode</button>
  <p class=dim id=task></p></div>
 <div><b>Marks</b> <small>keys 1-5 set at the playhead; click a time to jump</small><div id=marks></div>
  <button id=suggest>reset to suggestion</button>
  <p><b>Segments</b> <small>frames, end exclusive</small></p><div id=segs></div></div>
</div>
<div style="padding:0 12px"><b>All episodes</b> <small id=progress></small></div><table class=over id=over></table>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const COLORS = ['#6cf', '#fc6', '#c8f', '#7d7', '#f77'];
let meta, ep, cut, vids = [], dur = 0, fps = 30, timer = null, dragging = false;
const api = async (p, body) => (await fetch(p, body === undefined ? {} : {method: 'POST',
  headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})).json();

async function init() {
  meta = await api('/api/meta'); fps = meta.fps;
  renderSelect(); renderOverview();
  const first = meta.episodes.find(e => !(e.summary && e.summary.done)) || meta.episodes[0];
  if (first) await load(first.index);
  requestAnimationFrame(tick);
}
function renderSelect() {
  $('epsel').innerHTML = meta.episodes.map(e => `<option value="${e.index}">${e.summary && e.summary.done ? '✓' : '·'} ${e.index}: ${esc(e.task)}</option>`).join('');
  if (ep) $('epsel').value = ep.index;
}
function yn(v) { return v === true ? '✓' : v === false ? '✗' : ''; }
function renderOverview() {
  const done = meta.episodes.filter(e => e.summary && e.summary.done).length;
  $('progress').textContent = `${done} of ${meta.episodes.length} done`;
  $('over').innerHTML = '<tr><th>#</th><th>s</th><th>colour</th><th>shape</th><th>mark</th><th>bowl</th><th>route</th><th>grasp</th><th>place</th><th>inspected</th><th>corr.</th><th>discard</th><th>done</th><th>Studio task</th></tr>' +
    meta.episodes.map(e => { const s = e.summary || {}, l = s.label || {};
      return `<tr data-ep="${e.index}" class="${ep && ep.index === e.index ? 'cur' : ''}"><td>${e.index}</td><td>${(e.length / fps).toFixed(1)}</td><td>${esc(l.colour)}</td><td>${esc(l.shape)}</td><td>${esc(l.mark)}${l.side ? ' / ' + esc(l.side) : ''}</td><td>${esc(l.bin)}</td><td>${esc(s.route || '')}</td><td>${yn(s.pick_ok)}</td><td>${yn(s.place_ok)}</td><td>${yn(s.inspected)}</td><td>${s.correction ? '✓' : ''}</td><td>${s.discard ? '✓' : ''}</td><td class="${s.done ? 'ok' : 'dim'}">${s.done ? '✓' : '·'}</td><td class=dim>${esc(e.task)}</td></tr>`; }).join('');
}
async function load(i) {
  vids.forEach(v => v.el.pause());
  ep = await api('/api/episode/' + i);
  dur = ep.length / fps;
  cut = ep.saved ? JSON.parse(JSON.stringify(ep.saved)) : fresh();
  cut.label = cut.label || {};
  $('vids').innerHTML = '';
  vids = ep.videos.map(v => {
    const box = document.createElement('div'), el = document.createElement('video');
    box.innerHTML = `<small>${esc(v.key)}</small><br>`;
    Object.assign(el, {muted: true, preload: 'auto', playsInline: true, src: v.url});
    el.playbackRate = +$('rate').value;
    el.addEventListener('loadedmetadata', () => { el.currentTime = v.from; });
    box.appendChild(el); $('vids').appendChild(box);
    return {el, from: v.from};
  });
  $('epsel').value = i; $('task').textContent = 'Studio task: ' + (ep.task || '—');
  renderPanel(); renderSegs(ep.segments || []); renderOverview();
  $('saved').innerHTML = ep.saved ? (ep.done ? '<span class=ok>saved, complete</span>' : '<span class=warn>saved, not complete</span>') : '<span class=dim>not saved yet</span>';
}
function fresh() {
  const t = ep.from_task || {};
  const label = {colour: t.colour || '', shape: t.shape || '', mark: '', side: '', bin: t.bin || ''};
  const c = {route: t.route || ep.suggested.route, pick_ok: true, place_ok: true, inspected: (t.route || ep.suggested.route) === 'station',
             correction: false, disturbed: false, discard: false, notes: '', label, prompts_edited: false,
             marks: Object.assign({}, ep.suggested.marks)};
  derivePrompts(c); return c;
}
function derivePrompts(c) {
  if (c.prompts_edited) return;
  const l = c.label || {};
  c.pick_prompt = l.shape ? `pick up the ${l.colour ? l.colour + ' ' : ''}${l.shape}` : '';
  c.place_prompt = l.bin && l.bin !== 'none' ? `put the brick in the ${l.bin}` : '';
}
const now = () => vids.length ? Math.max(0, vids[0].el.currentTime - vids[0].from) : 0;
const playing = () => vids.length > 0 && !vids[0].el.paused;
function seek(x) { x = Math.min(Math.max(0, x), Math.max(0, dur - 1 / fps)); vids.forEach(v => { v.el.currentTime = v.from + x; }); }
function toggle() {
  if (playing()) { vids.forEach(v => v.el.pause()); return; }
  if (now() >= dur - 2 / fps) seek(0);
  vids.forEach(v => v.el.play());
}
function tick() {
  if (ep && vids.length) {
    const t = now();
    if (playing() && t >= dur - 1 / fps) { vids.forEach(v => v.el.pause()); seek(dur - 1 / fps); }
    for (const v of vids.slice(1)) if (Math.abs(v.el.currentTime - v.from - t) > (playing() ? 0.12 : 0.02)) v.el.currentTime = v.from + t;
    $('time').textContent = `${t.toFixed(2)} / ${dur.toFixed(2)} s, frame ${Math.round(t * fps)}`;
    draw(t);
  }
  requestAnimationFrame(tick);
}
function draw(t) {
  const c = $('plot'), r = devicePixelRatio || 1, W = c.width = c.clientWidth * r, H = c.height = c.clientHeight * r;
  const g = c.getContext('2d'), n = ep.gripper.length, X = i => i / Math.max(1, n - 1) * W;
  g.fillStyle = '#2d3b48'; g.beginPath(); g.moveTo(0, H);
  ep.speed.forEach((s, i) => g.lineTo(X(i), H - s * H * 0.9)); g.lineTo(W, H); g.fill();
  g.strokeStyle = '#ddd'; g.lineWidth = 2 * r; g.beginPath();
  ep.gripper.forEach((s, i) => i ? g.lineTo(X(i), H - (0.05 + s * 0.85) * H) : g.moveTo(0, H - (0.05 + s * 0.85) * H)); g.stroke();
  meta.marks.forEach((m, k) => {
    const v = cut.marks[m.name]; if (v == null) return;
    const x = v / dur * W; g.strokeStyle = g.fillStyle = COLORS[k]; g.lineWidth = 2 * r;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); g.font = `${12 * r}px sans-serif`; g.fillText(k + 1, x + 3 * r, 13 * r);
  });
  g.strokeStyle = '#f33'; g.lineWidth = 1.5 * r; g.beginPath(); g.moveTo(t / dur * W, 0); g.lineTo(t / dur * W, H); g.stroke();
  g.fillStyle = '#9a9a9a'; g.font = `${11 * r}px sans-serif`; g.fillText('gripper (leader): line   arm speed: area', 6 * r, H - 6 * r);
}
function fmt(v) { return v == null ? '—' : v.toFixed(2) + ' s'; }
function chips(field, values, cur, missing) {
  const known = values.includes(cur);
  return values.map(v => `<button class="chip ${v === cur ? 'on' : ''} ${missing ? 'miss' : ''}" data-f="${field}" data-v="${esc(v)}">${esc(v)}</button>`).join('') +
    `<input type=text class=other data-of="${field}" placeholder="other" value="${known ? '' : esc(cur || '')}">`;
}
function flag(key, text) { return `<label style="margin-right:10px"><input type=checkbox data-flag="${key}" ${cut[key] ? 'checked' : ''}> ${text}</label>`; }
function renderPanel() {
  const l = cut.label, missing = new Set(labelMissing());
  const markOn = l.mark && l.mark !== 'none';
  $('labels').innerHTML =
    `<tr><td>brick colour</td><td>${chips('colour', meta.vocab.colour, l.colour, missing.has('colour'))}</td></tr>` +
    `<tr><td>brick shape</td><td>${chips('shape', meta.vocab.shape, l.shape, missing.has('shape'))}</td></tr>` +
    `<tr><td>mark on it</td><td>${chips('mark', meta.vocab.mark, l.mark, missing.has('mark'))}</td></tr>` +
    (markOn ? `<tr><td>mark on side</td><td>${chips('side', meta.vocab.side, l.side, missing.has('side'))}</td></tr>` : '') +
    `<tr><td>went into</td><td>${chips('bin', meta.vocab.bin, l.bin, missing.has('bin'))}</td></tr>` +
    `<tr><td>route</td><td><button class="chip ${cut.route === 'station' ? 'on' : ''}" data-route="station">via station</button><button class="chip ${cut.route === 'direct' ? 'on' : ''}" data-route="direct">straight to the bowl</button></td></tr>` +
    `<tr><td>what worked</td><td>${flag('pick_ok', 'grasp ok')}${flag('place_ok', 'place ok')}${flag('inspected', 'turned at station')}</td></tr>` +
    `<tr><td>special</td><td>${flag('correction', 'correction (rescued grasp)')}${flag('disturbed', 'other bricks moved')}${flag('discard', 'discard episode')}</td></tr>` +
    `<tr><td>notes</td><td><input type=text id=notes class=prompt value="${esc(cut.notes || '')}"></td></tr>` +
    `<tr><td>pick prompt</td><td><input type=text id=pick_prompt class=prompt value="${esc(cut.pick_prompt || '')}"></td></tr>` +
    `<tr><td>place prompt</td><td><input type=text id=place_prompt class=prompt value="${esc(cut.place_prompt || '')}"> ${cut.prompts_edited ? '<button id=autoprompt>from labels</button>' : '<small>from labels</small>'}</td></tr>`;
  $('marks').innerHTML = meta.marks.map((m, k) => `<div class=mark><button data-set="${m.name}" style="border-color:${COLORS[k]}">${k + 1}</button>
    <span>${m.label}</span><a href="#" data-go="${m.name}">${fmt(cut.marks[m.name])}</a><button data-clear="${m.name}">×</button></div>`).join('');
}
function labelMissing() {
  const l = cut.label || {};
  const need = ['colour', 'shape', 'mark', 'bin'].concat(l.mark && l.mark !== 'none' ? ['side'] : []);
  return need.filter(k => !l[k]);
}
function renderSegs(segs) {
  $('segs').innerHTML = segs.length ? segs.map(s => `<div>${s.path} ${s.name.padEnd(7)} ${String(s.start).padStart(5)}-${String(s.end).padEnd(5)} ${((s.end - s.start) / fps).toFixed(1)} s  "${esc(s.prompt)}"</div>`).join('')
    : '<div class=dim>none yet</div>';
}
function changed(rerender = true) {
  derivePrompts(cut);
  if (rerender) renderPanel();
  clearTimeout(timer); $('saved').innerHTML = '<span class=dim>saving…</span>'; timer = setTimeout(save, 250);
}
async function save() {
  const r = await api('/api/cuts/' + ep.index, cut);
  ep.saved = JSON.parse(JSON.stringify(cut)); ep.done = r.done;
  const e = meta.episodes.find(e => e.index === ep.index); if (e) e.summary = r.summary;
  renderSelect(); renderSegs(r.segments); renderOverview();
  const miss = labelMissing();
  $('saved').innerHTML = r.done ? '<span class=ok>saved, complete</span>' : `<span class=warn>saved, missing: ${miss.length ? miss.join(', ') : 'marks'}</span>`;
}
function setMark(name) { cut.marks[name] = Math.round(now() * fps) / fps; changed(); }
async function nav(d) {
  const ix = meta.episodes.findIndex(e => e.index === ep.index) + d;
  if (ix >= 0 && ix < meta.episodes.length) await load(meta.episodes[ix].index);
}
$('labels').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.f) { cut.label[b.dataset.f] = cut.label[b.dataset.f] === b.dataset.v ? '' : b.dataset.v;
    if (b.dataset.f === 'mark' && (cut.label.mark === 'none' || !cut.label.mark)) cut.label.side = '';
    if (b.dataset.f === 'bin') cut.place_ok = !!cut.label.bin && cut.label.bin !== 'none';
    changed(); }
  else if (b.dataset.route) { cut.route = b.dataset.route; cut.inspected = b.dataset.route === 'station'; changed(); }
  else if (b.id === 'autoprompt') { cut.prompts_edited = false; changed(); }
});
$('labels').addEventListener('change', e => {
  const t = e.target;
  if (t.dataset.flag) { cut[t.dataset.flag] = t.checked; changed(); }
  else if (t.dataset.of) { cut.label[t.dataset.of] = t.value.trim(); changed(); }
});
$('labels').addEventListener('input', e => {
  const t = e.target;
  if (t.id === 'notes') { cut.notes = t.value; changed(false); }
  else if (t.id === 'pick_prompt' || t.id === 'place_prompt') { cut[t.id] = t.value; cut.prompts_edited = true; changed(false); }
});
$('sameprev').onclick = () => {
  const ix = meta.episodes.findIndex(e => e.index === ep.index);
  for (let j = ix - 1; j >= 0; j--) { const s = meta.episodes[j].summary;
    if (s && s.label && s.label.shape) { ['colour', 'shape', 'mark', 'side'].forEach(k => { cut.label[k] = s.label[k] || ''; }); changed(); return; } }
};
$('marks').addEventListener('click', e => {
  const b = e.target.closest('[data-set],[data-go],[data-clear]'); if (!b) return; e.preventDefault();
  if (b.dataset.set) setMark(b.dataset.set);
  else if (b.dataset.go && cut.marks[b.dataset.go] != null) { vids.forEach(v => v.el.pause()); seek(cut.marks[b.dataset.go]); }
  else if (b.dataset.clear) { cut.marks[b.dataset.clear] = null; changed(); }
});
$('over').addEventListener('click', e => { const r = e.target.closest('tr[data-ep]'); if (r) load(+r.dataset.ep); });
$('suggest').onclick = () => { cut.marks = Object.assign({}, ep.suggested.marks); changed(); };
$('play').onclick = toggle; $('prev').onclick = () => nav(-1); $('next').onclick = () => nav(1);
$('epsel').onchange = () => load(+$('epsel').value);
$('rate').onchange = () => vids.forEach(v => { v.el.playbackRate = +$('rate').value; });
$('confirm').onclick = async () => { clearTimeout(timer); await save(); await nav(1); };
const plot = $('plot');
plot.addEventListener('mousedown', e => { dragging = true; vids.forEach(v => v.el.pause()); seek(e.offsetX / plot.clientWidth * dur); });
plot.addEventListener('mousemove', e => { if (dragging) seek(e.offsetX / plot.clientWidth * dur); });
addEventListener('mouseup', () => { dragging = false; });
addEventListener('click', e => { if (e.target.tagName === 'BUTTON') e.target.blur(); });  // keys stay with the page
document.addEventListener('keyup', e => { if (e.key === ' ' && e.target.type !== 'text') e.preventDefault(); });
document.addEventListener('keydown', e => {
  if (e.target.type === 'text' || e.target.tagName === 'SELECT') return;
  if (e.key === ' ') { e.preventDefault(); toggle(); }
  else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault(); vids.forEach(v => v.el.pause());
    seek(now() + (e.shiftKey ? 10 : 1) * (e.key === 'ArrowRight' ? 1 : -1) / fps);
  } else if (/^[1-5]$/.test(e.key)) setMark(meta.marks[+e.key - 1].name);
  else if (e.key === 'Enter') { e.preventDefault(); $('confirm').click(); }
  else if (e.key === 'n') nav(1); else if (e.key === 'p') nav(-1);
});
init();
</script></body></html>"""


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ('split', 'pack', 'merge'):
        p = argparse.ArgumentParser(prog=f'cut_episodes.py {sys.argv[1]}')
        p.add_argument('dataset', help='folder of the full LeRobot dataset')
        if sys.argv[1] == 'split':
            p.add_argument('--people', required=True, help='names, comma separated: anna,ben,carl')
        elif sys.argv[1] == 'pack':
            p.add_argument('dest', help='folder for the labelling copy')
            p.add_argument('--episodes', help="e.g. 0-29,35; default all")
        else:
            p.add_argument('files', nargs='+', help='the .cuts.<name>.json files')
            p.add_argument('--out', help='default <dataset>.cuts.json next to the dataset')
            p.add_argument('--force', action='store_true', help='overwrite an existing merged file')
        a = p.parse_args(sys.argv[2:])
        return {'split': cmd_split, 'pack': cmd_pack, 'merge': cmd_merge}[sys.argv[1]](a)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', help='folder of a LeRobot dataset (with meta/info.json)')
    p.add_argument('--labeller', help='your name: labels go to <dataset>.cuts.<name>.json, for merging later')
    p.add_argument('--episodes', help="only these episodes, e.g. 0-29,35 (from 'split')")
    p.add_argument('--out', help='cuts file, default <dataset>.cuts.json (or .cuts.<labeller>.json) next to the dataset')
    p.add_argument('--port', type=int, default=8092)
    p.add_argument('--host', default='127.0.0.1', help='0.0.0.0 to let other machines label too')
    a = p.parse_args()
    data = Dataset(a.dataset)
    if a.episodes:
        keep = parse_episodes(a.episodes)
        data.episodes = {e: v for e, v in data.episodes.items() if e in keep}
    name = f'{data.root.name}.cuts.{a.labeller}.json' if a.labeller else f'{data.root.name}.cuts.json'
    cuts = Cuts(data, a.out or data.root.parent / name)
    if a.labeller:
        cuts.store['labeller'] = a.labeller
    marks = [{'name': k, 'label': label} for k, label in MARKS]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind='application/json'):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def episode(self, e):
            fr, info = data.frames.get(e), data.episodes[e]
            grip = speed = []
            if fr is not None:
                g = fr['action'][:, data.grip].astype(float)
                grip = ((g - g.min()) / max(np.ptp(g), 1e-6)).round(3).tolist()
                keep = [i for i in range(fr['state'].shape[1]) if i != data.grip]
                v = np.r_[0, np.linalg.norm(np.diff(fr['state'][:, keep], axis=0), axis=1)]
                v = np.convolve(v, np.ones(5) / 5, 'same')
                speed = (v / max(np.percentile(v, 99), 1e-6)).clip(0, 1).round(3).tolist()
            saved = cuts.store['episodes'].get(str(e))
            return {'index': e, 'length': info['length'], 'task': info['task'], 'from_task': from_task(info['task']),
                    'videos': [{'key': k, 'url': '/file/' + quote(path), 'from': start}
                               for k, (path, start) in info['videos'].items()],
                    'gripper': grip, 'speed': speed, 'suggested': data.suggest(e),
                    'saved': None if saved is None else {k: saved[k] for k in saved if k not in ('segments', 'done', 'task', 'updated')},
                    'segments': (saved or {}).get('segments', []), 'done': bool((saved or {}).get('done'))}

        def file(self, rel):
            path = (data.root / rel).resolve()
            if data.root not in path.parents or path.suffix != '.mp4' or not path.is_file():
                return self.send(404, {'error': 'not found'})
            size, rng = path.stat().st_size, self.headers.get('Range', '')
            start, end = 0, size - 1
            m = re.match(r'bytes=(\d*)-(\d*)', rng)
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start, end = int(m.group(1)), int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            else:
                self.send_response(200)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            self.end_headers()
            try:
                with open(path, 'rb') as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == '/api/meta':
                return self.send(200, {'fps': data.fps, 'marks': marks, 'vocab': VOCAB, 'episodes': [
                    {'index': e, 'task': v['task'], 'length': v['length'], 'summary': cuts.summary(e)}
                    for e, v in data.episodes.items()]})
            if self.path.startswith('/api/episode/'):
                e = int(self.path.rsplit('/', 1)[1])
                return self.send(200, self.episode(e)) if e in data.episodes else self.send(404, {'error': 'no episode'})
            if self.path.startswith('/file/'):
                return self.file(unquote(self.path[len('/file/'):]))
            return self.send(200, PAGE.encode(), 'text/html; charset=utf-8')

        def do_POST(self):
            if not self.path.startswith('/api/cuts/'):
                return self.send(404, {'error': 'not found'})
            e = int(self.path.rsplit('/', 1)[1])
            cut = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            cut.setdefault('marks', {})
            if not cut.get('prompts_edited'):
                cut['pick_prompt'], cut['place_prompt'] = prompts_for(cut.get('label') or {})
            segs, done = cuts.save(e, cut)
            return self.send(200, {'segments': segs, 'done': done, 'summary': cuts.summary(e)})

    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.daemon_threads = True
    print(f'{len(data.episodes)} episodes, cameras {", ".join(data.video_keys) or "none"}; labels go to {cuts.path}', flush=True)
    print(f'open http://localhost:{a.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
