"""Cut recorded episodes by hand in the browser: one take per brick into the pieces the policies train on.

    python cut_episodes.py /path/to/dataset                        # then open http://localhost:8092
    uv run --with pyarrow --with numpy python cut_episodes.py ...   # where LeRobot is not installed

Reads LeRobot datasets as Physical AI Studio writes them (v3.0; v2.1 too). Plays all cameras of an episode in sync
(use Chrome or Firefox: the videos are AV1), plots the leader's gripper and the arm's speed, and suggests the five
marks from the pauses the operator makes:

  1 above_brick   stopped ~5 cm above the brick               path A grasp starts
  2 lifted        brick lifted 4-5 cm, pause starts           path B pick and path A grasp end
  3 place_start   leaving the station (or the lift pause)     path B place starts
  4 above_bin     above the bowl, just before opening         path A release starts
  5 released      brick dropped                               place and release end

Keys: space play/pause, left/right one frame (shift: ten), 1-5 set a mark at the playhead, Enter confirm and next,
n/p next/previous episode. Every change goes straight to <dataset>.cuts.json next to the dataset: marks, flags and
the segments as frame ranges with their prompts ("pick up the X and put it in the Y bin" gives "pick up the X" and
"put the brick in the Y bin"). Episodes marked as a correction give no path A pieces; failed parts give none.
"""
import argparse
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


def runs(mask):
    """(start, end) of every run of True, end exclusive."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def prompts(task):
    m = re.match(r'\s*(pick up the .+?)\s+and\s+(?:put|place|drop)\s+it\s+(?:in|into)\s+the\s+(.+?)\s*\.?\s*$', task, re.I)
    return {'pick': m.group(1), 'place': f'put the brick in the {m.group(2)}'} if m else {'pick': task, 'place': ''}


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        self.fps = float(self.info['fps'])
        feats = self.info['features']
        self.video_keys = [k for k, f in feats.items() if f.get('dtype') == 'video']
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
        done = all(v is not None for v in m.values()) or bool(cut.get('discard'))
        segs = []
        if cut.get('discard'):
            return segs, done

        def add(name, start, end, prompt, path):
            if start is not None and end is not None and end > start:
                segs.append({'name': name, 'start': int(start), 'end': int(end), 'prompt': prompt, 'path': path})
        start = self.data.suggest(e)['motion_start']
        if cut.get('pick_ok', True):
            add('pick', start, m['lifted'], cut.get('pick_prompt', ''), 'B')
            if not cut.get('correction'):
                add('grasp', m['above_brick'], m['lifted'], cut.get('pick_prompt', ''), 'A')
        if cut.get('place_ok', True):
            add('place', m['place_start'], m['released'], cut.get('place_prompt', ''), 'B')
            if not cut.get('correction'):
                add('release', m['above_bin'], m['released'], cut.get('place_prompt', ''), 'A')
        return segs, done

    def save(self, e, cut):
        segs, done = self.segments(e, cut)
        with self.lock:
            self.store['episodes'][str(e)] = dict(cut, task=self.data.episodes[e]['task'], segments=segs, done=done,
                                                  updated=time.strftime('%Y-%m-%dT%H:%M:%S'))
            self.store['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S')
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.store, indent=1))
            os.replace(tmp, self.path)
        return segs, done


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Cut episodes</title><style>
body{margin:0;font:14px system-ui,sans-serif;background:#111;color:#e8e8e8}
header{display:flex;gap:8px;align-items:center;padding:8px 12px;background:#1c1c1c;flex-wrap:wrap}
#vids{display:flex;gap:8px;padding:8px 12px;flex-wrap:wrap}video{height:290px;background:#000;border-radius:4px}
canvas{display:block;margin:0 12px;width:calc(100% - 24px);height:130px;background:#191919;border-radius:4px;cursor:crosshair}
#panel{display:flex;gap:28px;padding:10px 12px;flex-wrap:wrap;align-items:flex-start}
button,select{background:#2a2a2a;color:#eee;border:1px solid #474747;border-radius:4px;padding:4px 9px;cursor:pointer}
.mark{display:flex;gap:8px;align-items:center;margin:4px 0}.mark span{width:120px}.mark a{color:#8cf;width:70px}
input[type=text]{width:430px;background:#222;color:#eee;border:1px solid #474747;padding:4px}
small,.dim{color:#9a9a9a}#segs div{margin:3px 0;font-family:ui-monospace,monospace;font-size:12px}
#epsel{max-width:520px}.ok{color:#7d7}.warn{color:#fc6}
</style></head><body>
<header><button id=prev>&#9664; p</button><select id=epsel></select><button id=next>n &#9654;</button>
<button id=play>play (space)</button><select id=rate><option>0.5</option><option selected>1</option><option>2</option></select>
<span id=time class=dim></span><button id=confirm>confirm + next (Enter)</button><span id=saved></span></header>
<div id=vids></div><canvas id=plot></canvas>
<div id=panel>
 <div><b>Marks</b> <small>keys 1-5 set at the playhead; click a time to jump</small><div id=marks></div>
  <button id=suggest>reset to suggestion</button></div>
 <div><b>Episode</b><br>
  <label><input type=radio name=route value=station> via station</label>
  <label><input type=radio name=route value=direct> straight to the bowl</label><br>
  <label><input type=checkbox id=pick_ok> pick ok</label> <label><input type=checkbox id=place_ok> place ok</label>
  <label><input type=checkbox id=correction> correction</label> <label><input type=checkbox id=discard> discard</label>
  <p class=dim id=task></p>
  pick prompt<br><input type=text id=pick_prompt><br>place prompt<br><input type=text id=place_prompt></div>
 <div><b>Segments</b> <small>frames, end exclusive</small><div id=segs></div></div>
</div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const COLORS = ['#6cf', '#fc6', '#c8f', '#7d7', '#f77'];
let meta, ep, cut, vids = [], dur = 0, fps = 30, timer = null, dragging = false;
const api = async (p, body) => (await fetch(p, body === undefined ? {} : {method: 'POST',
  headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})).json();

async function init() {
  meta = await api('/api/meta'); fps = meta.fps;
  renderSelect();
  const first = meta.episodes.find(e => !e.done) || meta.episodes[0];
  if (first) await load(first.index);
  requestAnimationFrame(tick);
}
function renderSelect() {
  $('epsel').innerHTML = meta.episodes.map(e => `<option value="${e.index}">${e.done ? '✓' : '·'} ${e.index}: ${esc(e.task)}</option>`).join('');
  if (ep) $('epsel').value = ep.index;
}
async function load(i) {
  vids.forEach(v => v.el.pause());
  ep = await api('/api/episode/' + i);
  dur = ep.length / fps;
  cut = ep.saved ? JSON.parse(JSON.stringify(ep.saved)) : fresh();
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
  $('epsel').value = i; $('task').textContent = 'task: ' + ep.task;
  renderPanel(); renderSegs(ep.segments || []);
  $('saved').innerHTML = ep.saved ? (ep.done ? '<span class=ok>saved, complete</span>' : '<span class=warn>saved, marks missing</span>') : '<span class=dim>suggestion, not saved</span>';
}
function fresh() {
  return {route: ep.suggested.route, pick_ok: true, place_ok: true, correction: false, discard: false,
          pick_prompt: ep.prompts.pick, place_prompt: ep.prompts.place, marks: Object.assign({}, ep.suggested.marks)};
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
function renderPanel() {
  $('marks').innerHTML = meta.marks.map((m, k) => `<div class=mark><button data-set="${m.name}" style="border-color:${COLORS[k]}">${k + 1}</button>
    <span>${m.label}</span><a href="#" data-go="${m.name}">${fmt(cut.marks[m.name])}</a><button data-clear="${m.name}">×</button></div>`).join('');
  document.querySelectorAll('input[name=route]').forEach(r => { r.checked = r.value === cut.route; });
  ['pick_ok', 'place_ok', 'correction', 'discard'].forEach(k => { $(k).checked = !!cut[k]; });
  $('pick_prompt').value = cut.pick_prompt || ''; $('place_prompt').value = cut.place_prompt || '';
}
function renderSegs(segs) {
  $('segs').innerHTML = segs.length ? segs.map(s => `<div>${s.path} ${s.name.padEnd(7)} ${String(s.start).padStart(5)}-${String(s.end).padEnd(5)} ${((s.end - s.start) / fps).toFixed(1)} s  "${esc(s.prompt)}"</div>`).join('')
    : '<div class=dim>none yet</div>';
}
function changed() { clearTimeout(timer); $('saved').innerHTML = '<span class=dim>saving…</span>'; timer = setTimeout(save, 250); }
async function save() {
  const r = await api('/api/cuts/' + ep.index, cut);
  ep.saved = JSON.parse(JSON.stringify(cut)); ep.done = r.done;
  const e = meta.episodes.find(e => e.index === ep.index); if (e) e.done = r.done;
  renderSelect(); renderSegs(r.segments);
  $('saved').innerHTML = r.done ? '<span class=ok>saved, complete</span>' : '<span class=warn>saved, marks missing</span>';
}
function setMark(name) { cut.marks[name] = Math.round(now() * fps) / fps; renderPanel(); changed(); }
async function nav(d) {
  const ix = meta.episodes.findIndex(e => e.index === ep.index) + d;
  if (ix >= 0 && ix < meta.episodes.length) await load(meta.episodes[ix].index);
}
$('marks').addEventListener('click', e => {
  const b = e.target.closest('[data-set],[data-go],[data-clear]'); if (!b) return; e.preventDefault();
  if (b.dataset.set) setMark(b.dataset.set);
  else if (b.dataset.go && cut.marks[b.dataset.go] != null) { vids.forEach(v => v.el.pause()); seek(cut.marks[b.dataset.go]); }
  else if (b.dataset.clear) { cut.marks[b.dataset.clear] = null; renderPanel(); changed(); }
});
document.querySelectorAll('input[name=route]').forEach(r => r.addEventListener('change', () => { cut.route = r.value; changed(); }));
['pick_ok', 'place_ok', 'correction', 'discard'].forEach(k => $(k).addEventListener('change', () => { cut[k] = $(k).checked; changed(); }));
['pick_prompt', 'place_prompt'].forEach(k => $(k).addEventListener('input', () => { cut[k] = $(k).value; changed(); }));
$('suggest').onclick = () => { cut.marks = Object.assign({}, ep.suggested.marks); cut.route = ep.suggested.route; renderPanel(); changed(); };
$('play').onclick = toggle; $('prev').onclick = () => nav(-1); $('next').onclick = () => nav(1);
$('epsel').onchange = () => load(+$('epsel').value);
$('rate').onchange = () => vids.forEach(v => { v.el.playbackRate = +$('rate').value; });
$('confirm').onclick = async () => { await save(); await nav(1); };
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', help='folder of a LeRobot dataset (with meta/info.json)')
    p.add_argument('--out', help='cuts file, default <dataset>.cuts.json next to the dataset')
    p.add_argument('--port', type=int, default=8092)
    p.add_argument('--host', default='127.0.0.1', help='0.0.0.0 to let other machines cut too')
    a = p.parse_args()
    data = Dataset(a.dataset)
    cuts = Cuts(data, a.out or data.root.parent / f'{data.root.name}.cuts.json')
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
            return {'index': e, 'length': info['length'], 'task': info['task'], 'prompts': prompts(info['task']),
                    'videos': [{'key': k, 'url': '/file/' + quote(path), 'from': start} for k, (path, start) in info['videos'].items()],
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
                done = {k for k, v in cuts.store['episodes'].items() if v.get('done')}
                return self.send(200, {'fps': data.fps, 'marks': marks, 'episodes': [
                    {'index': e, 'task': v['task'], 'done': str(e) in done} for e, v in data.episodes.items()]})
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
            segs, done = cuts.save(e, cut)
            return self.send(200, {'segments': segs, 'done': done})

    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.daemon_threads = True
    print(f'{len(data.episodes)} episodes, cameras {", ".join(data.video_keys) or "none"}; cuts go to {cuts.path}', flush=True)
    print(f'open http://localhost:{a.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
