#!/usr/bin/env python3
"""The IK teacher's raw episodes -> a LeRobot v3 dataset like the path A export, and the merge with the old pieces.

    # on the robot laptop (or anywhere with av, pyarrow, pandas, opencv), after a collection run:
    python ik_teacher_dataset.py build ~/so101-data/ik_teacher/2026-12-05_2130 [more sessions] \
        --template <NoDepth_1705_pathA> --out ~/so101-data/ik_teacher_v1
    # the training set: the 199 old pieces plus the new grasps, these twice (about half the grasp frames)
    python ik_teacher_dataset.py merge --base datasets/export_1705f/NoDepth_1705_pathA \
        --add ik_teacher_v1 --repeat 2 --out datasets/pathA_teacher_v1
    python ik_teacher_dataset.py check datasets/pathA_teacher_v1          # structure, indices, video frames

build: every successful episode that is clean (not --single's half speed, not offline, no body step clamped, no
control tick over --max-tick-ms, at most --max-stale of the camera frames older than 50 ms) becomes one episode: action, observation.state (m100), top 1280x720 and hand
640x480 colour videos (AV1, yuv420p, g 2, crf 30, as the export), task = its prompt. Feature definitions and the
data file's schema are copied from the template (the path A export), so the keys, shapes, dtypes and video settings
match. Per-episode and overall statistics as LeRobot computes them (images: per channel over sampled frames).
merge: base episodes first (videos hard-linked, chunk 0), then the added ones (chunk 1), --repeat times (the copies
point at the same video files). The action and state statistics stay the base's, so the normalisation the
checkpoint was trained with does not change when fine-tuning on the merged set.
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NUMERIC = ['action', 'observation.state', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
QUANTILES = {'q01': .01, 'q10': .10, 'q50': .50, 'q90': .90, 'q99': .99}
CAMS = {'observation.images.top': 'top', 'observation.images.hand': 'hand'}


def stats(values):
    """LeRobot's per-feature statistics of an (n, d) or (n,) array (as export_segments.py)."""
    v = np.asarray(values, np.float64)
    v = v.reshape(len(v), -1)
    out = {'min': v.min(0), 'max': v.max(0), 'mean': v.mean(0), 'std': v.std(0), 'count': np.array([len(v)])}
    out.update({k: np.quantile(v, q, axis=0) for k, q in QUANTILES.items()})
    return out


def image_stats(paths, every=8):
    """Per channel over every 8th frame (RGB, 0..1), shaped (3, 1, 1) as LeRobot stores them."""
    imgs = [cv2.imread(str(p))[:, :, ::-1] for p in paths[::every]]
    px = np.concatenate([i.reshape(-1, 3) for i in imgs]).astype(np.float64) / 255.0
    shape = lambda x: np.asarray(x).reshape(3, 1, 1).tolist()
    out = {'min': shape(px.min(0)), 'max': shape(px.max(0)), 'mean': shape(px.mean(0)), 'std': shape(px.std(0)),
           'count': [int(len(px))]}
    sub = px[::7]  # the quantiles on a subsample (they are not used for training)
    out.update({k: shape(np.quantile(sub, q, axis=0)) for k, q in QUANTILES.items()})
    return out


def encode(job):
    """JPEG frames -> AV1 mp4 at 30 fps (libsvtav1, yuv420p, g 2, crf 30: the export's settings)."""
    paths, out, fps = job
    av.logging.set_level(av.logging.ERROR)
    os.environ['SVT_LOG'] = '1'  # svt-av1 prints its whole configuration otherwise
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(out), 'w')
    st = c.add_stream('libsvtav1', rate=fps, options={'crf': '30', 'g': '2'})
    st.width, st.height, st.pix_fmt = w, h, 'yuv420p'
    for i, p in enumerate(paths):
        img = first if i == 0 else cv2.imread(str(p))
        fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[:, :, ::-1]), format='rgb24')
        fr.pts, fr.time_base = i, Fraction(1, fps)
        for pkt in st.encode(fr):
            c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
    c.close()
    return str(out)


def select(sessions, a):
    eps, skipped = [], {}
    for s in sessions:
        rv = Path(s).expanduser() / 'review.json'  # ik_teacher_review.py: episodes it flagged stay out
        flagged = {r['episode'] for r in json.loads(rv.read_text()) if r['flags']} if rv.exists() and a.review else set()
        for d in sorted(Path(s).expanduser().glob('ep_*')):
            mp = d / 'meta.json'
            if not mp.exists():
                skipped['unfinished'] = skipped.get('unfinished', 0) + 1
                continue
            m = json.loads(mp.read_text())
            why = None
            if d.name in flagged:
                why = 'flagged by the review'
            elif not m.get('success'):
                why = 'missed'
            elif m.get('slow') and not a.include_slow:
                why = 'half speed'
            elif m.get('offline') and not a.include_offline:
                why = 'offline'
            elif m.get('clamped_steps', 0) > 0:
                why = 'step clamped'
            elif m.get('tick_dt_ms', {}).get('max', 0) > a.max_tick_ms:
                why = f'tick over {a.max_tick_ms} ms'
            elif m.get('frames', 0) < a.min_frames:
                why = 'too short'
            elif m.get('stale_frames', 0) > a.max_stale * m.get('frames', 1):
                why = 'camera frames older than 50 ms'
            elif max(np.load(d / 'steps.npz')[k].max() for k in ('age_top', 'age_hand')) > a.max_age_ms / 1000:
                why = f'a camera frame older than {a.max_age_ms:.0f} ms'
            if why:
                skipped[why] = skipped.get(why, 0) + 1
            else:
                eps.append((d, m))
    return eps, skipped


def build(a):
    tpl = Path(a.template)
    info_t = json.loads((tpl / 'meta/info.json').read_text())
    fps = int(info_t['fps'])
    keys = [k for k in CAMS if k in info_t['features']]
    eps, skipped = select(a.sessions, a)
    print(f'{len(eps)} episodes to write; left out: {skipped}', flush=True)
    if not eps:
        return
    out = Path(a.out).expanduser()
    if out.exists():
        shutil.rmtree(out)
    (out / 'meta/episodes/chunk-000').mkdir(parents=True)
    (out / 'data/chunk-000').mkdir(parents=True)
    tasks = sorted({m['prompt'] for _, m in eps})
    task_index = {t: i for i, t in enumerate(tasks)}
    jobs, rows, ep_rows, index = [], [], [], 0
    for e, (d, m) in enumerate(eps):
        st = np.load(d / 'steps.npz')
        n = len(st['state'])
        frames = {k: sorted((d / CAMS[k]).glob('*.jpg')) for k in keys}
        if any(len(f) != n for f in frames.values()):
            raise SystemExit(f'{d}: {n} steps but {[len(f) for f in frames.values()]} frames')
        act, state = st['action'].astype(np.float32), st['state'].astype(np.float32)
        ts = (np.arange(n) / fps).astype(np.float32)
        t_i = task_index[m['prompt']]
        for i in range(n):
            rows.append({'action': act[i].tolist(), 'observation.state': state[i].tolist(), 'timestamp': float(ts[i]),
                         'frame_index': i, 'episode_index': e, 'index': index + i, 'task_index': t_i})
        row = {'episode_index': e, 'tasks': [m['prompt']], 'length': n, 'data/chunk_index': 0, 'data/file_index': 0,
               'dataset_from_index': index, 'dataset_to_index': index + n}
        for k in keys:
            row.update({f'videos/{k}/chunk_index': 0, f'videos/{k}/file_index': e,
                        f'videos/{k}/from_timestamp': 0.0, f'videos/{k}/to_timestamp': n / fps})
            jobs.append((frames[k], out / info_t['video_path'].format(video_key=k, chunk_index=0, file_index=e), fps))
        per = {'action': act, 'observation.state': state, 'timestamp': ts, 'frame_index': np.arange(n),
               'episode_index': np.full(n, e), 'index': np.arange(index, index + n), 'task_index': np.full(n, t_i)}
        for feat, values in per.items():
            for name, v in stats(values).items():
                row[f'stats/{feat}/{name}'] = v.tolist()
        for k in keys:
            for name, v in image_stats(frames[k]).items():
                row[f'stats/{k}/{name}'] = v
        row.update({'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0, 'source': str(d)})
        ep_rows.append(row)
        index += n
    print(f'encoding {len(jobs)} videos ({index} frames per camera) with {a.workers} processes ...', flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(encode, jobs)):
            if (i + 1) % 20 == 0:
                print(f'  {i + 1}/{len(jobs)}', flush=True)
    write_meta(out, tpl, info_t, rows, ep_rows, tasks, keys)
    print(f'{len(eps)} episodes, {index} frames ({index / fps:.0f} s), tasks {tasks} -> {out}', flush=True)


def write_meta(out, tpl, info_t, rows, ep_rows, tasks, keys, base_stats=None):
    src = pq.read_table(next((tpl / 'data').rglob('*.parquet')))
    schema = pa.schema([src.schema.field(c) for c in NUMERIC], metadata=src.schema.metadata)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / 'data/chunk-000/file-000.parquet')
    for r in ep_rows:
        r.pop('source', None)
    pq.write_table(pa.Table.from_pylist(ep_rows), out / 'meta/episodes/chunk-000/file-000.parquet')
    pd.DataFrame({'task_index': list(range(len(tasks)))}, index=pd.Index(tasks, name='task')).to_parquet(out / 'meta/tasks.parquet')
    allv = {'action': np.asarray([r['action'] for r in rows]), 'observation.state': np.asarray([r['observation.state'] for r in rows]),
            **{k: np.asarray([r[k] for r in rows]) for k in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')}}
    st = {feat: {k: v.tolist() for k, v in stats(values).items()} for feat, values in allv.items()}
    for k in keys:  # images: frame-weighted over the episodes
        w = np.array([r['length'] for r in ep_rows], float)
        st[k] = {name: (np.average(np.array([r[f'stats/{k}/{name}'] for r in ep_rows], float), axis=0, weights=w).tolist()
                        if name not in ('min', 'max', 'count') else None) for name in ['min', 'max', 'mean', 'std', *QUANTILES, 'count']}
        st[k]['min'] = np.min(np.array([r[f'stats/{k}/min'] for r in ep_rows], float), axis=0).tolist()
        st[k]['max'] = np.max(np.array([r[f'stats/{k}/max'] for r in ep_rows], float), axis=0).tolist()
        st[k]['count'] = [int(sum(r[f'stats/{k}/count'][0] for r in ep_rows))]
    if base_stats:  # keep the normalisation of the checkpoint (and the images' statistics) of the base
        for k in ('action', 'observation.state', *keys):
            st[k] = base_stats[k]
    (out / 'meta/stats.json').write_text(json.dumps(st, indent=4))
    info = dict(info_t, total_episodes=len(ep_rows), total_frames=len(rows), total_tasks=len(tasks),
                splits={'train': f'0:{len(ep_rows)}'}, features={k: f for k, f in info_t['features'].items()
                                                                 if f.get('dtype') != 'video' or k in keys})
    (out / 'meta/info.json').write_text(json.dumps(info, indent=4))


def read(root):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    eps = pq.read_table(root / 'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    data = pq.read_table(next((root / 'data').rglob('*.parquet')))
    for f in sorted((root / 'data').rglob('*.parquet'))[1:]:
        data = pa.concat_tables([data, pq.read_table(f)])
    stats_ = json.loads((root / 'meta/stats.json').read_text())
    return info, sorted(eps, key=lambda r: r['episode_index']), data.to_pylist(), stats_


def merge(a):
    base, add, out = Path(a.base), Path(a.add), Path(a.out)
    ib, eb, db, sb = read(base)
    ia, ea, da, _ = read(add)
    keys = [k for k in CAMS if k in ib['features']]
    for k in ('action', 'observation.state', *keys):
        fb, fa = ib['features'][k], ia['features'].get(k)
        if fa is None or fb['shape'] != fa['shape'] or fb['dtype'] != fa['dtype'] or fb.get('names') != fa.get('names'):
            raise SystemExit(f'feature {k} differs: {fb} vs {fa}')
    if ib['fps'] != ia['fps']:
        raise SystemExit('fps differ')
    if out.exists():
        shutil.rmtree(out)
    (out / 'meta/episodes/chunk-000').mkdir(parents=True)
    (out / 'data/chunk-000').mkdir(parents=True)
    tb = [r['tasks'][0] for r in eb]
    tasks = sorted(set(tb) | {r['tasks'][0] for r in ea})
    t_index = {t: i for i, t in enumerate(tasks)}
    rows, ep_rows, index = [], [], 0
    src_rows = [(eb, db, 0, base)] + [(ea, da, 1, add)] * a.repeat
    for eps, data, chunk, root in src_rows:
        frames = {}
        for r in data:
            frames.setdefault(r['episode_index'], []).append(r)
        for r in eps:
            e = len(ep_rows)
            fr = sorted(frames[r['episode_index']], key=lambda x: x['frame_index'])
            n = len(fr)
            task = r['tasks'][0]
            for x in fr:
                rows.append({'action': x['action'], 'observation.state': x['observation.state'], 'timestamp': x['timestamp'],
                             'frame_index': x['frame_index'], 'episode_index': e, 'index': index + x['frame_index'],
                             'task_index': t_index[task]})
            row = dict(r, episode_index=e, dataset_from_index=index, dataset_to_index=index + n, **{'data/chunk_index': 0, 'data/file_index': 0})
            for k in keys:
                row[f'videos/{k}/chunk_index'] = chunk
                src = root / ib['video_path'].format(video_key=k, chunk_index=r[f'videos/{k}/chunk_index'], file_index=r[f'videos/{k}/file_index'])
                dst = out / ib['video_path'].format(video_key=k, chunk_index=chunk, file_index=r[f'videos/{k}/file_index'])
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
            for name in stats(np.zeros(1)):
                row[f'stats/episode_index/{name}'] = stats(np.full(n, e))[name].tolist()
                row[f'stats/index/{name}'] = stats(np.arange(index, index + n))[name].tolist()
                row[f'stats/task_index/{name}'] = stats(np.full(n, t_index[task]))[name].tolist()
            ep_rows.append(row)
            index += n
    # one schema for all episode rows (the base's columns)
    cols = list(eb[0].keys())
    ep_rows = [{c: r.get(c) for c in cols} for r in ep_rows]
    write_meta(out, base, ib, rows, ep_rows, tasks, keys, base_stats=sb)
    n_new = len(ea) * a.repeat
    print(f'{len(eb)} base episodes + {len(ea)} new x {a.repeat} = {len(ep_rows)} episodes, {len(rows)} frames; '
          f'new grasp frames {sum(r["length"] for r in ea) * a.repeat} of '
          f'{sum(r["length"] for r in ep_rows if r["tasks"][0].startswith("pick up"))} grasp frames; {n_new} new episodes -> {out}', flush=True)


def check(a):
    root = Path(a.dataset)
    info, eps, data, st = read(root)
    keys = [k for k, f in info['features'].items() if f.get('dtype') == 'video']
    assert info['total_episodes'] == len(eps), 'total_episodes'
    assert info['total_frames'] == len(data), 'total_frames'
    idx = np.array([r['index'] for r in data])
    assert (np.sort(idx) == np.arange(len(data))).all(), 'index not 0..n-1'
    tasks = pd.read_parquet(root / 'meta/tasks.parquet')
    assert len(tasks) == info['total_tasks'], 'tasks'
    by_ep = {}
    for r in data:
        by_ep.setdefault(r['episode_index'], []).append(r)
    bad = 0
    for r in eps:
        fr = by_ep[r['episode_index']]
        n = r['length']
        ok = len(fr) == n and r['dataset_to_index'] - r['dataset_from_index'] == n
        ok &= sorted(x['frame_index'] for x in fr) == list(range(n))
        ok &= all(abs(x['timestamp'] - x['frame_index'] / info['fps']) < 1e-4 for x in fr)
        for k in keys:
            ok &= abs((r[f'videos/{k}/to_timestamp'] - r[f'videos/{k}/from_timestamp']) - n / info['fps']) < 1e-3
        bad += not ok
    print(f'{len(eps)} episodes, {len(data)} frames, {len(tasks)} tasks; episodes with wrong indices or lengths: {bad}')
    # decode the first and last frame of some episodes at their timestamps
    rng = np.random.default_rng(0)
    for r in [eps[0], eps[-1], *[eps[i] for i in rng.choice(len(eps), min(6, len(eps)), replace=False)]]:
        for k in keys:
            path = root / info['video_path'].format(video_key=k, chunk_index=r[f'videos/{k}/chunk_index'], file_index=r[f'videos/{k}/file_index'])
            t0, n = r[f'videos/{k}/from_timestamp'], r['length']
            want = [t0, t0 + (n - 1) / info['fps']]
            c = av.open(str(path))
            s = c.streams.video[0]
            got = {}
            c.seek(int(max(0, t0 - 1) / s.time_base), stream=s, backward=True)
            for f in c.decode(s):
                t = float(f.pts * s.time_base)
                for w in want:
                    if abs(t - w) < 1e-3:
                        got[w] = f.to_ndarray(format='rgb24').shape
                if t > want[1] + 0.1:
                    break
            c.close()
            shape = tuple(info['features'][k]['shape'])
            status = 'ok' if len(got) == 2 and all(g == shape for g in got.values()) else f'MISSING/BAD {got}'
            if status != 'ok':
                bad += 1
            print(f'  episode {r["episode_index"]:4d} {k.split(".")[-1]:4s} frames at {want[0]:.3f}/{want[1]:.3f} s: {status}')
    print('check passed' if not bad else f'check FAILED ({bad} problems)')
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('sessions', nargs='+')
    b.add_argument('--template', required=True, help='the path A export (features, schema, video settings)')
    b.add_argument('--out', required=True)
    b.add_argument('--include-slow', action='store_true')
    b.add_argument('--include-offline', action='store_true', help='for tests')
    b.add_argument('--max-tick-ms', type=float, default=60.0)
    b.add_argument('--min-frames', type=int, default=45)
    b.add_argument('--no-review', dest='review', action='store_false', help='ignore review.json')
    b.add_argument('--max-age-ms', type=float, default=100.0, help='leave out episodes with an older camera frame')
    b.add_argument('--max-stale', type=float, default=0.4, help='share of ticks whose camera frame is older than 50 ms '
                   '(the hand camera gives ~16-30 fps in the evening light: 25 %% in the first grasp; the operators\' '
                   'hand video repeats ~13 %% of its frames)')
    b.add_argument('--workers', type=int, default=4)
    m = sub.add_parser('merge')
    m.add_argument('--base', required=True)
    m.add_argument('--add', required=True)
    m.add_argument('--repeat', type=int, default=2)
    m.add_argument('--out', required=True)
    c = sub.add_parser('check')
    c.add_argument('dataset')
    a = p.parse_args()
    {'build': build, 'merge': merge, 'check': check}[a.cmd](a)


if __name__ == '__main__':
    main()
