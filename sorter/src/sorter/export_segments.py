"""Turn labelled, cut episodes into training datasets: one LeRobot v3 dataset per path, each piece an episode.

    python export_segments.py <dataset> <dataset>.cuts.json <out_dir>
    uv run --with pyarrow --with numpy --with pandas python export_segments.py ...

From the cuts file the labelling tool writes (cut_episodes.py, merged), every finished, not discarded episode
gives its pieces: path A = grasp + release (the short SmolVLA skills), path B = pick + place (the end-to-end VLA).
Each piece becomes one episode of <out_dir>/<dataset>_pathA and _pathB, with its prompt as the task.

Nothing is re-encoded: the pieces point into the original video files through their start and end times (LeRobot v3
stores episodes that way), so the export takes seconds and loses no quality. The video files are hard-linked when
possible, else copied. Depth streams are left out unless --with-depth; --cameras keeps only some colour cameras.
Automatic labels (auto_label.py) count only once accepted in the review page, unless --unreviewed.
Joint data, per-episode and overall statistics are computed for the pieces; image statistics are taken over from
the source episodes.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PATHS = {'A': ('grasp', 'release'), 'B': ('pick', 'place')}
NUMERIC = ['action', 'observation.state', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
QUANTILES = {'q01': .01, 'q10': .10, 'q50': .50, 'q90': .90, 'q99': .99}
ODD_LIMITS = {'grasp': (1.5, 6), 'release': (1.2, 6), 'pick': (0, 15), 'place': (0, 15)}  # seconds, as in /review


def stats(values):
    """LeRobot's per-feature statistics of an (n, d) or (n,) array."""
    v = np.asarray(values, np.float64)
    v = v.reshape(len(v), -1)
    out = {'min': v.min(0), 'max': v.max(0), 'mean': v.mean(0), 'std': v.std(0), 'count': np.array([len(v)])}
    out.update({k: np.quantile(v, q, axis=0) for k, q in QUANTILES.items()})
    return out


def read_source(root):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    episodes = {}
    for f in sorted((root / 'meta/episodes').rglob('*.parquet')):
        for r in pq.read_table(f).to_pylist():
            episodes[r['episode_index']] = r
    frames, schema_meta = {}, None
    for f in sorted((root / 'data').rglob('*.parquet')):
        t = pq.read_table(f)
        schema_meta = schema_meta or t.schema.metadata
        cols = {c: t.column(c).to_pylist() for c in ('action', 'observation.state', 'episode_index', 'frame_index')}
        ep = np.asarray(cols['episode_index'])
        for e in np.unique(ep):
            sel = np.where(ep == e)[0]
            sel = sel[np.argsort(np.asarray(cols['frame_index'])[sel])]
            part = {k: np.asarray([cols[k][i] for i in sel], np.float32) for k in ('action', 'observation.state')}
            frames.setdefault(int(e), []).append(part)
    frames = {e: {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} for e, parts in frames.items()}
    stats_json = json.loads((root / 'meta/stats.json').read_text()) if (root / 'meta/stats.json').exists() else {}
    return info, episodes, frames, schema_meta, stats_json


def export(root, cuts_path, out_root, path, cameras=None, with_depth=False, link=True, unreviewed=False):
    root, out_root = Path(root).resolve(), Path(out_root).resolve()
    info, episodes, frames, schema_meta, src_stats = read_source(root)
    cuts = json.loads(Path(cuts_path).read_text())['episodes']
    fps = float(info['fps'])
    keys = [k for k, f in info['features'].items() if f.get('dtype') == 'video'
            and (with_depth or not ((f.get('info') or {}).get('is_depth_map') or k.endswith('_depth')))
            and (cameras is None or k.split('.')[-1] in cameras)]
    pieces = []
    for e in sorted(cuts, key=int):
        c = cuts[e]
        if not c.get('done') or c.get('discard') or int(e) not in episodes or int(e) not in frames:
            continue
        if c.get('review') in ('open', 'fix') and not unreviewed:  # automatic labels nobody accepted yet
            continue
        for s in c.get('segments', []):
            if s['name'] in PATHS[path] and s['prompt'] and s['end'] > s['start']:
                pieces.append((int(e), s))
    out = out_root / f'{root.name}_path{path}'
    if out.exists():
        shutil.rmtree(out)
    (out / 'meta/episodes/chunk-000').mkdir(parents=True)
    (out / 'data/chunk-000').mkdir(parents=True)
    tasks = sorted({s['prompt'] for _, s in pieces})
    task_index = {t: i for i, t in enumerate(tasks)}
    rows, ep_rows, files, index = [], [], set(), 0
    for new_e, (src_e, s) in enumerate(pieces):
        src, fr = episodes[src_e], frames[src_e]
        start, end = s['start'], min(s['end'], len(fr['action']))
        n = end - start
        act, state = fr['action'][start:end], fr['observation.state'][start:end]
        ts = (np.arange(n) / fps).astype(np.float32)
        t_i = task_index[s['prompt']]
        for i in range(n):
            rows.append({'action': act[i].tolist(), 'observation.state': state[i].tolist(), 'timestamp': float(ts[i]),
                         'frame_index': i, 'episode_index': new_e, 'index': index + i, 'task_index': t_i})
        row = {'episode_index': new_e, 'tasks': [s['prompt']], 'length': n, 'data/chunk_index': 0, 'data/file_index': 0,
               'dataset_from_index': index, 'dataset_to_index': index + n}
        for k in keys:
            t0 = float(src[f'videos/{k}/from_timestamp'])
            row.update({f'videos/{k}/chunk_index': src[f'videos/{k}/chunk_index'],
                        f'videos/{k}/file_index': src[f'videos/{k}/file_index'],
                        f'videos/{k}/from_timestamp': t0 + start / fps, f'videos/{k}/to_timestamp': t0 + end / fps})
            files.add(info['video_path'].format(video_key=k, chunk_index=src[f'videos/{k}/chunk_index'],
                                                file_index=src[f'videos/{k}/file_index']))
        per = {'action': act, 'observation.state': state, 'timestamp': ts, 'frame_index': np.arange(n),
               'episode_index': np.full(n, new_e), 'index': np.arange(index, index + n), 'task_index': np.full(n, t_i)}
        for feat, values in per.items():
            for name, v in stats(values).items():
                row[f'stats/{feat}/{name}'] = v.tolist()
        for k in keys:  # images: the source episode's statistics
            for name in ['min', 'max', 'mean', 'std', 'count', *QUANTILES]:
                if f'stats/{k}/{name}' in src:
                    row[f'stats/{k}/{name}'] = src[f'stats/{k}/{name}']
        row.update({'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0})
        ep_rows.append(row)
        index += n
    if not pieces:
        return out, 0, 0
    src_schema = pq.read_schema(next((root / 'data').rglob('*.parquet')))
    schema = pa.schema([src_schema.field(c) for c in NUMERIC], metadata=schema_meta)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / 'data/chunk-000/file-000.parquet')
    pq.write_table(pa.Table.from_pylist(ep_rows), out / 'meta/episodes/chunk-000/file-000.parquet')
    pd.DataFrame({'task_index': list(range(len(tasks)))}, index=pd.Index(tasks, name='task')).to_parquet(out / 'meta/tasks.parquet')
    allv = {'action': np.asarray([r['action'] for r in rows]), 'observation.state': np.asarray([r['observation.state'] for r in rows]),
            **{k: np.asarray([r[k] for r in rows]) for k in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')}}
    out_stats = {feat: {k: v.tolist() for k, v in stats(values).items()} for feat, values in allv.items()}
    out_stats.update({k: src_stats[k] for k in keys if k in src_stats})
    (out / 'meta/stats.json').write_text(json.dumps(out_stats, indent=4))
    new_info = dict(info, total_episodes=len(pieces), total_frames=index, total_tasks=len(tasks),
                    splits={'train': f'0:{len(pieces)}'},
                    features={k: f for k, f in info['features'].items() if f.get('dtype') != 'video' or k in keys})
    (out / 'meta/info.json').write_text(json.dumps(new_info, indent=4))
    for rel in sorted(files):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        try:
            if not link:
                raise OSError
            os.link(root / rel, out / rel)
        except OSError:
            shutil.copy2(root / rel, out / rel)
    return out, len(pieces), index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', help='the source LeRobot dataset folder')
    p.add_argument('cuts', help='its (merged) .cuts.json')
    p.add_argument('out', help='folder for the training datasets')
    p.add_argument('--paths', default='A,B', help='A (grasp, release), B (pick, place) or both')
    p.add_argument('--cameras', help='keep only these colour cameras, e.g. top,hand')
    p.add_argument('--with-depth', action='store_true', help='keep the depth streams too')
    p.add_argument('--copy', action='store_true', help='copy the video files instead of hard-linking them')
    p.add_argument('--unreviewed', action='store_true', help='also automatic labels nobody accepted in the review')
    a = p.parse_args()
    cuts = json.loads(Path(a.cuts).read_text())['episodes']
    held = [e for e, c in cuts.items() if c.get('done') and not c.get('discard') and c.get('review') in ('open', 'fix')]
    if held:
        print(f'{len(held)} episodes with unreviewed automatic labels ' + ('included' if a.unreviewed else
              'left out (review them, or --unreviewed)') + f': {", ".join(sorted(held, key=int))}', flush=True)
    fps = float(json.loads((Path(a.dataset) / 'meta/info.json').read_text())['fps'])
    odd = [f'{e} {s["name"]} {(s["end"] - s["start"]) / fps:.1f} s' for e, c in sorted(cuts.items(), key=lambda x: int(x[0]))
           if c.get('done') and not c.get('discard') and (a.unreviewed or e not in held) for s in c.get('segments', [])
           if not ODD_LIMITS.get(s['name'], (0, 1e9))[0] <= (s['end'] - s['start']) / fps <= ODD_LIMITS.get(s['name'], (0, 1e9))[1]]
    if odd:
        print(f'pieces of unusual length, worth a look at their marks: {"; ".join(odd)}', flush=True)
    for path in a.paths.split(','):
        out, n, frames = export(a.dataset, a.cuts, a.out, path.strip(), a.cameras and a.cameras.split(','),
                                a.with_depth, not a.copy, a.unreviewed)
        print(f'path {path}: {n} pieces, {frames} frames ({frames / 30:.0f} s) -> {out}', flush=True)


if __name__ == '__main__':
    main()
