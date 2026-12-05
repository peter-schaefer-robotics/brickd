"""Per-frame sampling weights for training ("why didn't we already weight for quality?").

The generator already writes per-frame quality/progress weights (`<root>_chunk_weights.jsonl`, WARP-BC style
from src/data/quality.py: 0 = slow/stalled chunk, up to 3 = fast clean progress); until now training ignored
them. This builds one float32 array indexed by ABSOLUTE dataset frame index:

    w[frame] = chunk_weight[frame] * kind_mult[target_kind] * dagger_mult (correction demos) * segment_mult[segment]

floored at 0.5 (the judge's zero-weight "slow" chunks include the lift + pick-end hold right after the
jaw close, which success needs, so slow frames are halved, never dropped), then normalized to mean 1. `src/training/weighted_train.py` samples frames with these weights.

    python -m src.training.frame_weights --root DATA --out DATA_frame_weights.npy \
        --kind-mult curved_2x2=2 curved_2x3=2 curved_2x4=2 plate_2x4=1.5 slope_2x2=1.5 --dagger-mult 2
"""
import argparse, json
from pathlib import Path
import numpy as np


def sidecar(root: Path, suffix: str) -> Path:
    return root.parent / (root.name + suffix)


def build(root: Path, repo_id: str = 'local/so101_multitask', kind_mult: dict | None = None, dagger_mult: float = 1.,
          segment_mult: dict | None = None, quality: bool = True, floor: float = 0.5) -> tuple[np.ndarray, dict]:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    eps = meta.episodes; starts = np.asarray(eps['dataset_from_index']); ends = np.asarray(eps['dataset_to_index'])
    w = np.ones(int(ends.max()), np.float32)
    manifest = {}
    mp = sidecar(root, '_accepted.jsonl')
    if mp.exists():
        for l in mp.read_text().splitlines():
            if l.strip(): r = json.loads(l); manifest[r['episode_index']] = r
    stats = {'episodes': len(starts), 'with_quality': 0, 'kinds': {}, 'dagger': 0}
    if quality and sidecar(root, '_chunk_weights.jsonl').exists():
        for l in sidecar(root, '_chunk_weights.jsonl').read_text().splitlines():
            if not l.strip(): continue
            r = json.loads(l); e = r['episode_index']; q = np.asarray(r['weights'], np.float32)
            n = ends[e] - starts[e]; q = q[:n] if len(q) >= n else np.r_[q, np.full(n - len(q), np.median(q) if len(q) else 1.)]
            w[starts[e]:ends[e]] = q; stats['with_quality'] += 1
    for e in range(len(starts)):
        m = manifest.get(e, {}); mult = 1.
        k = m.get('target_kind')
        if k: stats['kinds'][k] = stats['kinds'].get(k, 0) + 1
        if kind_mult and k in kind_mult: mult *= kind_mult[k]
        if dagger_mult != 1. and (m.get('dagger_start') or (m.get('disturbance') == 'dagger')): mult *= dagger_mult; stats['dagger'] += 1
        if segment_mult and m.get('segment') in segment_mult: mult *= segment_mult[m['segment']]
        w[starts[e]:ends[e]] *= mult
    w = np.maximum(w, floor); w /= w.mean()
    # Effective sampling share per shape class (owner: don't forget normal bricks): box / hard / unknown (old manifests).
    cls = {}
    for e in range(len(starts)):
        k = manifest.get(e, {}).get('target_kind'); c = 'unknown' if not k else ('box' if k in ('brick_2x2', 'brick_2x4', 'duplo') else 'hard')
        cls[c] = cls.get(c, 0.) + float(w[starts[e]:ends[e]].sum())
    tot = sum(cls.values()); stats['effective_share'] = {c: round(v / tot, 3) for c, v in cls.items()}
    stats.update(mean=float(w.mean()), p10=float(np.percentile(w, 10)), p90=float(np.percentile(w, 90)), max=float(w.max()))
    return w, stats


def kv(items):
    out = {}
    for it in items or []:
        k, v = it.split('='); out[k] = float(v)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repo-id', default='local/so101_multitask'); p.add_argument('--kind-mult', nargs='*'); p.add_argument('--segment-mult', nargs='*')
    p.add_argument('--dagger-mult', type=float, default=1.); p.add_argument('--no-quality', action='store_true')
    a = p.parse_args()
    w, stats = build(a.root, a.repo_id, kv(a.kind_mult), a.dagger_mult, kv(a.segment_mult), not a.no_quality)
    np.save(a.out, w); print(json.dumps(stats))


if __name__ == '__main__': main()
