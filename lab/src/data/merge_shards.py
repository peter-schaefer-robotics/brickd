"""Merge finalized LeRobot v3 generation shards into one training dataset.

Each shard is a finished `generate_dataset` run (own seed range) with its `<root>_accepted.jsonl` manifest and
`<root>_chunk_weights.jsonl`. The merged dataset gets the LeRobot aggregate (videos, data, stats) and the
manifests re-indexed by episode offset, plus a `source` field naming the shard.

    python -m src.data.merge_shards --out data/merged shards/d1_000 shards/d1_001 shards/d2_000 ...
"""
import argparse, json
from pathlib import Path


def sidecar(root: Path, suffix: str) -> Path:
    return root.parent / (root.name + suffix)


def merge(shards: list[Path], out: Path, repo_id: str = 'local/so101_multitask') -> dict:
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    shards = [Path(s) for s in shards]; out = Path(out)
    if out.exists(): raise FileExistsError(out)
    counts = [LeRobotDatasetMetadata(repo_id, root=s).total_episodes for s in shards]
    aggregate_datasets([repo_id] * len(shards), repo_id, roots=shards, aggr_root=out)
    manifest, weights, offset = [], [], 0
    for s, n in zip(shards, counts):
        rows = [json.loads(l) for l in sidecar(s, '_accepted.jsonl').read_text().splitlines() if l.strip()]
        if len(rows) != n: raise ValueError(f'{s}: manifest has {len(rows)} rows, dataset {n} episodes')
        for r in rows: manifest.append({**r, 'episode_index': r['episode_index'] + offset, 'source': s.name})
        wp = sidecar(s, '_chunk_weights.jsonl')
        if wp.exists():
            for l in wp.read_text().splitlines():
                if l.strip():
                    w = json.loads(l)
                    if 'episode_index' in w: w['episode_index'] += offset
                    weights.append(w)
        offset += n
    sidecar(out, '_accepted.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in manifest))
    sidecar(out, '_chunk_weights.jsonl').write_text(''.join(json.dumps(w) + '\n' for w in weights))
    merged = LeRobotDatasetMetadata(repo_id, root=out)
    if merged.total_episodes != offset: raise RuntimeError(f'merged {merged.total_episodes} episodes, expected {offset}')
    from src.data.coverage import guard_dataset
    guard_dataset(out)
    try:
        from src.data.quantiles import update_quantiles
        update_quantiles(out)
    except Exception as exc:  # quantiles are a training convenience, not a correctness gate
        print('WARNING: quantile update failed:', exc)
    return {'episodes': offset, 'frames': merged.total_frames, 'shards': {s.name: n for s, n in zip(shards, counts)}}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True); p.add_argument('--repo-id', default='local/so101_multitask')
    p.add_argument('shards', nargs='+')
    a = p.parse_args(); print(json.dumps(merge(a.shards, Path(a.out), a.repo_id), indent=1))
