"""Mirror VLA-bench progress to / from the private HF model repo so a dead cloud VM never costs a restart.

push: uploads reports/, bench.log and per-model runs/<model>/ results (train_meta, eval/offline/inference
      JSONs, train.log, ckpt_*m snapshots, videos) plus the newest LeRobot resume checkpoint (weights +
      optimizer/scheduler state) of each run dir. Older resume checkpoints are pruned from the repo.
pull: restores all of that into --root, so run_vla_bench.sh skips finished stages and train_vla_bench.py
      resumes the in-progress segment from the last pushed step.

    python -m src.training.hf_bench_sync push --root /content/vla_bench [--loop 300]
    python -m src.training.hf_bench_sync pull --root /content/vla_bench
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

RUN_DIRS = ('run', 'stage1', 'stage2')
RESULT_PATTERNS = ['train_meta.json', '*.json', 'train.log', 'ckpt_*m/**', 'videos_*/**']


def _numbered(ck_root: Path) -> list[Path]:
    if not ck_root.is_dir():
        return []
    return sorted((p for p in ck_root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))


def push_once(api, repo: str, root: Path) -> None:
    api.create_repo(repo, repo_type='model', private=True, exist_ok=True)
    remote = set(api.list_repo_files(repo, repo_type='model'))
    for name in ('bench.log',):
        if (root / name).is_file():
            api.upload_file(path_or_fileobj=str(root / name), path_in_repo=name, repo_id=repo, repo_type='model')
    if (root / 'reports').is_dir():
        api.upload_folder(folder_path=str(root / 'reports'), path_in_repo='reports', repo_id=repo, repo_type='model')
    runs = root / 'runs'
    for mdir in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []:
        base = f'runs/{mdir.name}'
        api.upload_folder(folder_path=str(mdir), path_in_repo=base, repo_id=repo, repo_type='model',
                          allow_patterns=RESULT_PATTERNS, ignore_patterns=[f'{d}/**' for d in RUN_DIRS])
        for rd in RUN_DIRS:
            steps = _numbered(mdir / rd / 'checkpoints')
            if not steps:
                continue
            newest = steps[-1]
            # Skip a checkpoint that is still being written (LeRobot writes training_state last).
            if not (newest / 'training_state').is_dir() or time.time() - newest.stat().st_mtime < 30:
                if len(steps) < 2:
                    continue
                newest = steps[-2]
            dst = f'{base}/{rd}/checkpoints/{newest.name}'
            if not any(f.startswith(dst + '/') for f in remote):
                api.upload_folder(folder_path=str(newest), path_in_repo=dst, repo_id=repo, repo_type='model')
                print(f'pushed resume checkpoint {dst}', flush=True)
            # Prune older resume checkpoints from the repo (keep only the newest).
            prefix = f'{base}/{rd}/checkpoints/'
            old = {f[len(prefix):].split('/')[0] for f in remote if f.startswith(prefix)} - {newest.name}
            for step in sorted(old):
                if step.isdigit() and int(step) < int(newest.name):
                    api.delete_folder(path_in_repo=prefix + step, repo_id=repo, repo_type='model',
                                      commit_message=f'prune resume checkpoint {step}')
    print(f'[{time.strftime("%H:%M:%S")}] synced {root} -> hf://{repo}', flush=True)


def pull(api, repo: str, root: Path) -> None:
    from huggingface_hub import snapshot_download
    if not api.repo_exists(repo, repo_type='model'):
        print(f'no hf://{repo} yet; nothing to restore', flush=True)
        return
    # bench.log is live (tee'd) on the new VM; never clobber it.
    snapshot_download(repo_id=repo, repo_type='model', local_dir=str(root), ignore_patterns=['bench.log', '.gitattributes'])
    print(f'restored hf://{repo} -> {root}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['push', 'pull'])
    p.add_argument('--root', required=True)
    p.add_argument('--repo', default='IntelHack/so101-vla-bench')
    p.add_argument('--loop', type=float, default=0, help='push every N seconds until killed')
    a = p.parse_args()
    from huggingface_hub import HfApi
    api, root = HfApi(), Path(a.root)
    if a.action == 'pull':
        pull(api, a.repo, root)
        return
    while True:
        try:
            push_once(api, a.repo, root)
        except Exception as e:  # never let a transient HF error kill the daemon
            print(f'HF sync failed (will retry): {e!r}', flush=True)
        if a.loop <= 0:
            break
        time.sleep(a.loop)


if __name__ == '__main__':
    main()
