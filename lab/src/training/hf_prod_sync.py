"""Mirror the production training run to HF and restore it on a fresh VM.

push: every checkpoint's `pretrained_model` is kept (for picking the best one) unless SO101_KEEP_EVERY is set: then
      only steps divisible by it (checkpoint-directory units) plus the newest are kept, and older resume-only saves are
      deleted locally and on HF. That allows frequent resume saves without turning each into an eval candidate. Only the newest checkpoint's
      `training_state` (optimizer/scheduler, for resume) is kept, older ones are deleted remotely. Only steps up
      to LeRobot's `checkpoints/last` symlink are considered (complete). Also mirrors logs/reports.
pull: downloads the newest checkpoint (weights + training_state) and recreates `checkpoints/last`, so
      `lerobot-train --config_path=<out>/checkpoints/last/pretrained_model/train_config.json --resume=true` continues.

    python -m src.training.hf_prod_sync push --root /content/prod [--loop 300]
    python -m src.training.hf_prod_sync pull --root /content/prod
"""
import argparse, json, os, shutil, time
from pathlib import Path

REPO = os.environ.get('PROD_MODEL_REPO', 'IntelHack/so101-vla-prod')
FILES = ('reports', 'audit.json', 'throughput.json', 'train.val_episodes.json', 'steps.json', 'shards_done.json', 'README.md', 'frame_weights.json')
STATE_FILES = ('training_step.json', 'optimizer_state.safetensors', 'optimizer_param_groups.json', 'scheduler_state.json', 'rng_state.safetensors')
KEEP_EVERY = int(os.environ.get('SO101_KEEP_EVERY') or 0)   # 0: keep every checkpoint
# Extra weights kept on HF (not as local eval candidates): steps divisible by SO101_HF_KEEP_EVERY (checkpoint-dir units).
# A live run can switch it via <root>/.hf_keep_every (an integer), since the sync loop's environment is fixed at launch.
HF_KEEP_EVERY = int(os.environ.get('SO101_HF_KEEP_EVERY') or 0)


def hf_keep_every(root: Path) -> int:
    f = root / '.hf_keep_every'
    try: return int(f.read_text().strip()) if f.exists() else HF_KEEP_EVERY
    except ValueError: return HF_KEEP_EVERY
# Logs change constantly: uploaded every LOG_EVERY_S and on the final push only (keeps HF commits low).
LOGS = ('prod.log', 'ckpt_eval.log', 'ckpt_eval.detail.log', 'ckpt_eval.out', 'hf_sync.log')
LOG_EVERY_S = 1800   # prod.log: the local babysitter mirrors it every 5 min anyway; keep HF commits low
_last_log = [0.]


def retry(fn, *args, tries=6, **kw):
    import random
    for k in range(tries):
        try: return fn(*args, **kw)
        except Exception as exc:
            if k == tries - 1: raise
            wait = min(300, 10 * 2 ** k) * (0.5 + random.random())
            print(time.strftime('%H:%M:%S'), f'HF call failed ({exc!r:.200}); retry in {wait:.0f}s', flush=True); time.sleep(wait)


def api():
    from huggingface_hub import HfApi
    a = HfApi(); retry(a.create_repo, REPO, repo_type='model', private=True, exist_ok=True); return a


def complete_steps(ck: Path) -> list[Path]:
    last = ck / 'last'
    if not last.exists(): return []
    top = int(Path(os.path.realpath(last)).name)
    return sorted(p for p in ck.iterdir() if p.name.isdigit() and int(p.name) <= top and (p / 'pretrained_model').is_dir())


def kept(name: str, newest: str) -> bool:
    return not KEEP_EVERY or name == newest or int(name) % KEEP_EVERY == 0


def push(root: Path, final: bool = False):
    a = api(); ck = root / 'train' / 'checkpoints'; marker = root / '.hf_pushed'; marker.mkdir(exist_ok=True)
    steps = complete_steps(ck) if ck.exists() else []
    final_only = os.environ.get('SO101_HF_FINAL_ONLY') == '1'
    if final_only:
        steps = steps[-1:] if final else []
    newest_name = steps[-1].name if steps else ''
    hk = hf_keep_every(root)
    on_hf = lambda name: kept(name, newest_name) or bool(hk and int(name) % hk == 0)
    for p in steps:
        m = marker / p.name
        if not on_hf(p.name): continue
        if not m.exists():
            retry(a.upload_folder, folder_path=str(p / 'pretrained_model'), path_in_repo=f'checkpoints/{p.name}/pretrained_model', repo_id=REPO)
            m.touch(); print(time.strftime('%H:%M:%S'), 'pushed weights', p.name, flush=True)
    if steps:
        newest = steps[-1]; m = marker / (newest.name + '.state')
        if (newest / 'training_state').is_dir() and not m.exists():
            retry(a.upload_folder, folder_path=str(newest / 'training_state'), path_in_repo=f'checkpoints/{newest.name}/training_state', repo_id=REPO)
            m.touch(); print(time.strftime('%H:%M:%S'), 'pushed training_state', newest.name, flush=True)
            remote = {f.split('/')[1] for f in retry(a.list_repo_files, REPO) if f.startswith('checkpoints/') and '/training_state/' in f}
            for old in sorted(remote - {newest.name}):
                try: a.delete_folder(f'checkpoints/{old}/training_state', repo_id=REPO, commit_message=f'prune training_state {old}')
                except Exception as exc: print('prune failed', old, exc, flush=True)
        if KEEP_EVERY and (marker / (newest.name + '.state')).exists():
            # Newest resume point is on HF, so older resume-only saves are redundant locally and remotely.
            for p in steps[:-1]:
                if kept(p.name, newest.name): continue
                hf_only = on_hf(p.name)
                if hf_only and not (marker / p.name).exists(): continue   # weights not on HF yet: keep local copy
                shutil.rmtree(p, ignore_errors=True)
                protected = json.loads((marker / 'protected.json').read_text()) if (marker / 'protected.json').exists() else []
                if not hf_only and p.name not in protected and (marker / p.name).exists():
                    try: a.delete_folder(f'checkpoints/{p.name}', repo_id=REPO, commit_message=f'prune resume save {p.name}')
                    except Exception as exc: print('prune failed', p.name, exc, flush=True)
                    (marker / p.name).unlink(missing_ok=True)
                print(time.strftime('%H:%M:%S'), 'pruned resume save', p.name, flush=True)
    seen = marker / 'files.json'; stamps = json.loads(seen.read_text()) if seen.exists() else {}
    names = list(FILES) + (list(LOGS) if final or time.time() - _last_log[0] > LOG_EVERY_S else [])
    for name in names:
        f = root / name
        if not f.exists(): continue
        stamp = str(max((x.stat().st_mtime for x in f.rglob('*')), default=0) if f.is_dir() else f.stat().st_mtime)
        if stamps.get(name) == stamp: continue   # unchanged: no HF call at all
        try:
            if f.is_dir(): retry(a.upload_folder, folder_path=str(f), path_in_repo=name, repo_id=REPO)
            else: retry(a.upload_file, path_or_fileobj=str(f), path_in_repo=name, repo_id=REPO)
            stamps[name] = stamp
            if name in LOGS: _last_log[0] = time.time()
        except Exception as exc: print('upload failed', name, exc, flush=True)
    seen.write_text(json.dumps(stamps))


def pull(root: Path) -> str | None:
    from huggingface_hub import snapshot_download
    # A continuation into a new repo (e.g. v3) restores from SO101_PULL_REPO and pushes to REPO.
    src_repo = os.environ.get('SO101_PULL_REPO') or REPO
    a = api(); files = set(retry(a.list_repo_files, src_repo))
    # Resumable only if every training_state file and the train config made it (uploads can die half-way).
    steps = {f.split('/')[1] for f in files if f.startswith('checkpoints/') and '/training_state/' in f}
    states = sorted(s for s in steps if all(f'checkpoints/{s}/training_state/{x}' in files for x in STATE_FILES)
                    and f'checkpoints/{s}/pretrained_model/train_config.json' in files)
    for name in ('train.val_episodes.json', 'steps.json', 'throughput.json', 'shards_done.json'):
        if name in files: retry(snapshot_download, src_repo, local_dir=str(root), allow_patterns=[name])
    # Earlier runs' reports (progress.tsv, evals, videos) so a continuation appends instead of overwriting them.
    if any(f.startswith('reports/') for f in files): retry(snapshot_download, src_repo, local_dir=str(root), allow_patterns=['reports/*'])
    if not states: return None
    step = states[-1]; ck = root / 'train' / 'checkpoints'
    retry(snapshot_download, src_repo, local_dir=str(root / '_hf'), allow_patterns=[f'checkpoints/{step}/*'])
    ck.mkdir(parents=True, exist_ok=True)
    src = root / '_hf' / 'checkpoints' / step
    if not (ck / step).exists(): os.replace(src, ck / step)
    if (ck / 'last').is_symlink() or (ck / 'last').exists(): (ck / 'last').unlink()
    (ck / 'last').symlink_to(step)
    marker = root / '.hf_pushed'; marker.mkdir(exist_ok=True)
    remote_weights = sorted({f.split('/')[1] for f in files if f.startswith('checkpoints/') and f.endswith('/pretrained_model/config.json')})
    for s in remote_weights: (marker / s).touch()
    # Weights already on HF belong to an earlier run (final checkpoints, evals, merged exports): never prune them.
    (marker / 'protected.json').write_text(json.dumps(sorted(set(json.loads((marker / 'protected.json').read_text()) if (marker / 'protected.json').exists() else []) | set(remote_weights))))
    (marker / (step + '.state')).touch()
    return step


def archive(tag: str):
    """Copy the previous run's logs and card on HF to archive/<tag>/ before a continuation overwrites them."""
    from huggingface_hub import hf_hub_download
    a = api(); files = set(retry(a.list_repo_files, REPO))
    for name in (*LOGS, 'README.md', 'steps.json'):
        if name not in files or f'archive/{tag}/{name}' in files: continue
        path = retry(hf_hub_download, REPO, name)
        retry(a.upload_file, path_or_fileobj=path, path_in_repo=f'archive/{tag}/{name}', repo_id=REPO)
        print(time.strftime('%H:%M:%S'), 'archived', name, '->', f'archive/{tag}/{name}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('cmd', choices=['push', 'pull', 'archive']); p.add_argument('--tag', default='previous')
    p.add_argument('--root', type=Path, required=True); p.add_argument('--loop', type=float, default=0); p.add_argument('--final', action='store_true')
    a = p.parse_args()
    if a.cmd == 'pull': print('restored step', pull(a.root))
    elif a.cmd == 'archive': archive(a.tag)
    else:
        while True:
            try: push(a.root, final=a.final)
            except Exception as exc: print(time.strftime('%H:%M:%S'), 'push error', repr(exc), flush=True)
            if not a.loop: break
            time.sleep(a.loop)
