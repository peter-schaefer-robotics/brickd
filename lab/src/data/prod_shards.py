"""Production dataset shards: generate, claim, push and pull via the HF dataset repo (crash-safe, multi-machine).

Every shard is an independent, finalized `generate_dataset` run over its own seed range. Finished shards are
pushed to `hf://datasets/<repo>/shards/<name>/` with a `DONE.json` marker; a machine working on a shard writes
`claims/<name>.json`, so two machines never generate the same shard. A dead machine's claim
expires after CLAIM_TTL_S and the shard is regenerated from scratch (no partial resume).

    python -m src.data.prod_shards generate --root /content/prod/shards --owner vm [--reverse] [--workers N]
    python -m src.data.prod_shards pull     --root /content/prod/shards
    python -m src.data.prod_shards wait     --timeout 3600     # until every shard is DONE (or unclaimed)
    python -m src.data.prod_shards status
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

REPO = os.environ.get('PROD_DATA_REPO', 'IntelHack/so101-vla-prod-data')
CLAIM_TTL_S = 4 * 3600
COMMON = ['--profile', 'full_dr', '--gripper', 'flex', '--phase-mode', 'vla', '--cameras', 'top', 'wrist', 'inspect',
          '--wrist-size', '256', '--max-attempts', '8']
DISTURB = ['--disturbance-prob', '0.6', '--disturbance-kinds', 'nudge', 'slip', 'bin_shift', 'hand_steal', 'hand_rotate',
           'hand_occlude', 'sensor_dropout', 'gripper_offset']  # external_slip: 0/3 verified slips in phased mode
# name, episodes (accepted rollouts), first seed, generator flags. D1 basic = 400, D2 full = 600 (200 counterfactual).
SHARDS = (
    [(f'd1_{i}', 100, 600000 + 10000 * i, ['--mode', 'focused', '--tasks', '2', '3', '4', '--disturbance-prob', '0', '--recovery-start-prob', '0.2']) for i in range(4)]
    + [(f'd2f_{i}', 100, 700000 + 10000 * i, ['--mode', 'focused', '--tasks', '2', '3', '4', '--recovery-start-prob', '0.2', *DISTURB]) for i in range(4)]
    + [(f'd2c_{i}', 100, 800000 + 10000 * i, ['--mode', 'counterfactual', '--tasks', '2', '4', '--recovery-start-prob', '0.2', '--disturbance-prob', '0.2',
                                              '--disturbance-kinds', 'nudge', 'slip', 'bin_shift', 'hand_steal', 'hand_occlude']) for i in range(2)]
)


if os.environ.get('PROD_SHARD_TEST'):  # tiny end-to-end test against a throwaway repo: N shards x 2 rollouts
    SHARDS = [(n, 2, seed, flags) for n, _, seed, flags in SHARDS][:int(os.environ['PROD_SHARD_TEST'])]


def retry(fn, *args, tries=6, **kw):
    """HF Hub calls overnight: a single 5xx/429/timeout must not end the run. Exponential backoff + jitter."""
    import random
    for k in range(tries):
        try: return fn(*args, **kw)
        except Exception as exc:
            if k == tries - 1: raise
            wait = min(300, 10 * 2 ** k) * (0.5 + random.random())
            print(time.strftime('%H:%M:%S'), f'HF call {getattr(fn, "__name__", fn)} failed ({exc!r:.200}); retry in {wait:.0f}s', flush=True)
            time.sleep(wait)


def api():
    from huggingface_hub import HfApi
    a = HfApi(); retry(a.create_repo, REPO, repo_type='dataset', private=True, exist_ok=True); return a


def remote_state(a) -> tuple[set, dict]:
    files = set(retry(a.list_repo_files, REPO, repo_type='dataset'))
    done = {f.split('/')[1] for f in files if f.startswith('shards/') and f.endswith('/DONE.json')}
    claims = {}
    for f in files:
        if f.startswith('claims/') and Path(f).stem not in done:
            from huggingface_hub import hf_hub_download
            try: claims[Path(f).stem] = json.loads(Path(retry(hf_hub_download, REPO, f, repo_type='dataset', force_download=True)).read_text())
            except Exception: pass
    return done, claims


def put_json(a, path: str, obj: dict):
    retry(a.upload_file, path_or_fileobj=json.dumps(obj).encode(), path_in_repo=path, repo_id=REPO, repo_type='dataset')


def generate(root: Path, owner: str, workers: int, reverse: bool):
    a = api(); root.mkdir(parents=True, exist_ok=True)
    for name, episodes, seed, flags in (reversed(SHARDS) if reverse else SHARDS):
        done, claims = remote_state(a)
        if name in done: continue
        c = claims.get(name)
        if c and c.get('owner') != owner and time.time() - c.get('time', 0) < CLAIM_TTL_S:
            print(f'skip {name}: claimed by {c["owner"]}', flush=True); continue
        put_json(a, f'claims/{name}.json', {'owner': owner, 'time': time.time()})
        out = root / name
        for p in (out, *[root / (name + s) for s in ('_accepted.jsonl', '_failed.jsonl', '_chunk_weights.jsonl')]):
            if p.is_dir(): shutil.rmtree(p)
            elif p.exists(): p.unlink()
        cmd = [sys.executable, '-m', 'src.data.generate_dataset', '--root', str(out), '--episodes', str(episodes), '--seed', str(seed),
               '--workers', str(workers), *COMMON, *flags]
        print(time.strftime('%H:%M:%S'), 'GENERATE', name, ' '.join(cmd), flush=True); t0 = time.time()
        with open(root / f'{name}.log', 'w') as log: rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        n = sum(1 for _ in open(root / (name + '_accepted.jsonl'))) if (root / (name + '_accepted.jsonl')).exists() else 0
        # A run that ends short of its quota still finalizes its dataset (generate_dataset's `finally`): keep it.
        # Keep a shard only if it ran clean or got at least half its quota (an early crash would otherwise be marked
        # DONE and forfeit the rest); otherwise leave the claim to expire so a later run regenerates it.
        if not (out / 'meta/info.json').exists() or n == 0 or (rc != 0 and n < episodes // 2):
            print(f'{name} FAILED rc={rc} episodes={n}; claim left to expire', flush=True); continue
        info = {'owner': owner, 'rc': rc, 'episodes': n, 'minutes': round((time.time() - t0) / 60, 1), 'time': time.time()}
        for f in [root / (name + s) for s in ('_accepted.jsonl', '_failed.jsonl', '_chunk_weights.jsonl')] + [root / f'{name}.log']:
            if f.exists(): retry(a.upload_file, path_or_fileobj=str(f), path_in_repo=f'shards/{f.name}', repo_id=REPO, repo_type='dataset')
        retry(a.upload_folder, folder_path=str(out), path_in_repo=f'shards/{name}', repo_id=REPO, repo_type='dataset')
        put_json(a, f'shards/{name}/DONE.json', info)
        print(time.strftime('%H:%M:%S'), 'PUSHED', name, info, flush=True)


def pull(root: Path, only: list[str] | None = None) -> list[str]:
    """Download finished shards (or exactly `only`, e.g. the set a resumed training run was merged from)."""
    from huggingface_hub import snapshot_download
    a = api(); done, _ = remote_state(a)
    if only is not None:
        missing = set(only) - done
        if missing: raise RuntimeError(f'shards {sorted(missing)} are not DONE on HF')
        done = set(only)
    local = root.parent
    retry(snapshot_download, REPO, repo_type='dataset', local_dir=str(local / '_hf'),
          allow_patterns=[p for n in sorted(done) for p in (f'shards/{n}/*', f'shards/{n}_*')])
    root.mkdir(parents=True, exist_ok=True)
    for name in sorted(done):
        src = local / '_hf' / 'shards' / name
        if not (root / name / 'meta/info.json').exists():
            if (root / name).exists(): shutil.rmtree(root / name)
            shutil.copytree(src, root / name)
        for s in ('_accepted.jsonl', '_failed.jsonl', '_chunk_weights.jsonl'):
            f = local / '_hf' / 'shards' / (name + s)
            if f.exists(): shutil.copy(f, root / (name + s))
    return sorted(done)


def wait(timeout: float) -> set:
    a = api(); t0 = time.time()
    while True:
        try: done, claims = remote_state(a)
        except Exception as exc: print('status check failed:', repr(exc)[:200], flush=True); time.sleep(120); continue
        pending = [n for n, *_ in SHARDS if n not in done]
        live = [n for n in pending if n in claims and time.time() - claims[n].get('time', 0) < CLAIM_TTL_S]
        print(time.strftime('%H:%M:%S'), f'done {len(done)}/{len(SHARDS)}; in progress elsewhere: {live}', flush=True)
        if not live or time.time() - t0 > timeout: return done
        time.sleep(120)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('cmd', choices=['generate', 'pull', 'wait', 'status'])
    p.add_argument('--root', type=Path); p.add_argument('--owner', default='vm'); p.add_argument('--workers', type=int, default=8)
    p.add_argument('--reverse', action='store_true'); p.add_argument('--timeout', type=float, default=3600)
    p.add_argument('--only', help='JSON file with the exact shard list to pull')
    a = p.parse_args()
    if a.cmd == 'generate': generate(a.root, a.owner, a.workers, a.reverse)
    elif a.cmd == 'pull': print(json.dumps(pull(a.root, json.loads(Path(a.only).read_text()) if a.only else None)))
    elif a.cmd == 'wait': print(json.dumps(sorted(wait(a.timeout))))
    else: d, c = remote_state(api()); print(json.dumps({'done': sorted(d), 'claims': c}, indent=1))
