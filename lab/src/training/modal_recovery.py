"""Mirror complete resume points and reports to an independently committed Volume."""

import shutil
from pathlib import Path

from src.training.hf_prod_sync import LOGS, STATE_FILES, complete_steps


def mirror(root: Path, destination: Path, commit):
    checkpoints = root / 'train' / 'checkpoints'
    complete = complete_steps(checkpoints) if checkpoints.is_dir() else []
    latest = complete[-1] if complete else None
    changed = False
    saved = destination / 'checkpoints'
    if latest and not (saved / latest.name).exists():
        state = latest / 'training_state'
        model = latest / 'pretrained_model'
        if ((model / 'train_config.json').is_file()
                and all((state / filename).is_file() for filename in STATE_FILES)
                and any((model / name).is_file() for name in ('adapter_model.safetensors', 'model.safetensors'))):
            saved.mkdir(parents=True, exist_ok=True)
            staging = saved / '.staging'
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(latest, staging)
            staging.rename(saved / latest.name)
            changed = True
    reports = root / 'reports'
    files = [root / name for name in (*LOGS, 'README.md', 'steps.json', 'throughput.json', 'audit.json')]
    files.extend(f for f in reports.rglob('*') if f.is_file() and not f.name.startswith('.') and f.suffix != '.tmp')
    for source in files:
        target = destination / source.relative_to(root)
        staging = target.with_name(f'.{target.name}.staging')
        try:
            stat = source.stat()
            if target.is_file() and (target.stat().st_mtime_ns, target.stat().st_size) == (stat.st_mtime_ns, stat.st_size):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, staging)
        except FileNotFoundError:
            staging.unlink(missing_ok=True)
            continue
        staging.replace(target)
        changed = True
    if not changed:
        return
    commit()
    print(f'Volume recovery committed: {latest.name if latest else "reports"}', flush=True)
    # Prune only after the replacement is durably committed.
    prior = sorted(p for p in saved.iterdir() if p.name.isdigit()) if saved.is_dir() else []
    for path in prior[:-2]:
        shutil.rmtree(path)
    if len(prior) > 2:
        commit()
