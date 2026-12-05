"""Pre-training audit of a (merged) VLA dataset. Exit code 1 if a hard check fails.

Hard checks: only the 3 fixed prompts; PICK episodes carry no bin coords, PLACE episodes no brick coords,
COMBINED both; finite stats; destination side (left/right of the robot) not lopsided; every prompt present
except in a correction-only shard, which can contain any subset of PICK and COMBINED.
Report: counts per prompt / segment / task / disturbance / counterfactual / source shard, episode lengths.

    python -m src.data.audit_dataset data/merged [--json out.json]
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np


def audit(root: Path) -> dict:
    import pandas as pd
    from src.common import VLA_PROMPTS, PROMPT_PICK, PROMPT_PLACE, PROMPT_COMBINED
    root = Path(root); fails = []
    mp = root.parent / (root.name + '_accepted.jsonl')
    rows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()] if mp.exists() else []
    correction_only = bool(rows) and all(r.get('dagger_start') for r in rows)
    tasks = pd.read_parquet(root / 'meta/tasks.parquet')
    names = {int(i): t for t, i in zip(tasks.index, tasks['task_index'])}
    allowed = {PROMPT_PICK, PROMPT_COMBINED} if correction_only else set(VLA_PROMPTS)
    extra = set(names.values()) - allowed
    if extra: fails.append(f'unexpected prompts: {sorted(extra)}')
    missing = set() if correction_only else allowed - set(names.values())
    if missing: fails.append(f'missing prompts: {sorted(missing)}')
    data = pd.concat([pd.read_parquet(p, columns=['episode_index', 'task_index', 'observation.state'])
                      for p in sorted((root / 'data').rglob('*.parquet'))])
    per_prompt = Counter(); lengths = {}; side = Counter(); bad_state = Counter()
    for ep, g in data.groupby('episode_index'):
        prompt = names[int(g['task_index'].iloc[0])]; per_prompt[prompt] += 1; lengths.setdefault(prompt, []).append(len(g))
        st = np.stack(g['observation.state'].to_numpy()); tgt = st[:, -7:]
        if not np.isfinite(st).all(): bad_state['non-finite'] += 1
        brick_on, bin_on = np.abs(tgt[:, :3]).sum(1) > 0, np.abs(tgt[:, 4:]).sum(1) > 0
        if prompt == PROMPT_PICK and bin_on.any(): bad_state['pick with bin coords'] += 1
        if prompt == PROMPT_PLACE and brick_on.any(): bad_state['place with brick coords'] += 1
        if prompt == PROMPT_COMBINED and not (brick_on.all() and bin_on.all()): bad_state['combined missing coords'] += 1
        if prompt in (PROMPT_PLACE, PROMPT_COMBINED) and bin_on.any(): side['left' if tgt[bin_on][0, 5] > 0 else 'right'] += 1
    for k, v in bad_state.items(): fails.append(f'{v} episodes: {k}')
    n_side = side['left'] + side['right']
    if n_side >= 40 and min(side['left'], side['right']) / n_side < .35: fails.append(f'destination side lopsided: {dict(side)}')
    stats = json.loads((root / 'meta/stats.json').read_text())
    def finite(x):
        if isinstance(x, dict): return all(finite(v) for v in x.values())
        if isinstance(x, list): return all(finite(v) for v in x)
        return not isinstance(x, float) or np.isfinite(x)
    if not finite(stats): fails.append('non-finite values in meta/stats.json')
    report = {'episodes': int(data['episode_index'].nunique()), 'frames': int(len(data)),
              'per_prompt': dict(per_prompt), 'destination_side': dict(side),
              'length_median': {k: int(np.median(v)) for k, v in lengths.items()}}
    if mp.exists():
        if len(rows) != report['episodes']: fails.append(f"manifest {len(rows)} rows vs {report['episodes']} episodes")
        report.update({'per_segment': dict(Counter(r.get('segment') for r in rows)), 'per_task': dict(Counter(r.get('task') for r in rows)),
                       'per_disturbance': dict(Counter(r.get('disturbance') for r in rows)),
                       'counterfactual': sum(bool(r.get('counterfactual')) for r in rows),
                       'per_source': dict(Counter(r.get('source') for r in rows)),
                       'relaxed_gates': sum(bool(r.get('relaxed_gates')) for r in rows),
                       'dagger_starts': sum(bool(r.get('dagger_start')) for r in rows),
                       'per_target_kind': dict(Counter(r['target_kind'] for r in rows if r.get('target_kind')))})
        from src.common import config
        if config()['brick'].get('placement') == 'uniform' and not correction_only:
            from src.data.coverage import spatial_spread
            report['spread'] = spread = spatial_spread(rows)
            if not spread['passed']: fails.append(f'target spread/scene reuse gate failed: {spread}')
    report['failures'] = fails; report['passed'] = not fails
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root'); p.add_argument('--json')
    a = p.parse_args(); r = audit(Path(a.root)); print(json.dumps(r, indent=1))
    if a.json: Path(a.json).write_text(json.dumps(r, indent=1))
    sys.exit(0 if r['passed'] else 1)
