"""Counterfactual coverage and atomic normalization safeguards for LeRobot v3."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from src.common import config

def grid() -> np.ndarray:
    b=config()['brick']; return np.array([[x,y] for x in b['scatter_x'] for y in b['scatter_y']])

def coverage(rows: list[dict], held_out: np.ndarray | None=None) -> dict:
    cells=Counter(); all_cells=Counter(); scenes=defaultdict(set); all_scenes=set(); positions=[]
    for r in rows:
        if r.get('scatter_slot') is None or r.get('skill') not in (2,3,4): continue
        all_cells[int(r['scatter_slot'])]+=1; all_scenes.add(r['seed']); positions.append(r['target_xy'])
        if not r.get('counterfactual'):continue
        cells[int(r['scatter_slot'])]+=1; scenes[r['seed']].add(r['target'])
    counts=[cells[i] for i in range(len(grid()))]; ratio=max(counts)/min(counts) if min(counts)>0 else float('inf')
    all_counts=[all_cells[i] for i in range(len(grid()))]; all_ratio=max(all_counts)/min(all_counts) if min(all_counts)>0 else float('inf')
    fraction=sum(len(v)>=2 for v in scenes.values())/max(1,len(all_scenes))
    positions=np.asarray(positions).reshape(-1,2); mean=positions.mean(0) if len(positions) else np.zeros(2); std=positions.std(0) if len(positions) else np.zeros(2)
    test=grid() if held_out is None else np.asarray(held_out); margin=config()['brick']['scatter_jitter'] if held_out is None else 0
    z=float(np.max((abs(test-mean)+margin)/np.maximum(std,1e-12)))
    return {'counts':counts,'all_scatter_counts':all_counts,'all_scatter_max_min':all_ratio,'max_min':ratio,'multi_target_fraction':fraction,'mean_xy':mean.tolist(),'std_xy':std.tolist(),'max_heldout_z':z,'passed':bool(ratio<=1.5 and all_ratio<=1.5 and fraction>=.5 and z<=2)}

def floor_stats(stats: dict, floor: float=.02) -> dict:
    state=stats['observation.state']; std=np.asarray(state['std'],dtype=float); n=std.shape[-1]
    if n not in (13,19,25) or not np.isfinite(std).all(): raise ValueError('unexpected state statistics')
    # Last seven are xyz/yaw/xyz; preserve angular scale and all physical telemetry.
    for i in (-7,-6,-5,-3,-2,-1): std[...,i]=np.maximum(std[...,i],floor)
    state['std']=std.tolist(); return stats

def guard_dataset(root: Path) -> dict:
    root=Path(root); path=root/'meta/stats.json'; stats=floor_stats(json.loads(path.read_text())); temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(stats,indent=2)); temp.replace(path); return stats

def read_manifest(root: Path) -> list[dict]:
    root=Path(root); p=root.parent/(root.name+'_accepted.jsonl'); return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def spatial_spread(rows: list[dict], cells: tuple[int, int] = (4, 3)) -> dict:
    """Gate: targets must cover the reachable table area evenly and scenes must not repeat.

    Counts one target per (seed, target brick) for skills 2-4 (PICK/PLACE segments of the same pick count once)
    on a grid over brick.area_x x brick.area_y; targets beyond area_x (the far 'edge' strip scene) are reported
    separately. Fails when any cell is starved (< 0.35x expected), any cell piles up (> 2.2x), the old centre box
    holds > 10% of targets, a scene (seed) is reused for several targets, or a seed appears in two shards.
    """
    b = config()['brick']; ax, ay = b.get('area_x', (.160, .295)), b.get('area_y', (-.057, .057))
    targets = {}; sources = defaultdict(set)
    for r in rows:
        if r.get('skill') not in (2, 3, 4) or r.get('target_xy') is None: continue
        targets[(r['seed'], r.get('target'))] = r['target_xy']; sources[r['seed']].add(r.get('source'))
    xy = np.asarray(list(targets.values()), float).reshape(-1, 2)
    inside = (xy[:, 0] <= ax[1] + 1e-9) & (xy[:, 0] >= ax[0] - .005)
    h, _, _ = np.histogram2d(xy[inside, 0], xy[inside, 1], bins=[np.linspace(*ax, cells[0] + 1), np.linspace(*ay, cells[1] + 1)])
    expected = max(inside.sum() / h.size, 1e-9)
    centre = float(np.mean((abs(xy[:, 0] - .235) < .012) & (abs(xy[:, 1]) < .012))) if len(xy) else 0.
    per_seed = Counter(seed for seed, _ in targets)
    reused = sum(n > 1 for n in per_seed.values()) / max(1, len(per_seed))
    cross = sum(len(s) > 1 for s in sources.values())
    enough = inside.sum() >= 15 * h.size
    report = {'targets': int(len(xy)), 'in_area': int(inside.sum()), 'beyond_area_x': int((~inside).sum()), 'grid': h.astype(int).tolist(),
              'min_over_expected': round(float(h.min() / expected), 2), 'max_over_expected': round(float(h.max() / expected), 2),
              'centre_box_share': round(centre, 3), 'reused_scene_fraction': round(reused, 3), 'seeds_in_several_shards': int(cross),
              'enough_targets': bool(enough)}
    report['passed'] = bool((not enough or (h.min() >= .35 * expected and h.max() <= 2.2 * expected)) and centre <= .10
                            and reused <= .02 and cross == 0)
    return report
