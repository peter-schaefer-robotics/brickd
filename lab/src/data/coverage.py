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
