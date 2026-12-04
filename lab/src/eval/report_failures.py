"""Stratified outcome reporting with honest unavailable metrics."""
from collections import defaultdict
from pathlib import Path
import argparse,json
import numpy as np

def metrics(rows: list[dict]) -> dict:
    n=len(rows);correct=sum(bool(r.get('success')) for r in rows);energy=[r.get('rapl_package_joules') for r in rows];lat=[v for r in rows for v in r.get('latencies_ms',[])];actions=sum(r.get('steps',0) for r in rows)
    return {'trials':n,'success':correct/n if n else None,'wrong':sum(bool(r.get('wrong')) for r in rows),'faults':sum(bool(r.get('fault')) for r in rows),'vla_fraction':sum(r.get('vla_actions',0) for r in rows)/actions if actions else None,'median_ms':float(np.median(lat)) if lat else None,'p95_ms':float(np.percentile(lat,95)) if lat else None,'joules_per_correct':sum(energy)/correct if correct and all(e is not None for e in energy) else None,'ik_fallback_fraction':sum(r.get('ik_fallback_actions',0) for r in rows)/actions if actions and all('ik_fallback_actions' in r for r in rows) else None,'recovery_rate':sum(bool(r.get('success') and r.get('disturbance_triggered') and r.get('disturbance_completed')) for r in rows)/n if n and any(r.get('disturbance') for r in rows) else None,'disturbance_trigger_rate':sum(bool(r.get('disturbance_triggered')) for r in rows)/n if n and any(r.get('disturbance') for r in rows) else None}

def stratify(rows: list[dict]) -> dict:
    keys=('slot','brick_size','bin_side','bin_kind','disturbance','calibration_offset_mm','backbone');groups=defaultdict(list)
    for r in rows:groups[tuple(str(r.get(k,'unavailable')) for k in keys)].append(r)
    return {'overall':metrics(rows),'strata':[dict(zip(keys,k))|metrics(v) for k,v in sorted(groups.items())]}

def write(reports: dict[str,dict],output: Path) -> None:
    output.parent.mkdir(parents=True,exist_ok=True);result={k:{**stratify(v['rows']),'swap_pairs':v.get('pairs_success'),'swap_total':v.get('pairs_total')} for k,v in reports.items()};output.write_text(json.dumps(result,indent=2));lines=['| Run | N | Success | Swap pairs | Wrong | Faults | VLA actions | IK fallback | Recovery | Triggered | Median ms | J/correct |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return '—' if x is None else f'{x:.3f}' if isinstance(x,float) else str(x)
    for name,r in result.items():
        m=r['overall'];lines.append('| '+' | '.join(map(fmt,[name,m['trials'],m['success'],f"{r['swap_pairs']}/{r['swap_total']}",m['wrong'],m['faults'],m['vla_fraction'],m['ik_fallback_fraction'],m['recovery_rate'],m['disturbance_trigger_rate'],m['median_ms'],m['joules_per_correct']]))+' |')
    for name,r in result.items():
        lines+=['',f'### {name}','| Cell | Size | Side | Receptacle | Disturbance | Calibration mm | Backbone | N | Success | Wrong | Faults |','|---|---|---|---|---|---|---|---:|---:|---:|---:|']
        for s in r['strata']:lines.append('| '+' | '.join(fmt(s[k]) for k in ('slot','brick_size','bin_side','bin_kind','disturbance','calibration_offset_mm','backbone','trials','success','wrong','faults'))+' |')
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',nargs='+',required=True,help='name=swap.json');p.add_argument('--output',default='failures.json');a=p.parse_args();write({k:json.loads(Path(v).read_text()) for k,v in (x.split('=',1) for x in a.report)},Path(a.output))
