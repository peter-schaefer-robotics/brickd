#!/usr/bin/env python3
"""The hardware-in-the-loop comparison (policy_compare.py on the real arm) joined with the accelerator telemetry:
per run and per policy, what was grasped, how fast, on which device, at what load and power.

    ~/so101-vla-env/bin/python hil_report.py [--date 2026-12-06] [--out ~/so101-accel/hil/<date>]

Inputs (all on the robot laptop; nothing is changed):
- ~/so101-data/grasp_tests/policy_compare_<date>.csv: per run the policy, slot, spot, brick, start/end and the
  operator's verdict (held / missed / fell) and interventions (policy_compare.py).
- ~/so101-data/grasp_tests/<date>.csv: the grasp script's own row per trial (its automatic verdict, seconds,
  predictions, mean seconds per prediction) and <date>/<HHMMSS>_t<n>/steps.csv (every action; the pause between two
  chunks is the time the arm waits for the next prediction: hand picture, pre-processing, inference, post-processing).
- ~/so101-accel/telemetry/<date>.jsonl (accel_monitor.py, 2 samples/s): CPU / iGPU / NPU busy, SoC power, RAM, which
  process used the iGPU and the CPU.
Outputs: hil_runs.csv (one joined row per run), hil_report.json and hil_report.md (per policy tables, script verdict vs
operator as precision / recall / F1, the inspection models' numbers with their sources). Charts: accel_charts.py --hil.

Success is the comparison's own rule: the operator's "held" and no intervention; runs repeated because of a wrong
detection or prompt and the warm-up block are listed but not counted.
"""
import argparse
import csv
import json
import math
import statistics as st
from datetime import datetime
from pathlib import Path

H = Path.home()
RUNTIME = {  # how each policy runs in the comparison (policy_compare.py: ~/grasp without OpenVINO env; Pi0.5 via Studio)
    'GRAB+': ('iGPU', 'PyTorch XPU, bf16'), 's4': ('iGPU', 'PyTorch XPU, bf16'), 's4new': ('iGPU', 'PyTorch XPU, bf16'),
    'Pi0.5': ('iGPU', 'PyTorch XPU in the Studio server'), 'xo': ('iGPU', 'PyTorch XPU, bf16'),
}
# Inspection models, measured offline on the station crops (sources in the text): (name, tp, fn, fp, tn, unit, note)
INSPECTION = [
    ('PatchCore v2_masked, worst of 18 views', 11, 3, 0, 11, 'bricks',
     'eval_station_patchcore.py on the 558 station crops: 11 of 14 marked bricks flagged, 3 uncertain (counted as '
     'missed), 0 of 11 clean bricks flagged; fitted on all 11 clean bricks, so the clean side is optimistic'),
    ('YOLO11n-cls v2_masked, mark in any view', 4, 0, 0, 2, 'held-out bricks',
     'station_inspection_v2_masked README: 6 of 6 held-out bricks right (4 marked, 2 clean); per view accuracy 0.954, '
     'recall good 0.98 / circle 0.73 / cross 1.00'),
]


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


def prf(tp, fn, fp, tn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    acc = (tp + tn) / (tp + fn + fp + tn) if tp + fn + fp + tn else None
    rnd = lambda v: None if v is None else round(v, 3)
    return {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'precision': rnd(p), 'recall': rnd(r), 'f1': rnd(f), 'accuracy': rnd(acc)}


def steps_pauses(path):
    rows = list(csv.DictReader(open(path)))
    out, prev = [], None
    for r in rows:
        if r.get('step') == '0' and prev is not None:
            try:
                out.append(round((float(r['t']) - float(prev['t'])) * 1000))
            except (KeyError, ValueError):
                pass
        prev = r
    return out


def telemetry(samples, t0, t1):
    w = [s for s in samples if t0 <= s['t'] <= t1]
    if not w:
        return {}
    mean = lambda k: round(st.fmean([s[k] for s in w if s.get(k) is not None]), 1) if any(s.get(k) is not None for s in w) else None
    energy = 0.0
    for a, b in zip(w, w[1:]):
        if a.get('package_W') is not None:
            energy += a['package_W'] * (b['t'] - a['t'])
    gpu_by, cpu_by = {}, {}
    for s in w:
        for k, v in (s.get('gpu_by') or {}).items():
            gpu_by[k] = gpu_by.get(k, 0.0) + v / len(w)
        for k, v in (s.get('cpu_by') or {}).items():
            cpu_by[k] = cpu_by.get(k, 0.0) + v / len(w)
    top = lambda d: dict(sorted(((k, round(v, 1)) for k, v in d.items() if v >= 0.5), key=lambda x: -x[1])[:3])
    return {'samples': len(w), 'cpu_mean': mean('cpu'), 'gpu_mean': mean('gpu'),
            'gpu_max': max((s.get('gpu') or 0) for s in w), 'npu_mean': mean('npu'), 'soc_W_mean': mean('package_W'),
            'energy_J': round(energy, 1), 'temp_max': max((s.get('temp_C') or 0) for s in w),
            'mem_used_max_gb': max((s.get('mem_used_gb') or 0) for s in w) or None, 'gpu_by': top(gpu_by), 'cpu_by': top(cpu_by)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--date', default=datetime.now().strftime('%Y-%m-%d'))
    p.add_argument('--grasp-dir', type=Path, default=H / 'so101-data/grasp_tests')
    p.add_argument('--telemetry', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--include-warmup', action='store_true')
    a = p.parse_args()
    g = a.grasp_dir
    comp = g / f'policy_compare_{a.date}.csv'
    if not comp.exists():
        raise SystemExit(f'no comparison log {comp}')
    runs = list(csv.DictReader(open(comp)))
    glog = list(csv.DictReader(open(g / f'{a.date}.csv'))) if (g / f'{a.date}.csv').exists() else []
    for r in glog:
        r['_t'] = ts(r['time'])
    trials = []
    day = g / a.date
    if day.is_dir():
        for d in day.iterdir():
            if (d / 'steps.csv').exists():
                try:
                    trials.append((datetime.strptime(f'{a.date} {d.name[:6]}', '%Y-%m-%d %H%M%S').timestamp(), d))
                except ValueError:
                    pass
    tel_path = a.telemetry or H / f'so101-accel/telemetry/{a.date}.jsonl'
    samples = [json.loads(ln) for ln in open(tel_path) if ln.strip()] if tel_path.exists() else []
    out = (a.out or H / f'so101-accel/hil/{a.date}').expanduser()
    out.mkdir(parents=True, exist_ok=True)

    joined = []
    for r in runs:
        t0, t1 = ts(r['start']), ts(r['end'])
        row = {k: r[k] for k in ('block', 'round', 'slot', 'spot', 'brick', 'policy', 'turn', 'start', 'end', 'run',
                                 'operator', 'intervention')}
        row['zone'] = 'inside' if r['spot'].startswith('Z') else 'outside'
        row['size'] = '2x4' if '2x4' in r['brick'] else '2x2' if '2x2' in r['brick'] else r['brick'].split()[-1]
        row['seconds'] = round(t1 - t0, 1)
        row['repeated'] = '(repeated)' in (r['intervention'] or '')
        row['counted'] = not row['repeated'] and (a.include_warmup or r['block'] != 'warmup')
        row['held'] = r['operator'] == 'held'
        row['success'] = row['held'] and not (r['intervention'] or '').strip()
        gl = [x for x in glog if t0 - 1 <= x['_t'] <= t1 + 2]
        if gl:
            x = gl[-1]
            row.update(script_verdict=x['success'] == 'True', grasp_s=float(x['seconds'] or 0),
                       predictions=int(x['predictions'] or 0), prediction_ms=round(float(x['prediction_s'] or 0) * 1000))
        tr = [d for t, d in trials if t0 - 1 <= t <= t1]
        if tr:
            pauses = steps_pauses(tr[-1] / 'steps.csv')
            row.update(trial=tr[-1].name, chunk_pause_p50_ms=pct(pauses, 50), chunk_pause_p95_ms=pct(pauses, 95),
                       _pauses=pauses)
        row.update(telemetry(samples, t0, t1))
        row['device'], row['runtime'] = RUNTIME.get(r['policy'], ('iGPU', 'PyTorch XPU'))
        joined.append(row)

    cols = ['block', 'round', 'slot', 'spot', 'zone', 'brick', 'size', 'policy', 'turn', 'start', 'end', 'seconds', 'run',
            'operator', 'intervention', 'repeated', 'counted', 'held', 'success', 'script_verdict', 'grasp_s', 'predictions',
            'prediction_ms', 'trial', 'chunk_pause_p50_ms', 'chunk_pause_p95_ms', 'device', 'runtime', 'cpu_mean', 'gpu_mean',
            'gpu_max', 'npu_mean', 'soc_W_mean', 'energy_J', 'temp_max', 'mem_used_max_gb', 'gpu_by', 'cpu_by']
    with open(out / 'hil_runs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in joined:
            w.writerow([json.dumps(r.get(c)) if isinstance(r.get(c), dict) else r.get(c, '') for c in cols])

    policies = []
    for name in dict.fromkeys(r['policy'] for r in joined):
        rs = [r for r in joined if r['policy'] == name and r['counted']]
        if not rs:
            continue
        k, n = sum(r['success'] for r in rs), len(rs)
        zone = {z: (sum(r['success'] for r in rs if r['zone'] == z), sum(1 for r in rs if r['zone'] == z)) for z in ('inside', 'outside')}
        size = {s: (sum(r['success'] for r in rs if r['size'] == s), sum(1 for r in rs if r['size'] == s))
                for s in sorted({r['size'] for r in rs})}
        pauses = [p for r in rs for p in r.get('_pauses', [])]
        ver = [r for r in rs if r.get('script_verdict') is not None and not (r['intervention'] or '').strip()]
        cm = prf(sum(r['script_verdict'] and r['held'] for r in ver), sum((not r['script_verdict']) and r['held'] for r in ver),
                 sum(r['script_verdict'] and not r['held'] for r in ver), sum((not r['script_verdict']) and not r['held'] for r in ver))
        ivs = {}
        for r in rs:
            iv = (r['intervention'] or '').strip()
            if iv:
                ivs[iv] = ivs.get(iv, 0) + 1
        med = lambda key: pct([r.get(key) for r in rs], 50)
        policies.append({
            'policy': name, 'device': rs[0]['device'], 'runtime': rs[0]['runtime'], 'runs': n, 'successes': k,
            'success_rate': round(k / n, 3), 'ci95': wilson(k, n), 'held': sum(r['held'] for r in rs),
            'inside': zone['inside'], 'outside': zone['outside'], 'by_size': size, 'interventions': ivs,
            'seconds_per_run_median': med('seconds'), 'grasp_s_median': med('grasp_s'),
            'chunk_pause_p50_ms': pct(pauses, 50), 'chunk_pause_p95_ms': pct(pauses, 95),
            'prediction_ms_median': med('prediction_ms'), 'gpu_busy_mean': med('gpu_mean'), 'cpu_mean': med('cpu_mean'),
            'soc_W_mean': med('soc_W_mean'), 'energy_J_per_run_median': med('energy_J'),
            'mem_used_max_gb': max((r.get('mem_used_max_gb') or 0) for r in rs) or None,
            'script_verdict_vs_operator': cm})
    allver = [r for r in joined if r['counted'] and r.get('script_verdict') is not None and not (r['intervention'] or '').strip()]
    overall = prf(sum(r['script_verdict'] and r['held'] for r in allver), sum((not r['script_verdict']) and r['held'] for r in allver),
                  sum(r['script_verdict'] and not r['held'] for r in allver),
                  sum((not r['script_verdict']) and not r['held'] for r in allver))
    inspection = [{'model': m, **prf(tp, fn, fp, tn), 'unit': u, 'source': s} for m, tp, fn, fp, tn, u, s in INSPECTION]
    rep = {'date': a.date, 'made': datetime.now().isoformat(timespec='seconds'), 'comparison_log': str(comp),
           'runs_total': len(joined), 'runs_counted': sum(r['counted'] for r in joined), 'policies': policies,
           'script_verdict_vs_operator': overall, 'inspection': inspection,
           'rule': 'success = operator says held (lifted >= 2.5 cm, held until set down) and no intervention'}
    (out / 'hil_report.json').write_text(json.dumps(rep, indent=1))

    def fr(x):
        return f'{x[0]}/{x[1]}' if x[1] else '–'
    md = [f"# Hardware-in-the-loop comparison, {a.date}", '',
          f"{rep['runs_counted']} counted runs of {rep['runs_total']} ({comp.name}); {rep['rule']}.", '',
          '| policy | device, runtime | success | 95 % CI | inside zone | outside | interventions | s per run | '
          'chunk pause p50 / p95 ms | iGPU busy % | SoC W | J per run | RAM peak GB |', '|' + '---|' * 13]
    for q in policies:
        md.append(f"| {q['policy']} | {q['device']}, {q['runtime']} | {q['successes']}/{q['runs']} ({q['success_rate']:.0%}) | "
                  f"{q['ci95'][0]:.0%}–{q['ci95'][1]:.0%} | {fr(q['inside'])} | {fr(q['outside'])} | "
                  f"{sum(q['interventions'].values())} | {q['seconds_per_run_median']} | {q['chunk_pause_p50_ms']} / {q['chunk_pause_p95_ms']} | "
                  f"{q['gpu_busy_mean']} | {q['soc_W_mean']} | {q['energy_J_per_run_median']} | {q['mem_used_max_gb']} |")
    md += ['', '## The script\'s automatic verdict against the operator (runs without intervention)', '',
           '| policy | TP | FN | FP | TN | precision | recall | F1 |', '|---|---|---|---|---|---|---|---|']
    for q in policies + [{'policy': 'all', 'script_verdict_vs_operator': overall}]:
        c = q['script_verdict_vs_operator']
        md.append(f"| {q['policy']} | {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | {c['precision']} | {c['recall']} | {c['f1']} |")
    md += ['', '## Inspection models (offline, station crops)', '', '| model | TP | FN | FP | TN | precision | recall | F1 | unit | source |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for m in inspection:
        md.append(f"| {m['model']} | {m['tp']} | {m['fn']} | {m['fp']} | {m['tn']} | {m['precision']} | {m['recall']} | {m['f1']} | "
                  f"{m['unit']} | {m['source']} |")
    (out / 'hil_report.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
    print(f'\nwrote {out}/hil_runs.csv, hil_report.json, hil_report.md')


if __name__ == '__main__':
    main()
