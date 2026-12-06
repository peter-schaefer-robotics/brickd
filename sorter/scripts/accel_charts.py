#!/usr/bin/env python3
"""Slide charts for the accelerator story (PNG + SVG, light background):

1. latency_per_device: every model of the loop, p50 latency on CPU / Arc iGPU / NPU, the deployed device marked.
2. npu_offload: the detector next to the policy on the iGPU, placed on the NPU, the iGPU or the CPU (intel_bench
   contention rows): what each placement costs the detector and the policy.
3. utilization_cycle: CPU / iGPU / NPU busy % and SoC power over one demo cycle, from accel_monitor.py's log, with
   the arm's running phases and Gemma's generation marked.

    python accel_charts.py --bench bench.json [--bench-old 2026-12-06_0057/bench.json] \
        [--telemetry 2026-12-06.jsonl --window 10:52:00-10:56:00] --out charts/

Colours: device identity, fixed order CPU blue, iGPU orange, NPU aqua (dataviz reference palette, slots 1-3, validated
all-pairs); every bar and line is labelled directly, so colour never carries identity alone.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

DEV = {'CPU': '#257de0', 'GPU': '#f47230', 'NPU': '#00b894'}
WRONG = {}   # 'key:DEVICE:prec' -> why (from --wrong), e.g. 'grabplus:GPU:f16' -> 'max error 4.5 vs PyTorch'
STATUS = {}  # key -> text instead of 'deployed' for the marked row (from --status), e.g. 'grabplus_bf16=ready'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 11, 'axes.edgecolor': AXIS,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'savefig.dpi': 200})


def heading(fig, title, subtitle):
    """Title and subtitle in a fixed band above the axes (inches, so they never overlap the panels)."""
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - 1.05 / h, left=0.04, right=0.98)
    fig.text(0.04, 1 - 0.32 / h, title, ha='left', va='center', fontsize=14, fontweight='bold', color=INK)
    if subtitle:
        fig.text(0.04, 1 - 0.5 / h, subtitle, ha='left', va='top', fontsize=9.5, color=INK2, linespacing=1.5)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(out / f'{name}.{ext}', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', out / f'{name}.png')


def rows_from(bench, old):
    """[(model, [(label, device, ms, deployed, note)])] from accel_bench.py's bench.json, else intel_bench.py's."""
    panels = {}
    if bench:
        deployed = {m['key']: (m['device'], m.get('prec', 'f16')) for m in bench.get('mapping', [])}
        for r in bench.get('rows', []):
            key = r.get('key')
            if key in (None, 's4'):
                continue
            dev = 'GPU' if r.get('device', '').startswith('GPU') else r.get('device')
            if dev not in DEV:
                continue
            rt = r.get('runtime', 'OpenVINO')
            label = f"{dev if dev != 'GPU' else 'iGPU'} · {'PyTorch XPU' if rt == 'PyTorch' else 'OpenVINO'} {r.get('precision', '').replace(' autocast', '')}"
            if key.startswith('grabplus_'):              # GRAB+ IR variants (INT8 weights, bf16 export) go into its panel
                label += ', ' + r.get('variant', key.split('_', 1)[1])
                r = {**r, 'model': next(x['model'] for x in bench['rows'] if x.get('key') == 'grabplus')}
            d_dev, d_prec = deployed.get(key, (None, None))
            dep = rt == 'OpenVINO' and dev == d_dev and (dev == 'NPU' or r.get('precision') == d_prec)
            if dep and STATUS.get(key):                   # e.g. 'ready (checked, not yet on the arm)'
                dep = STATUS[key]
            wk = f"{key}:{dev}:{r.get('precision')}"
            if wk in WRONG:                                           # numerically wrong: shown, never deployed
                label += f'  (wrong: {WRONG[wk]})'
                dep = False
            if key in ('detector', 'classifier', 'patchcore') and dev == 'GPU' and r.get('precision') == 'f32':
                continue                                  # small models: one GPU row (f16) is enough for the slide
            panels.setdefault(r['model'], []).append((label, dev, r.get('p50_ms'), dep, r.get('error')))
        if bench.get('gemma'):
            g = bench['gemma']
            panels['Gemma 4 E4B planner'] = [(f"iGPU · llama.cpp Vulkan Q4_0: {g['gen_tok_s']:.0f} tok/s, prompt {g['prompt_tok_s']:.0f} tok/s",
                                              'GPU', g['p50_ms'], True, None)]
    elif old:
        pol = []
        for r in old.get('policy', []):
            dev = 'GPU' if r['device'].startswith('GPU') else r['device']
            rt = 'PyTorch XPU' if r['runtime'].startswith('PyTorch') and dev == 'GPU' else r['runtime'].split(' ')[0]
            prec = r['precision'].replace(' (reference)', '').replace(' autocast', '')
            pol.append((f"{dev if dev != 'GPU' else 'iGPU'} · {rt} {prec}", dev, r.get('median_ms'),
                        rt == 'OpenVINO' and dev == 'GPU' and prec == 'f16', r.get('error')))
        panels['SmolVLA s4 grasp policy (one 50-action chunk)'] = [p for p in pol if not p[0].startswith('CPU · PyTorch')]
        names = {'detector': 'YOLO11n-seg brick detector (640x640)', 'patchcore': 'PatchCore anomaly model (256x256)'}
        dep = {'detector': 'NPU', 'patchcore': 'GPU'}
        for r in old.get('models', []):
            panels.setdefault(names.get(r['model'], r['model']), []).append(
                (f"{r['device'] if r['device'] != 'GPU' else 'iGPU'} · OpenVINO", r['device'], r.get('median_ms'),
                 r['device'] == dep.get(r['model']), r.get('error')))
    return panels


def latency_chart(panels, out, subtitle):
    n = len(panels)
    heights = [max(len(v), 1) for v in panels.values()]
    fig, axes = plt.subplots(n, 1, figsize=(9.5, 1.6 + 0.46 * sum(heights) + 0.75 * n),
                             gridspec_kw={'height_ratios': heights, 'hspace': 0.9})
    axes = [axes] if n == 1 else axes
    rank = lambda b: (['CPU', 'GPU', 'NPU'].index(b[1]), '· PyTorch' not in b[0], 'f32' not in b[0], 'INT8' in b[0])
    for ax, (title, bars) in zip(axes, panels.items()):
        bars = sorted(bars, key=rank)
        ok = [b for b in bars if b[2] is not None]
        top = max([b[2] for b in ok], default=1)
        for i, (label, dev, ms, dep, err) in enumerate(bars):
            y = len(bars) - 1 - i
            if ms is None:
                why = 'cannot compile' + (' (Bucketize si64 output)' if err and 'Bucketize' in err else '')
                ax.text(0, y, f'  {label}: {why}', va='center', ha='left', color=INK2, fontsize=10)
                continue
            ax.barh(y, ms, height=0.62, color=DEV[dev], edgecolor='white', linewidth=2)
            txt = f'{ms:,.1f} ms' if ms < 100 else f'{ms:,.0f} ms'
            ax.text(ms + top * 0.012, y, f'{txt}   {label}' + (f'   ◀ {dep if isinstance(dep, str) else "deployed"}' if dep else ''),
                    va='center', ha='left',
                    color=INK, fontsize=10, fontweight='bold' if dep else 'normal')
        ax.set_xlim(0, top * 1.8)
        ax.set_ylim(-0.6, len(bars) - 0.4)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc='left', fontsize=12, fontweight='bold', color=INK, pad=6)
        ax.tick_params(axis='x', labelsize=9)
        ax.set_xlabel('ms per inference (p50)', fontsize=9)
    heading(fig, 'Latency per device on the Intel Core Ultra X9 388H (OpenVINO)', subtitle)
    save(fig, out, 'latency_per_device')


def offload_chart(old, out):
    rows = old.get('contention', [])
    if not rows:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'wspace': 0.7})
    order = ['NPU', 'GPU', 'CPU']
    rows = sorted(rows, key=lambda r: order.index(r['detector_on']))
    for ax, key, title, unit_top in ((a1, 'detector_median_ms', 'Brick detector (30 Hz)', None),
                                     (a2, 'median_ms', 'SmolVLA policy on the iGPU', None)):
        top = max(r[key] for r in rows)
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            d = r['detector_on']
            ax.barh(y, r[key], height=0.62, color=DEV[d], edgecolor='white', linewidth=2)
            ax.text(r[key] + top * 0.02, y, f"{r[key]:.1f} ms   detector on {'iGPU' if d == 'GPU' else d}",
                    va='center', fontsize=10, fontweight='bold' if d == 'NPU' else 'normal')
        ax.set_xlim(0, top * 2.0)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc='left', fontsize=12, fontweight='bold')
        ax.set_xlabel('ms per inference (median)', fontsize=9)
    heading(fig, 'Where the detector runs while the policy holds the iGPU',
            'Detector on the NPU: 4.6 ms, and the policy (OpenVINO f32 on the iGPU) keeps its speed. On the iGPU the two '
            'models take turns (detector 62 ms); on the CPU both lose.')
    fig.subplots_adjust(top=1 - 1.25 / fig.get_figheight(), bottom=0.16)
    save(fig, out, 'npu_offload')


def utilization_chart(path, window, out, title, subtitle=''):
    day = Path(path).stem
    t0, t1 = (datetime.strptime(f'{day} {w}', '%Y-%m-%d %H:%M:%S').timestamp() for w in window.split('-'))
    s = [json.loads(ln) for ln in open(path) if ln.strip()]
    s = [x for x in s if t0 <= x['t'] <= t1]
    if len(s) < 5:
        raise SystemExit(f'only {len(s)} samples in {window}')
    t = [x['t'] - t0 for x in s]
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True, gridspec_kw={'height_ratios': [3, 1.2], 'hspace': 0.18})

    def bands(a, key, val, color, alpha):
        start = None
        for i, x in enumerate(s + [{}]):
            on = x.get(key) == val if key != 'gemma' else bool(x.get('gemma'))
            if on and start is None:
                start = t[i]
            if not on and start is not None:
                a.axvspan(start, t[min(i, len(t) - 1)], color=color, alpha=alpha, linewidth=0)
                start = None
    for a in (ax, axp):
        bands(a, 'phase', 'running', '#cce3fd', 0.55)
        bands(a, 'gemma', True, '#ead9f5', 0.9)
    ends = []
    for key, dev, name in (('cpu', 'CPU', 'CPU'), ('gpu', 'GPU', 'iGPU compute'), ('npu', 'NPU', 'NPU')):
        v = [x.get(key) if x.get(key) is not None else float('nan') for x in s]
        ax.plot(t, v, color=DEV[dev], linewidth=2, label=name)
        ends.append([v[-1] if v[-1] == v[-1] else 0.0, name])
    ends.sort()                                            # direct labels at the line ends, nudged apart
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 8)
    for y, name in ends:
        ax.text(t[-1] + (t[-1] - t[0]) * 0.008, y, name, color=INK, fontsize=10, va='center')
    # name the long phases inside the plot
    def spans(pred):
        out, start = [], None
        for i, x in enumerate(s + [{}]):
            if pred(x) and start is None:
                start = i
            if not pred(x) and start is not None:
                out.append((t[start], t[min(i, len(t) - 1)]))
                start = None
        return out
    npu = [x['npu'] for x in s if x.get('npu') is not None]
    if npu:
        subtitle += (f'\nNPU {sum(npu) / len(npu):.1f} % busy on average: the brick detector (2 ms per frame) runs there, '
                     'so the iGPU stays free for the policy and Gemma.')
    for a0, a1 in spans(lambda x: bool(x.get('gemma'))):
        if a1 - a0 >= 0.12 * (t[-1] - t[0]):
            ax.text((a0 + a1) / 2, 96, 'Gemma generating', ha='center', va='top', fontsize=9.5, color=INK2)
    for a0, a1 in spans(lambda x: x.get('phase') == 'running' and not x.get('gemma')):
        if a1 - a0 >= 0.12 * (t[-1] - t[0]):
            ax.text((a0 + a1) / 2, 96, 'arm: SmolVLA grasps, IK carry', ha='center', va='top', fontsize=9.5, color=INK2)
    ax.set_ylim(0, 100)
    ax.set_ylabel('busy %')
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    p = [x.get('package_W') or float('nan') for x in s]
    axp.plot(t, p, color=INK2, linewidth=1.6)
    axp.set_ylabel('SoC W')
    axp.set_ylim(0, max(60, max(v for v in p if v == v) * 1.1))
    axp.grid(axis='y', color=GRID, linewidth=0.8)
    axp.set_xlabel('seconds')
    from matplotlib.patches import Patch
    handles = [plt.Line2D([], [], color=DEV[d], linewidth=2, label=n) for d, n in (('CPU', 'CPU'), ('GPU', 'iGPU compute'), ('NPU', 'NPU'))]
    handles += [Patch(color='#cce3fd', label='arm running a task'), Patch(color='#ead9f5', label='Gemma generating')]
    ax.legend(handles=handles, loc='lower left', ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0, 1.0))
    heading(fig, title, subtitle)
    fig.subplots_adjust(top=1 - 1.55 / fig.get_figheight(), left=0.07, right=0.9)
    save(fig, out, 'utilization_cycle')


def hil_charts(rep, out):
    """Two slide charts from hil_report.py: success per policy (with its 95 % interval, inside / outside the zone),
    and what each policy costs on the laptop (chunk pause, iGPU busy, energy per run)."""
    pols = [q for q in rep['policies'] if q['runs']]
    if not pols:
        return
    n = len(pols)
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.75 * n))
    for i, q in enumerate(pols):
        y = n - 1 - i
        r, (lo, hi) = q['success_rate'], q['ci95']
        ax.barh(y, r * 100, height=0.55, color=DEV['GPU'], edgecolor='white', linewidth=2)
        ax.plot([lo * 100, hi * 100], [y, y], color=INK, linewidth=1.4)
        for xx in (lo * 100, hi * 100):
            ax.plot([xx, xx], [y - 0.12, y + 0.12], color=INK, linewidth=1.4)
        ins, outs = q['inside'], q['outside']
        txt = (f"{q['successes']}/{q['runs']} ({r:.0%})   inside the zone {ins[0]}/{ins[1]}, outside {outs[0]}/{outs[1]}"
               + (f", {sum(q['interventions'].values())} interventions" if q['interventions'] else ''))
        ax.text(102, y, txt, va='center', fontsize=10)
        ax.text(-2, y, q['policy'], va='center', ha='right', fontsize=11, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('grasp success, % of counted runs (operator: held, no intervention); line = 95 % interval', fontsize=9)
    heading(fig, f"Hardware in the loop: grasp success on the real arm ({rep['runs_counted']} runs)",
            'Same bricks, same fixed spots, every policy on every spot in a balanced order; ' + rep['date'])
    fig.subplots_adjust(left=0.14, right=0.62)
    save(fig, out, 'hil_success')

    metrics = [('chunk_pause_p50_ms', 'arm waits between chunks, p50 ms', 'chunk_pause_p95_ms'),
               ('gpu_busy_mean', 'iGPU compute busy during a run, %', None),
               ('energy_J_per_run_median', 'SoC energy per run, J', None)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 1.5 + 0.55 * n), gridspec_kw={'wspace': 0.35})
    for ax, (key, title, p95) in zip(axes, metrics):
        vals = [q.get(key) for q in pols]
        top = max([v for v in vals if v is not None] + [1])
        for i, q in enumerate(pols):
            y, v = n - 1 - i, q.get(key)
            if v is None:
                ax.text(0, y, '  no data', va='center', fontsize=9, color=INK2)
                continue
            ax.barh(y, v, height=0.55, color=DEV['GPU'], edgecolor='white', linewidth=2)
            lab = f'{v:,.0f}' + (f'  (p95 {q[p95]:,.0f})' if p95 and q.get(p95) is not None else '')
            ax.text(v + top * 0.02, y, lab, va='center', fontsize=9.5)
        ax.set_xlim(0, top * 1.6)
        ax.set_yticks(range(n))
        ax.set_yticklabels([q['policy'] for q in pols][::-1], fontsize=10)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc='left', fontsize=11, fontweight='bold')
    heading(fig, 'What each policy costs on the laptop (all on the Arc iGPU)',
            'Per run, joined with accel_monitor.py: the pause includes the hand picture, pre-processing and inference.')
    fig.subplots_adjust(top=1 - 1.25 / fig.get_figheight(), left=0.08, right=0.98, bottom=0.15)
    save(fig, out, 'hil_cost')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bench', type=Path, help="accel_bench.py's bench.json")
    p.add_argument('--bench-old', type=Path, help="intel_bench.py's bench.json (s4, detector, PatchCore, contention)")
    p.add_argument('--telemetry', type=Path)
    p.add_argument('--window', help='HH:MM:SS-HH:MM:SS within the telemetry day')
    p.add_argument('--title', default='One demo cycle on the laptop: who works when')
    p.add_argument('--subtitle', default='Measured live by accel_monitor.py (DRM fdinfo, NPU sysfs, RAPL), 2 samples per second.')
    p.add_argument('--out', type=Path, default=Path('charts'))
    p.add_argument('--wrong', action='append', default=[], help="key:DEVICE:prec=why, a numerically wrong row (labelled, never 'deployed')")
    p.add_argument('--hil', type=Path, help="hil_report.py's hil_report.json: success and cost per policy")
    p.add_argument('--status', action='append', default=[], help="key=text shown instead of 'deployed', e.g. grabplus_bf16=ready")
    a = p.parse_args()
    WRONG.update(dict(w.split('=', 1) for w in a.wrong))
    STATUS.update(dict(x.split('=', 1) for x in a.status))
    bench = json.loads(a.bench.read_text()) if a.bench else None
    old = json.loads(a.bench_old.read_text()) if a.bench_old else None
    if bench or old:
        when = (bench or old)['host']['time']
        latency_chart(rows_from(bench, old), a.out,
                      f'Measured {when} on the robot laptop (HP OmniBook Ultra 14, Arc B390 iGPU, NPU 5), network time, fixed input.')
    if old:
        offload_chart(old, a.out)
    if a.hil:
        hil_charts(json.loads(a.hil.read_text()), a.out)
    if a.telemetry and a.window:
        utilization_chart(a.telemetry, a.window, a.out, a.title, a.subtitle)


if __name__ == '__main__':
    main()
