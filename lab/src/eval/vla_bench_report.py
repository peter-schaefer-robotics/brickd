"""Generate learning curves, side-by-side results table, and synced comparison videos.

Reads outputs produced by ``scripts/run_vla_bench.sh`` under ``<bench_root>``:
  - runs/<model>/train_meta.json
  - runs/<model>/eval_<ckpt>.json
  - runs/<model>/offline_<ckpt>.json
  - runs/<model>/inference.json
  - runs/<model>/videos_<ckpt>/*.mp4
  - reports/oracle_bench.json (optional reference line)
  - reports/nat_tokenizer_gate.json (optional)

    python -m src.eval.vla_bench_report --bench-root /path/to/vla_bench
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _pct(v: float | None) -> str:
    return '-' if v is None else f'{v * 100.0:.1f}%'


def _num(v: float | None, fmt: str = '.1f') -> str:
    return '-' if v is None else format(v, fmt)


def collect_records(bench_root: Path, models: list[str] | None = None) -> tuple[list[dict], dict | None, dict | None]:
    """Load all checkpoint evaluation, offline, and inference records under bench_root."""
    runs_dir = bench_root / 'runs'
    if models is None:
        models = sorted(p.name for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.is_dir() else []

    records: list[dict] = []
    for model in models:
        mdir = runs_dir / model
        if not mdir.is_dir():
            continue
        meta_file = mdir / 'train_meta.json'
        meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {'checkpoints': []}
        inf_file = mdir / 'inference.json'
        inf = json.loads(inf_file.read_text()) if inf_file.is_file() else {}

        ckpts = meta.get('checkpoints', [])
        if not ckpts:
            # Fallback: discover eval_*.json files directly.
            for ef in sorted(mdir.glob('eval_*.json')):
                name = ef.stem.removeprefix('eval_')
                ckpts.append({'name': name, 'gpu_minutes': 0.0, 'step': None, 'stage': 1})

        for ck in ckpts:
            name = ck['name']
            ef = mdir / f'eval_{name}.json'
            if not ef.is_file():
                continue
            ev = json.loads(ef.read_text())
            if ev.get('skipped'):  # closed-loop eval intentionally skipped (placeholder)
                continue
            of = mdir / f'offline_{name}.json'
            off = json.loads(of.read_text()) if of.is_file() else {}
            records.append({
                'model': model,
                'ckpt': name,
                'gpu_minutes': float(ck.get('gpu_minutes', ck.get('budget_min', 0.0))),
                'step': ck.get('step'),
                'stage': ck.get('stage', 1),
                'eval': ev,
                'offline': off,
                'inference': inf,
                'video_dir': mdir / f'videos_{name}',
            })

    oracle_file = bench_root / 'reports' / 'oracle_bench.json'
    oracle = json.loads(oracle_file.read_text()) if oracle_file.is_file() else None
    nat_gate_file = bench_root / 'reports' / 'nat_tokenizer_gate.json'
    nat_gate = json.loads(nat_gate_file.read_text()) if nat_gate_file.is_file() else None
    return records, oracle, nat_gate


def render_markdown(records: list[dict], oracle: dict | None = None, nat_gate: dict | None = None) -> str:
    """Render side-by-side benchmark summary tables in GitHub-flavored Markdown."""
    lines = ['# 3-Way VLA Benchmark Report (SmolVLA vs NAT VLA vs Evo-1)', '']

    if nat_gate is not None:
        status = 'PASS' if nat_gate.get('passed') else 'FAIL'
        lines += [
            '## Pre-Training NAT Tokenizer Reconstruction Gate',
            f"- **Status:** {status} | **FK TCP Mean:** {_num(nat_gate.get('tcp_mean_mm'))} mm "
            f"(p95 {_num(nat_gate.get('tcp_p95_mm'))} mm) | **Arm MAE:** {_num(nat_gate.get('mean_deg'))}° | "
            f"**Gripper MAE:** {_num(nat_gate.get('gripper_deg'))}°",
            '',
        ]

    lines += [
        '## Closed-Loop & Offline Progression vs GPU-Minutes',
        '',
        '| Model | Ckpt | GPU min | Step | Success | Grasp+Lift | Approach | Min Dist (mm) | Wrong Obj | Collision | Time (s) | Offl. MAE (°) | Offl. TCP (mm) | p50 / p95 (ms) | Peak VRAM (MB) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]

    if oracle is not None:
        lines.append(
            f"| **classical_ik (oracle)** | - | 0.0 | - | {_pct(oracle.get('success_rate'))} | "
            f"{_pct(oracle.get('grasp_lift_rate'))} | {_pct(oracle.get('approach_rate'))} | "
            f"{_num(oracle.get('min_tcp_to_target_mean_mm'))} | {_pct(oracle.get('wrong_object_rate'))} | "
            f"{_pct(oracle.get('collision_rate'))} | {_num(oracle.get('median_time_to_success_s'), '.2f')} | - | - | - | - |"
        )

    for rec in sorted(records, key=lambda r: (r['model'], r['gpu_minutes'])):
        ev = rec['eval']
        off = rec['offline']
        inf = rec['inference']
        p50 = inf.get('latency_p50_ms', ev.get('latency_p50_ms'))
        p95 = inf.get('latency_p95_ms', ev.get('latency_p95_ms'))
        vram = inf.get('peak_vram_mb', ev.get('peak_vram_mb'))
        lat_str = f'{_num(p50)} / {_num(p95)}' if p50 is not None else '-'
        lines.append(
            f"| {rec['model']} | {rec['ckpt']} | {rec['gpu_minutes']:.1f} | {rec['step'] or '-'} | "
            f"{_pct(ev.get('success_rate'))} | {_pct(ev.get('grasp_lift_rate'))} | {_pct(ev.get('approach_rate'))} | "
            f"{_num(ev.get('min_tcp_to_target_mean_mm'))} | {_pct(ev.get('wrong_object_rate'))} | "
            f"{_pct(ev.get('collision_rate'))} | {_num(ev.get('median_time_to_success_s'), '.2f')} | "
            f"{_num(off.get('mean_deg'))} | {_num(off.get('tcp_mean_mm'))} | {lat_str} | {_num(vram, '.0f')} |"
        )

    lines += [
        '',
        '## Scenario Breakdown (Latest Checkpoint per Model)',
        '',
        '| Model | Ckpt | Single | Counterfactual | Swap Pairs | Stack |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    latest_by_model: dict[str, dict] = {}
    for rec in sorted(records, key=lambda r: r['gpu_minutes']):
        latest_by_model[rec['model']] = rec
    for model, rec in sorted(latest_by_model.items()):
        ev = rec['eval']
        sc = ev.get('by_scenario', {})
        pairs = f"{ev.get('pairs_success', 0)}/{ev.get('pairs_total', 0)}"
        lines.append(
            f"| {model} | {rec['ckpt']} | "
            f"{_pct(sc.get('single', {}).get('success_rate'))} | "
            f"{_pct(sc.get('counterfactual', {}).get('success_rate'))} | {pairs} | "
            f"{_pct(sc.get('stack', {}).get('success_rate'))} |"
        )
    lines.append('')
    return '\n'.join(lines)


def plot_learning_curves(records: list[dict], output_png: Path, oracle: dict | None = None) -> None:
    """Plot 6 key metrics vs GPU-minutes across all benchmarked models."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = sorted({r['model'] for r in records})
    colors = {'smolvla': '#2563eb', 'nat_vla': '#16a34a', 'evo1': '#ea580c'}
    panels = [
        ('Success Rate (%)', lambda r: (r['eval'].get('success_rate') or 0.0) * 100.0, 'success_rate', 100.0),
        ('Grasp + Lift Rate (%)', lambda r: (r['eval'].get('grasp_lift_rate') or 0.0) * 100.0, 'grasp_lift_rate', 100.0),
        ('Target Approach Rate (%)', lambda r: (r['eval'].get('approach_rate') or 0.0) * 100.0, 'approach_rate', 100.0),
        ('Min Gripper-to-Target Dist (mm)', lambda r: r['eval'].get('min_tcp_to_target_mean_mm'), 'min_tcp_to_target_mean_mm', 1.0),
        ('Offline Held-Out FK TCP Error (mm)', lambda r: r['offline'].get('tcp_mean_mm'), None, 1.0),
        ('Wrong-Obj + Collision Rate (%)', lambda r: ((r['eval'].get('wrong_object_rate') or 0.0) + (r['eval'].get('collision_rate') or 0.0)) * 100.0, None, 100.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=150)
    for ax, (title, getter, oracle_key, scale) in zip(axes.ravel(), panels):
        for model in models:
            pts = sorted([r for r in records if r['model'] == model], key=lambda x: x['gpu_minutes'])
            xs = [p['gpu_minutes'] for p in pts if getter(p) is not None]
            ys = [getter(p) for p in pts if getter(p) is not None]
            if xs:
                ax.plot(xs, ys, marker='o', linewidth=2.0, label=model, color=colors.get(model))
        if oracle is not None and oracle_key and oracle.get(oracle_key) is not None:
            ax.axhline(oracle[oracle_key] * scale, linestyle='--', color='#6b7280', linewidth=1.2, label='oracle')
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('GPU-minutes (L4)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle('VLA Benchmark Learning Curves vs GPU-Minutes', fontsize=13, fontweight='bold')
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)


def stitch_comparison_videos(records: list[dict], out_dir: Path) -> list[str]:
    """Horizontally stitch videos of identical seeds from each model's latest checkpoint."""
    import cv2

    latest: dict[str, Path] = {}
    for rec in sorted(records, key=lambda r: r['gpu_minutes']):
        vdir = rec.get('video_dir')
        if vdir and Path(vdir).is_dir():
            latest[rec['model']] = Path(vdir)

    if len(latest) < 2:
        return []

    models = sorted(latest)
    common_files = sorted(set.intersection(*(set(p.name for p in latest[m].glob('*.mp4')) for m in models)))
    if not common_files:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fname in common_files:
        caps = [cv2.VideoCapture(str(latest[m] / fname)) for m in models]
        try:
            fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
            w = int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w <= 0 or h <= 0:
                continue
            dst = out_dir / fname
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w * len(models), h))
            last_frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in models]
            while True:
                reads = [c.read() for c in caps]
                if not any(ok for ok, _ in reads):
                    break
                tiles = []
                for idx, (ok, frame) in enumerate(reads):
                    if ok and frame is not None:
                        last_frames[idx] = frame
                    tiles.append(last_frames[idx])
                writer.write(np.concatenate(tiles, axis=1))
            writer.release()
            written.append(str(dst))
        finally:
            for c in caps:
                c.release()
    return written


def generate_report(bench_root: str | Path, models: list[str] | None = None, *, skip_videos: bool = False) -> dict:
    root = Path(bench_root)
    reports_dir = root / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)

    records, oracle, nat_gate = collect_records(root, models)
    md = render_markdown(records, oracle=oracle, nat_gate=nat_gate)
    md_path = reports_dir / 'report.md'
    md_path.write_text(md)

    png_path = reports_dir / 'learning_curves.png'
    if records:
        plot_learning_curves(records, png_path, oracle=oracle)

    videos = [] if skip_videos else stitch_comparison_videos(records, reports_dir / 'comparison_videos')
    return {
        'report_md': str(md_path),
        'learning_curves_png': str(png_path) if records else None,
        'comparison_videos': videos,
        'records': len(records),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bench-root', required=True)
    p.add_argument('--models', nargs='+')
    p.add_argument('--skip-videos', action='store_true')
    a = p.parse_args()
    out = generate_report(a.bench_root, a.models, skip_videos=a.skip_videos)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
