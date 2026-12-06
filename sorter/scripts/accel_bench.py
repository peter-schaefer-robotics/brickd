#!/usr/bin/env python3
"""Every model of the demo loop on every device of the Intel laptop (CPU, Arc iGPU, NPU) with OpenVINO: p50 / p95
latency, throughput, power per inference; then the device each one is deployed on, as the table the accelerator page
(accel_monitor.py) and the slides show.

    systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 ~/so101-vla-env/bin/python accel_bench.py \
        --out ~/so101-accel/bench/$(date +%m%d_%H%M) [--torch-xpu] [--gemma http://<robot-laptop-ip>:18790] [--throughput]

Needs the accelerators to itself: it refuses while another process holds the arm's serial port (the demo loop
running), unless --force. CPU-only rows: --devices CPU (safe next to a running loop when started with nice).

Models (defaults: where they live on the laptop; --only <key,...> picks some):
  grabplus    SmolVLA GRAB+ grasp/release, IR made by smolvla_ov_export.py      deployed GPU f16
  grabplus_int8w  the same with INT8 weights (ov_compress_weights.py)           experiment, GPU f16 only
  s4          SmolVLA s4 grasp/release, IR made by src/sorter/modal_export.py   deployed GPU f16 (that mode only)
  detector    YOLO11n-seg brick detector (overhead camera, 640x640)             deployed NPU
  classifier  YOLO11n-cls mark classifier (station crops, 224x224)              deployed NPU
  patchcore   PatchCore anomaly model v2 masked (station crops, 256x256)        deployed GPU
Rows per model: CPU f32, GPU f32, GPU f16, NPU (f16); a device that cannot compile a model gets a row with the reason.
--torch-xpu adds SmolVLA GRAB+ as the sort script ran it before the export (PyTorch XPU, bf16 autocast).
--gemma adds the planner: one fixed request to llama-server (Vulkan on the iGPU), prompt and generation tokens/s.
Latency is network time on a fixed input (pre/post-processing excluded); power is RAPL package (the SoC) per row.
"""
import argparse
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

HOME = Path.home()
MODELS = {  # key: (name, IR, deployed device, deployed precision, live field on the page, modes benchmarked)
    # GRAB+: deployed f32 -- its laptop-exported IR is wrong in GPU f16 (max error 4.46, 2026-12-06 11:13 window)
    'grabplus': ('SmolVLA GRAB+ grasp/release', '~/so101-models/grabplus10k_ov/openvino_gpu_f16_wrong/model.xml', 'GPU', 'f32',
                 'policy', None),
    'grabplus_int8w': ('SmolVLA GRAB+ grasp/release, INT8 weights', '~/so101-models/grabplus10k_ov_int8w/openvino_untested/model.xml',
                       None, None, '', ('GPU:f16',)),
    's4': ('SmolVLA s4 grasp/release', '~/so101-models/peter_smolvla_sim_grasp_release_v4/openvino/model.xml', 'GPU', 'f16', '',
           ('GPU:f16',)),
    'detector': ('YOLO11n-seg brick detector', '~/.cache/so101-yoloe/brick-seg-real/best_openvino_model/best.xml', 'NPU', 'f16',
                 'detector', None),
    'classifier': ('YOLO11n-cls mark classifier', '~/so101-models/station_inspection_v2_masked/cls/best_openvino_model/best.xml',
                   'NPU', 'f16', '', None),
    'patchcore': ('PatchCore anomaly (v2 masked)', '~/so101-models/station_inspection_v2_masked/patchcore/model.xml', 'GPU', 'f16',
                  '', None),
}
MODES = ('CPU:f32', 'GPU:f32', 'GPU:f16', 'NPU:f16')


class Power:
    """RAPL package-0 energy sampled in a thread; mean W since a mark."""
    def __init__(self):
        self.path = None
        for d in sorted(Path('/sys/class/powercap').glob('intel-rapl:*')):
            if (d / 'name').exists() and (d / 'name').read_text().strip() == 'package-0':
                try:
                    int((d / 'energy_uj').read_text())
                    self.path = d / 'energy_uj'
                except (OSError, ValueError):
                    pass
                break
        self.samples, self.stop = [], threading.Event()
        if self.path:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop.is_set():
            self.samples.append((time.monotonic(), int(self.path.read_text())))
            time.sleep(0.2)

    def mean_w(self, t0):
        s = [x for x in self.samples if x[0] >= t0]
        if len(s) < 2 or s[-1][1] < s[0][1]:
            return None
        return round((s[-1][1] - s[0][1]) / 1e6 / (s[-1][0] - s[0][0]), 2)


def static_model(core, path):
    m = core.read_model(str(path))
    if any(p.get_partial_shape().is_dynamic for p in m.inputs):   # batch 1 (the NPU needs static shapes)
        m.reshape({p.get_any_name(): [d.get_length() if d.is_static else 1 for d in p.get_partial_shape()] for p in m.inputs})
    return m


def feed_for(compiled):
    rng, feed = np.random.default_rng(0), {}
    for port in compiled.inputs:
        shape = [d.get_length() for d in port.get_partial_shape()]
        dt = port.get_element_type().to_dtype()
        feed[port] = rng.random(shape, dtype=np.float32).astype(dt) if np.issubdtype(dt, np.floating) else np.ones(shape, dt)
    return feed


def timed(fn, budget_s, max_runs, warmup):
    for _ in range(warmup):
        fn()
    ms, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < budget_s and len(ms) < max_runs:
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1000)
    return ms


def stats(ms):
    return {'runs': len(ms), 'p50_ms': round(float(np.percentile(ms, 50)), 2), 'p95_ms': round(float(np.percentile(ms, 95)), 2),
            'mean_ms': round(float(np.mean(ms)), 2)}


def bench_ir(core, key, path, mode, a, power):
    device, prec = mode.split(':')
    row = {'key': key, 'model': MODELS[key][0], 'runtime': 'OpenVINO', 'device': device, 'precision': prec}
    try:
        cfg = {'PERFORMANCE_HINT': 'LATENCY', 'CACHE_DIR': str(Path(a.cache).expanduser())}
        if device != 'NPU':
            cfg['INFERENCE_PRECISION_HINT'] = prec
        t = time.perf_counter()
        compiled = core.compile_model(static_model(core, path), device, cfg)
        row['compile_s'] = round(time.perf_counter() - t, 2)
        req, feed = compiled.create_infer_request(), feed_for(compiled)
        row['input'] = ' + '.join('x'.join(map(str, v.shape)) for v in feed.values())[:60]
        heavy = key.startswith(('grabplus', 's4'))
        t0 = time.monotonic()
        ms = timed(lambda: req.infer(feed), a.budget_s * (2 if heavy else 1), 60 if heavy else 2000, 2 if heavy else 10)
        row.update(stats(ms))
        w = power.mean_w(t0)
        if w:
            row.update(package_W=w, mJ_per_inference=round(w * row['p50_ms'], 1))
        if a.throughput and not heavy:
            tp = core.compile_model(static_model(core, path), device, {'PERFORMANCE_HINT': 'THROUGHPUT',
                                                                      'CACHE_DIR': str(Path(a.cache).expanduser())})
            import openvino as ov
            q = ov.AsyncInferQueue(tp)
            f2 = feed_for(tp)
            n, t = 0, time.perf_counter()
            while time.perf_counter() - t < a.budget_s / 2:
                q.start_async(f2)
                n += 1
            q.wait_all()
            row['throughput_fps'] = round(n / (time.perf_counter() - t), 1)
            row['nireq'] = len(q)
    except Exception as exc:
        row['error'] = ' '.join(str(exc).split())[-240:]
    return row


def bench_torch_xpu(ckpt, a, power):
    """SmolVLA as the sort script ran it before: PyTorch on the XPU with bf16 autocast, the same sampler graph."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import torch
    from smolvla_ov_export import examples, load, sampler
    row = {'key': 'grabplus', 'model': MODELS['grabplus'][0], 'runtime': 'PyTorch', 'device': 'GPU (XPU)', 'precision': 'bf16 autocast'}
    try:
        cfg, policy, pre = load(Path(ckpt).expanduser(), os.cpu_count() or 4)
        xs, _ = examples(cfg, pre, 1, [], 'grasp the brick below the gripper')
        w, _ = sampler(cfg, policy)
        w.to('xpu')
        x = [v.to('xpu') for v in xs[0]]

        def run():
            with torch.inference_mode(), torch.autocast('xpu', dtype=torch.bfloat16):
                w(*x)
            torch.xpu.synchronize()
        t0 = time.monotonic()
        row.update(stats(timed(run, a.budget_s * 2, 60, 3)))
        pw = power.mean_w(t0)
        if pw:
            row.update(package_W=pw, mJ_per_inference=round(pw * row['p50_ms'], 1))
        w.to('cpu')
        del w, policy
        torch.xpu.empty_cache()
    except Exception as exc:
        row['error'] = ' '.join(str(exc).split())[-240:]
    return row


def bench_gemma(url, n_predict=96, reps=3):
    """One fixed planning-sized request, repeated: llama.cpp's own timings (prompt and generation tokens/s)."""
    prompt = ('You are the planner of a robot arm that sorts toy bricks into plates. The table: B1 red 2x2 brick at '
              '(24, 3) cm, B2 blue 2x4 brick at (27, -5) cm, B3 green 2x2 brick at (22, 8) cm; plates G1 green, '
              'G2 cyan, G3 pink. Rules: green to green, blue to cyan, the rest to pink. List the pick and place '
              'commands, one per line, then explain the order in two sentences.\n') * 4
    rows = []
    for i in range(reps):
        body = json.dumps({'prompt': prompt + f'(run {i})', 'n_predict': n_predict, 'temperature': 0.2,
                           'cache_prompt': False}).encode()
        req = urllib.request.Request(f'{url}/completion', body, {'Content-Type': 'application/json'})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        tm = d.get('timings', {})
        rows.append({'wall_ms': round((time.perf_counter() - t) * 1000), 'prompt_n': tm.get('prompt_n'),
                     'prompt_tok_s': round(tm.get('prompt_per_second', 0), 1), 'gen_n': tm.get('predicted_n'),
                     'gen_tok_s': round(tm.get('predicted_per_second', 0), 1)})
    return {'key': 'gemma', 'model': 'Gemma 4 E4B planner (Q4_0 GGUF)', 'runtime': 'llama.cpp Vulkan', 'device': 'GPU',
            'precision': 'Q4_0 weights', 'runs': rows,
            'prompt_tok_s': float(np.median([r['prompt_tok_s'] for r in rows])),
            'gen_tok_s': float(np.median([r['gen_tok_s'] for r in rows])),
            'p50_ms': float(np.median([r['wall_ms'] for r in rows]))}


def arm_busy():
    try:
        out = subprocess.run('fuser /dev/ttyACM* 2>&1', shell=True, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ''
    return out.strip() if any(ch.isdigit() for ch in out.split(':', 1)[-1]) else ''


def mapping(rows, gemma_row=None):
    """The deployed device of every model with its numbers from this run, and the speed-up over its CPU row."""
    out = []
    for key, (name, _, dev, prec, live, _modes) in MODELS.items():
        if dev is None:                                    # an experiment, not deployed
            continue
        mine = [r for r in rows if r['key'] == key and 'p50_ms' in r]
        dep = next((r for r in mine if r['runtime'] == 'OpenVINO' and r['device'] == dev and (dev == 'NPU' or r['precision'] == prec)), None)
        cpu = next((r for r in mine if r['device'] == 'CPU'), None)
        if not dep:
            continue
        m = {'key': key, 'model': name, 'device': dev, 'prec': prec, 'precision': f'OpenVINO {"FP16" if prec == "f16" else prec.upper()}',
             'p50_ms': dep['p50_ms'], 'p95_ms': dep['p95_ms'], 'live': live}
        if cpu:
            m['speedup'] = f'{cpu["p50_ms"] / dep["p50_ms"]:.0f}x' if cpu['p50_ms'] / dep['p50_ms'] >= 2 else f'{cpu["p50_ms"] / dep["p50_ms"]:.1f}x'
            m['cpu_p50_ms'] = cpu['p50_ms']
        torch_row = next((r for r in mine if r['runtime'] == 'PyTorch'), None)
        if torch_row:
            m['before'] = f'PyTorch XPU bf16 {torch_row["p50_ms"]:.0f} ms'
        out.append(m)
    if gemma_row:
        out.append({'key': 'gemma', 'model': gemma_row['model'], 'device': 'GPU', 'precision': 'llama.cpp Vulkan, Q4_0',
                    'p50_ms': gemma_row['p50_ms'], 'p95_ms': None, 'live': 'gemma',
                    'speedup': f'{gemma_row["gen_tok_s"]:.0f} tok/s'})
    out.append({'key': 'parakeet', 'model': 'Parakeet TDT 0.6B v3 speech', 'device': 'CPU', 'precision': 'ONNX', 'live': ''})
    return out


def markdown(res):
    cols = ['model', 'runtime', 'device', 'precision', 'p50_ms', 'p95_ms', 'mean_ms', 'runs', 'throughput_fps',
            'package_W', 'mJ_per_inference', 'compile_s', 'error']
    lines = [f"# Accelerator bench {res['host']['time']}", '', ' | '.join(f'{k}: {v}' for k, v in res['host'].items() if k != 'time'), '',
             '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in res['rows']:
        lines.append('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |')
    if res.get('gemma'):
        g = res['gemma']
        lines += ['', f"Gemma (llama.cpp Vulkan, iGPU): prompt {g['prompt_tok_s']} tok/s, generation {g['gen_tok_s']} tok/s, "
                      f"{g['p50_ms']:.0f} ms per request ({g['runs'][0]['prompt_n']} prompt + {g['runs'][0]['gen_n']} generated tokens)"]
    lines += ['', '## Deployed', '', '| model | device | precision | p50 ms | p95 ms | vs CPU | before |', '|---|---|---|---|---|---|---|']
    for m in res['mapping']:
        lines.append(f"| {m['model']} | {m['device']} | {m['precision']} | {m.get('p50_ms', '')} | {m.get('p95_ms', '')} | "
                     f"{m.get('speedup', '')} | {m.get('before', '')} |")
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--only', help='model keys, comma-separated')
    p.add_argument('--devices', default='CPU,GPU,NPU')
    p.add_argument('--budget-s', type=float, default=8.0, help='seconds of timing per row (SmolVLA rows: twice that)')
    p.add_argument('--throughput', action='store_true', help='also THROUGHPUT hint with an async queue (small models)')
    p.add_argument('--torch-xpu', nargs='?', const='~/so101-models/grabplus_latest', help='SmolVLA PyTorch XPU bf16 row')
    p.add_argument('--gemma', help='llama-server URL: one fixed request x3 (needs the planner idle)')
    p.add_argument('--ir', action='append', default=[], help='override a path: key=/path/model.xml')
    p.add_argument('--cache', default='~/so101-accel/ov_cache')
    p.add_argument('--force', action='store_true', help='run GPU/NPU rows although the arm port is held')
    a = p.parse_args()
    devices = a.devices.split(',')
    if set(devices) - {'CPU'} and not a.force:
        busy = arm_busy()
        if busy:
            raise SystemExit(f'the arm port is held ({busy}): the demo loop runs. Use --devices CPU, or stop it, or --force.')
    import openvino as ov
    core = ov.Core()
    paths = {k: os.path.expanduser(v[1]) for k, v in MODELS.items()}
    paths.update(dict(s.split('=', 1) for s in a.ir))
    keys = a.only.split(',') if a.only else list(MODELS)
    a.out.expanduser().mkdir(parents=True, exist_ok=True)
    power = Power()
    res = {'host': {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'cpu': core.get_property('CPU', 'FULL_DEVICE_NAME'),
                    'gpu': core.get_property('GPU', 'FULL_DEVICE_NAME') if 'GPU' in core.available_devices else None,
                    'npu': core.get_property('NPU', 'FULL_DEVICE_NAME') if 'NPU' in core.available_devices else None,
                    'openvino': ov.__version__, 'devices': core.available_devices,
                    'ac': [Path(x).read_text().strip() for x in Path('/sys/class/power_supply').glob('A*/online')]},
           'rows': [], 'paths': {k: paths[k] for k in keys}}
    print(res['host'], flush=True)

    def save():
        res['mapping'] = mapping(res['rows'], res.get('gemma'))
        res['note'] = (f"Measured {res['host']['time']} on this laptop, OpenVINO {res['host']['openvino']}: network time on a "
                       'fixed input, p50/p95 over repeated runs; vs CPU = the same model on the CPU (OpenVINO f32).')
        out = a.out.expanduser()
        (out / 'bench.json').write_text(json.dumps(res, indent=1))
        (out / 'bench.md').write_text(markdown(res))
    for key in keys:
        if not Path(paths[key]).exists():
            res['rows'].append({'key': key, 'model': MODELS[key][0], 'error': f'no IR at {paths[key]}'})
            continue
        for mode in MODES:
            if mode.split(':')[0] not in devices:
                continue
            if MODELS[key][5] and mode not in MODELS[key][5]:   # s4, INT8 variant: only the modes listed
                continue
            row = bench_ir(core, key, paths[key], mode, a, power)
            res['rows'].append(row)
            print(row, flush=True)
            save()
    if a.torch_xpu and 'GPU' in devices:
        row = bench_torch_xpu(a.torch_xpu, a, power)
        res['rows'].append(row)
        print(row, flush=True)
    if a.gemma:
        try:
            res['gemma'] = bench_gemma(a.gemma)
            print(res['gemma'], flush=True)
        except Exception as exc:
            res['gemma_error'] = repr(exc)
    save()
    power.stop.set()
    print((a.out.expanduser() / 'bench.md').read_text())


if __name__ == '__main__':
    main()
