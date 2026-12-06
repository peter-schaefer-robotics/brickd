"""Latency, power and temperature of the demo's models on the Core Ultra laptop (CPU / iGPU / NPU), one table.

Run on the Intel laptop, arm idle, Studio and other GPU users stopped, ON MAINS POWER:

    systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 ~/so101-vla-env/bin/python intel_bench.py \
        --policy-ir ~/so101-models/peter_smolvla_sim_grasp_release_v4/openvino/model.xml \
        --policy-ckpt ~/so101-models/peter_smolvla_sim_grasp_release_v4 \
        --ir detector=/tmp/brickseg_test/best_openvino_model/best.xml \
        --ir patchcore=$HOME/so101-ovbench/patchcore/model.xml \
        --out ~/so101-bench/$(date +%H%M)

What it measures:
1. Idle power/temperature for --idle-s seconds (the baseline every row is compared with).
2. The s4 SmolVLA grasp policy as it runs today: PyTorch XPU bf16 autocast (and PyTorch CPU f32 = the reference).
3. The same policy as an OpenVINO IR on CPU f32, GPU f32, GPU f16, NPU: parity against PyTorch CPU f32 and
   against OpenVINO CPU f32 (max abs error on normalised actions; GPU f16 is known to be wrong for the SmolVLA
   prefix on Panther Lake, openvino issue 40374, so it is reported but never recommended), then latency.
4. Every --ir model (detector, PatchCore, classifier ...) on CPU, GPU, NPU.
5. Contention: policy on the iGPU while the detector loops on the NPU vs on the iGPU (does offloading help?).

Power: RAPL package/psys energy if readable (root: `sudo chmod o+r /sys/class/powercap/intel-rapl:*/energy_uj`
for the session, or run with sudo), otherwise the battery's discharge power (whole laptop, only while unplugged),
otherwise none. Temperature: coretemp package sensor. Each row: mean W during the row and mJ per inference.
Writes bench.json and bench.md to --out. Nothing touches the arm or the cameras.
"""
import argparse
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np

PROMPT = 'grasp the brick below the gripper'


# ---------------------------------------------------------------- power and temperature
def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _hwmon(name):
    for h in Path('/sys/class/hwmon').glob('hwmon*'):
        if _read(h / 'name') == name:
            return h
    return None


class Sensors:
    """Samples power (W) and package temperature (C) at ~10 Hz in a thread; mark()/since() give per-row means."""

    def __init__(self):
        self.rapl = {}
        for d in sorted(Path('/sys/class/powercap').glob('intel-rapl:*')):
            name = _read(d / 'name')
            if name in ('package-0', 'psys') and _read(d / 'energy_uj') is not None and name not in self.rapl:
                self.rapl[name] = d / 'energy_uj'
        bat = _hwmon('BAT0')
        status = _read('/sys/class/power_supply/BAT0/status') or ''
        self.battery = bat / 'power1_input' if bat and not self.rapl and status.lower() == 'discharging' else None
        core = _hwmon('coretemp')
        self.temp = core / 'temp1_input' if core and (core / 'temp1_input').exists() else None
        self.source = ('RAPL ' + '+'.join(self.rapl)) if self.rapl else ('battery discharge (whole laptop)' if self.battery else 'none')
        self.samples = []  # (t, {name: W}, temp_C)
        self._stop = threading.Event()
        self._last = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _energy(self):
        return {k: int(_read(p)) for k, p in self.rapl.items()}

    def _loop(self):
        while not self._stop.is_set():
            t = time.monotonic()
            watts = {}
            if self.rapl:
                e = self._energy()
                if self._last:
                    dt = t - self._last[0]
                    watts = {k: (e[k] - self._last[1][k]) / 1e6 / dt for k in e if e[k] >= self._last[1][k]}
                self._last = (t, e)
            elif self.battery:
                watts = {'battery': int(_read(self.battery) or 0) / 1e6}
            temp = int(_read(self.temp)) / 1000 if self.temp else None
            self.samples.append((t, watts, temp))
            time.sleep(0.1)

    def mark(self):
        return time.monotonic()

    def since(self, t0):
        rows = [s for s in self.samples if s[0] >= t0]
        out = {}
        for key in {k for _, w, _ in rows for k in w}:
            vals = [w[key] for _, w, _ in rows if key in w]
            out[f'{key}_W'] = round(float(np.mean(vals)), 2) if vals else None
        temps = [x for _, _, x in rows if x is not None]
        if temps:
            out['temp_C_max'] = round(max(temps), 1)
        return out

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------- timing helpers
def timed(fn, budget_s, max_runs, warmup=3):
    for _ in range(warmup):
        fn()
    ms, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < budget_s and len(ms) < max_runs:
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1000)
    return ms


def summary(ms, power, n_key='runs'):
    out = {n_key: len(ms), 'median_ms': round(float(np.median(ms)), 2), 'p90_ms': round(float(np.percentile(ms, 90)), 2)}
    out.update(power)
    main = power.get('package-0_W') or power.get('psys_W') or power.get('battery_W')
    if main:
        out['mJ_per_inference'] = round(main * out['median_ms'], 1)  # W x ms = mJ
    return out


# ---------------------------------------------------------------- the policy
def policy_examples(ckpt, n, frame=None, frames=()):
    """n inputs for the s4 sampler, built with the checkpoint's own preprocessor (tokens padded to its fixed length);
    images random or one real wrist frame (--frame), state random, flow noise random but fixed."""
    import torch
    import torch.nn.functional as F
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    cfg.device = 'cpu'
    policy = SmolVLAPolicy.from_pretrained(str(ckpt), config=cfg).to('cpu').float().eval()
    pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(ckpt),
                                      preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    keys, length, g = list(cfg.image_features), int(cfg.tokenizer_max_length), torch.Generator().manual_seed(0)
    import cv2
    c, h, w = cfg.image_features[keys[0]].shape
    frames = ([frame] if frame else []) + list(frames)
    real = [torch.from_numpy(cv2.cvtColor(cv2.resize(cv2.imread(str(f)), (w, h), interpolation=cv2.INTER_AREA),
                                          cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255 for f in frames]
    examples = []
    for i in range(n):
        b = {k: (real[i] if i < len(real) else torch.rand(*ft.shape, generator=g)) for k, ft in cfg.image_features.items()}
        b['observation.state'] = torch.randn(cfg.input_features['observation.state'].shape[0], generator=g) * .3
        b['task'] = PROMPT
        batch = pre(b)
        tok, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        if tok.shape[-1] < length:
            tok, mask = F.pad(tok, (0, length - tok.shape[-1])), F.pad(mask, (0, length - mask.shape[-1]))
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g)
        examples.append([batch[k].float() for k in keys] + [batch['observation.state'].float(), tok, mask, noise])
    names = keys + ['observation.state', OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, 'flow_noise']

    class Sampler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = policy

        def forward(self, *v):
            k = len(keys)
            batch = dict(zip(keys, v[:k]))
            batch['observation.state'] = v[k]
            batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK] = v[k + 1], v[k + 2]
            images, masks = self.p.prepare_images(batch)
            state = self.p.prepare_state(batch)
            a = self.p.model.sample_actions(images, masks, v[k + 1], v[k + 2], state, noise=v[k + 3])
            return a[:, :, :int(cfg.output_features['action'].shape[0])]

    return Sampler().eval(), examples, names


def bench_policy(args, sensors, results):
    import torch
    frames = sorted(__import__('glob').glob(os.path.expanduser(args.frames_glob)))[:args.parity_n] if args.frames_glob else []
    sampler, examples, names = policy_examples(args.policy_ckpt, max(args.parity_n, len(frames)), args.frame, frames)
    results['parity_examples'] = {'n': len(examples), 'real_frames': len(frames) + bool(args.frame)}
    rows = results.setdefault('policy', [])
    with torch.inference_mode():
        torch_ref = [sampler(*x).float().numpy() for x in examples]
        t0 = sensors.mark()
        ms = timed(lambda: sampler(*examples[0]), args.budget_s, 15, warmup=1) if not args.parity_only else [0.0]
        rows.append({'runtime': 'PyTorch', 'device': 'CPU', 'precision': 'f32 (reference)', **summary(ms, sensors.since(t0))})
        print(rows[-1], flush=True)
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            sampler.to('xpu')
            ex = [[v.to('xpu') for v in x] for x in examples]

            def run():
                with torch.autocast('xpu', dtype=torch.bfloat16):
                    out = sampler(*ex[0])
                torch.xpu.synchronize()
                return out
            err = 0.0
            for x, ref in zip(ex, torch_ref):
                with torch.autocast('xpu', dtype=torch.bfloat16):
                    err = max(err, float(np.max(np.abs(sampler(*x).float().cpu().numpy() - ref))))
            t0 = sensors.mark()
            ms = timed(run, args.budget_s, args.max_runs)
            rows.append({'runtime': 'PyTorch (deployed today)', 'device': 'GPU (XPU)', 'precision': 'bf16 autocast',
                         'err_vs_torch_f32': round(err, 4), **summary(ms, sensors.since(t0))})
            print(rows[-1], flush=True)
            sampler.to('cpu')
            del ex
            torch.xpu.empty_cache()
    feeds = [{n: v.numpy() for n, v in zip(names, x)} for x in examples]
    import openvino as ov
    core = ov.Core()
    ov_ref = None
    for device, prec in (m.split(':') for m in args.policy_modes.split(',')):
        row = {'runtime': 'OpenVINO', 'device': device, 'precision': prec}
        try:
            t = time.perf_counter()
            cfg = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': prec}
            if args.cache_dir:
                cfg['CACHE_DIR'] = args.cache_dir
            compiled = core.compile_model(str(args.policy_ir), device, cfg)
            row['compile_s'] = round(time.perf_counter() - t, 1)
            req = compiled.create_infer_request()
            outs = [np.asarray(req.infer(f)[compiled.output(0)]).copy() for f in feeds]
            if ov_ref is None:
                ov_ref = outs
            row['err_vs_torch_f32'] = round(max(float(np.max(np.abs(o - r))) for o, r in zip(outs, torch_ref)), 4)
            row['err_vs_ov_cpu_f32'] = round(max(float(np.max(np.abs(o - r))) for o, r in zip(outs, ov_ref)), 4)
            row['parity_ok'] = bool(row['err_vs_torch_f32'] <= args.atol and np.isfinite(outs).all())
            t0 = sensors.mark()
            ms = timed(lambda: req.infer(feeds[0]), args.budget_s, args.max_runs)
            row.update(summary(ms, sensors.since(t0)))
            if (device, prec) == ('GPU', 'f16'):
                row['note'] = 'known-bad mode on Panther Lake (openvino#40374): not for deployment'
        except Exception as exc:  # a device that cannot compile gets a row with the reason
            row['error'] = ' '.join(str(exc).split())[-300:]
        rows.append(row)
        print(row, flush=True)
    return feeds


# ---------------------------------------------------------------- other IRs
def fixed_feed(compiled):
    rng = np.random.default_rng(0)
    feed = {}
    for port in compiled.inputs:
        shape = [d.get_length() for d in port.get_partial_shape()]
        dt = port.get_element_type().to_dtype()
        feed[port] = rng.random(shape, dtype=np.float32).astype(dt) if np.issubdtype(dt, np.floating) else np.ones(shape, dt)
    return feed


def load_static(core, path):
    m = core.read_model(str(path))
    if any(p.get_partial_shape().is_dynamic for p in m.inputs):  # batch 1, else 640 (NPU needs static shapes)
        m.reshape({p.get_any_name(): [d.get_length() if d.is_static else (1 if i == 0 else 640)
                                      for i, d in enumerate(p.get_partial_shape())] for p in m.inputs})
    return m


def bench_irs(args, sensors, results):
    import openvino as ov
    core = ov.Core()
    for spec in args.ir:
        name, path = spec.split('=', 1)
        for device in ('CPU', 'GPU', 'NPU'):
            row = {'model': name, 'device': device}
            try:
                t = time.perf_counter()
                compiled = core.compile_model(load_static(core, path), device, {'PERFORMANCE_HINT': 'LATENCY'})
                row['compile_s'] = round(time.perf_counter() - t, 2)
                req, feed = compiled.create_infer_request(), fixed_feed(compiled)
                row['input'] = ' + '.join('x'.join(map(str, v.shape)) for v in feed.values())
                t0 = sensors.mark()
                ms = timed(lambda: req.infer(feed), args.budget_s, 1000, warmup=5)
                row.update(summary(ms, sensors.since(t0)))
            except Exception as exc:
                row['error'] = ' '.join(str(exc).split())[-300:]
            results.setdefault('models', []).append(row)
            print(row, flush=True)


# ---------------------------------------------------------------- contention: policy on GPU + detector elsewhere
def bench_contention(args, sensors, results, feeds):
    import openvino as ov
    det = dict(s.split('=', 1) for s in args.ir).get('detector')
    if not det or feeds is None:
        return
    core = ov.Core()
    pol = core.compile_model(str(args.policy_ir), 'GPU', {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'})
    preq = pol.create_infer_request()
    for det_device in ('NPU', 'GPU', 'CPU'):
        row = {'policy': 'OpenVINO GPU f32', 'detector_on': det_device}
        try:
            d = core.compile_model(load_static(core, det), det_device, {'PERFORMANCE_HINT': 'LATENCY'})
            dreq, dfeed = d.create_infer_request(), fixed_feed(d)
            stop, det_ms = threading.Event(), []

            def loop():
                while not stop.is_set():
                    t = time.perf_counter()
                    dreq.infer(dfeed)
                    det_ms.append((time.perf_counter() - t) * 1000)
                    time.sleep(max(0, 1 / 30 - (time.perf_counter() - t)))  # the camera's 30 Hz
            th = threading.Thread(target=loop, daemon=True)
            th.start()
            t0 = sensors.mark()
            ms = timed(lambda: preq.infer(feeds[0]), args.budget_s, args.max_runs)
            stop.set()
            th.join()
            row.update(summary(ms, sensors.since(t0)))
            row['detector_median_ms'] = round(float(np.median(det_ms)), 2)
        except Exception as exc:
            row['error'] = ' '.join(str(exc).split())[-300:]
        results.setdefault('contention', []).append(row)
        print(row, flush=True)


# ---------------------------------------------------------------- report
def markdown(results):
    def table(rows, cols):
        if not rows:
            return ''
        lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
        for r in rows:
            lines.append('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |')
        return '\n'.join(lines) + '\n'
    h = results['host']
    md = [f"# Intel bench {h['time']}\n", f"{h['cpu']} | OpenVINO {h['openvino']} | devices {h['devices']} | power source: {h['power_source']} | on AC: {h['ac']}\n",
          f"Idle: {results['idle']}\n", '## s4 SmolVLA grasp policy (one chunk = 50 actions, 20 executed at 30 Hz = 667 ms budget)\n',
          table(results.get('policy', []), ['runtime', 'device', 'precision', 'median_ms', 'p90_ms', 'err_vs_torch_f32', 'err_vs_ov_cpu_f32', 'parity_ok', 'package-0_W', 'psys_W', 'battery_W', 'mJ_per_inference', 'temp_C_max', 'compile_s', 'note', 'error']),
          '## Perception and inspection models\n',
          table(results.get('models', []), ['model', 'device', 'input', 'median_ms', 'p90_ms', 'package-0_W', 'psys_W', 'battery_W', 'mJ_per_inference', 'temp_C_max', 'compile_s', 'error']),
          '## Contention: policy on the iGPU while the detector runs at 30 Hz\n',
          table(results.get('contention', []), ['policy', 'detector_on', 'median_ms', 'p90_ms', 'detector_median_ms', 'package-0_W', 'psys_W', 'battery_W', 'temp_C_max', 'error'])]
    return '\n'.join(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy-ir', type=Path)
    p.add_argument('--policy-ckpt', type=Path)
    p.add_argument('--frame', type=Path, help='a real wrist frame for the first parity example')
    p.add_argument('--ir', action='append', default=[], help='name=path.xml (repeatable); "detector" is used for contention')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--budget-s', type=float, default=15, help='seconds per row')
    p.add_argument('--max-runs', type=int, default=60)
    p.add_argument('--parity-n', type=int, default=3)
    p.add_argument('--frames-glob', help='real wrist frames for parity, e.g. ~/so101-data/grasp_tests/*/*/p00_hand.jpg (quote it)')
    p.add_argument('--parity-only', action='store_true', help='policy parity with short timing only, no other models')
    p.add_argument('--policy-modes', default='CPU:f32,GPU:f32,GPU:f16,NPU:f16')
    p.add_argument('--atol', type=float, default=0.02, help='max abs error on normalised actions vs PyTorch CPU f32')
    p.add_argument('--idle-s', type=float, default=10)
    p.add_argument('--cache-dir', default=os.path.expanduser('~/so101-bench/ov_cache'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import openvino as ov
    sensors = Sensors()
    ac = [_read(x) for x in Path('/sys/class/power_supply').glob('A*/online')]
    results = {'host': {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'cpu': ov.Core().get_property('CPU', 'FULL_DEVICE_NAME'),
                        'machine': platform.node(), 'openvino': ov.__version__, 'devices': ov.Core().available_devices,
                        'power_source': sensors.source, 'ac': ac, 'budget_s': args.budget_s}}
    print(results['host'], flush=True)
    t0 = sensors.mark()
    time.sleep(args.idle_s)
    results['idle'] = sensors.since(t0)
    print('idle', results['idle'], flush=True)

    def save():
        (args.out / 'bench.json').write_text(json.dumps(results, indent=1, default=str))
        (args.out / 'bench.md').write_text(markdown(results))
    feeds = None
    if args.policy_ir and args.policy_ckpt:
        feeds = bench_policy(args, sensors, results)
        save()
    if not args.parity_only:
        bench_irs(args, sensors, results)
        save()
        bench_contention(args, sensors, results, feeds)
    save()
    sensors.stop()
    print((args.out / 'bench.md').read_text())


if __name__ == '__main__':
    main()
