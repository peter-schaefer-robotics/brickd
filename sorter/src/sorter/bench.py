"""OpenVINO latency of the sorter's vision models on every device of this machine (CPU, GPU, NPU), as a table.

    python -m src.sorter.bench --models runs/vision_v6                     # the Mac: CPU column only
    python -m src.sorter.bench --models runs/vision_v6 --tag site          # the Core Ultra laptop: CPU, GPU, NPU
    python -m src.sorter.bench --models runs/vision_v6 --ir policy.xml     # plus any other IR, e.g. the policy

Two parts:

1. Each model alone (detector, classifier, PatchCore, and any --ir): compiled per device and precision, warmed up,
   then run --runs times on fixed input of its static shape. Median, 90th percentile and compile time.
2. The sorter's chain as it runs per view (src/vision/train.py, Inspector): detector with Ultralytics' pre- and
   post-processing, square crop, classifier, PatchCore. Timed on a frame: --frame, or one rendered by the
   simulation; on each device the detector can use.

OpenVINO has no plugin for Apple's GPU, so on the Mac only CPU runs; a device that cannot compile a model gets a row
with the reason. The tables go to runs/bench/latency_<tag>.md and .json.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HINTS = {'CPU': ('default', 'f32'), 'GPU': ('default', 'f32'), 'NPU': ('default',)}  # default: what the sorter uses


def model_files(out):
    out = Path(out)
    return {'detector (YOLO11n-seg)': out / 'detect/weights/best_openvino_model/best.xml',
            'classifier (YOLO11n-cls)': out / 'classify/weights/best_openvino_model/best.xml',
            'PatchCore (Anomalib)': out / 'patchcore/weights/openvino/model.xml'}


def fixed_input(compiled):
    """Deterministic input for every port of a compiled model (dynamic dimensions set to 1)."""
    rng = np.random.default_rng(0)
    feed = {}
    for port in compiled.inputs:
        shape = [d.get_length() if d.is_static else 1 for d in port.get_partial_shape()]
        dtype = port.get_element_type().to_dtype()
        if np.issubdtype(dtype, np.floating):
            feed[port] = rng.random(shape, dtype=np.float32).astype(dtype)
        else:  # token ids, masks
            feed[port] = np.ones(shape, dtype)
    return feed


def static_shapes(path):
    """Input shapes for an IR exported with dynamic ones: from the export report next to it (export.json, written by
    src/sorter/modal_export.py), else None."""
    report = Path(path).parent / 'export.json'
    return json.loads(report.read_text()).get('inputs') if report.exists() else None


def time_model(core, path, device, hint, runs, warmup=5):
    row = {'device': device, 'precision': hint}
    try:
        t = time.perf_counter()
        config = {'PERFORMANCE_HINT': 'LATENCY'} | ({} if hint == 'default' else {'INFERENCE_PRECISION_HINT': hint})
        model = core.read_model(str(path))
        shapes = static_shapes(path)
        if shapes:  # a dynamic IR (the policy): fix its shapes, as the NPU needs anyway
            model.reshape({port.get_any_name(): shapes[port.get_any_name()] for port in model.inputs if port.get_any_name() in shapes})
        compiled = core.compile_model(model, device, config)
        row['compile_s'] = round(time.perf_counter() - t, 2)
        try:  # the precision the device actually runs (CPU: f32 on x86, f16 on ARM; GPU: f16)
            used = compiled.get_property('INFERENCE_PRECISION_HINT')
            row['precision'] = f'{hint} ({used.get_type_name()})' if hint == 'default' else hint
        except Exception:
            pass
        request = compiled.create_infer_request()
        feed = fixed_input(compiled)
        row['input'] = ' + '.join('x'.join(str(v) for v in x.shape) for x in feed.values())
        for _ in range(warmup):
            request.infer(feed)
        ms = []
        for _ in range(runs):
            t = time.perf_counter()
            request.infer(feed)
            ms.append((time.perf_counter() - t) * 1000)
        row.update(median_ms=round(float(np.median(ms)), 2), p90_ms=round(float(np.percentile(ms, 90)), 2))
    except Exception as e:  # e.g. an operation the NPU does not support
        row['failed'] = str(e).strip().splitlines()[0][:160] if str(e).strip() else type(e).__name__
    return row


def render_frame(seed=96000):
    """A top-camera frame of the sorter's simulated scene with one brick on the table."""
    import os
    if sys.platform == 'darwin':
        os.environ.setdefault('MUJOCO_GL', 'cgl')
    from src.common import config
    import src.sorter.scenes as scenes
    env = scenes.SceneEnv(cfg=config(), dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
    env.reset(seed=seed, options={'task': 0, 'brick_count': 1})
    rgb = env.camera('top', noise=False)[0]
    env.close()
    return rgb


def time_chain(models, device, rgb, runs, warmup=3):
    """The Inspector's per-view work: find the brick, crop, classifier + PatchCore."""
    from src.vision.train import Inspector
    row = {'device': device}
    try:
        insp = Inspector(Path(models), device)
        box, _ = insp.find_brick(rgb)
        if box is None:
            return {**row, 'failed': 'no brick found in the frame'}
        for _ in range(warmup):
            insp.judge_full(insp.crop(rgb, insp.find_brick(rgb)[0]))
        insp.ms = {k: [] for k in insp.ms}
        total = []
        for _ in range(runs):
            t = time.perf_counter()
            box, _ = insp.find_brick(rgb)
            insp.judge_full(insp.crop(rgb, box))
            total.append((time.perf_counter() - t) * 1000)
        row.update({f'{k}_ms': round(float(np.median(v)), 2) for k, v in insp.ms.items()})
        row.update(total_median_ms=round(float(np.median(total)), 2), total_p90_ms=round(float(np.percentile(total, 90)), 2))
    except Exception as e:
        row['failed'] = str(e).strip().splitlines()[0][:160] if str(e).strip() else type(e).__name__
    return row


def table(rows, cols, keys):
    """Markdown table; a failed row keeps its first `keys` columns and gives the reason in the next one."""
    lines = ['| ' + ' | '.join(h for h, _ in cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        if 'failed' in r:
            lines.append('| ' + ' | '.join(str(r.get(k, '')) for _, k in cols[:keys]) + f' | failed: {r["failed"]} |'
                         + ' |' * (len(cols) - keys - 1))
        else:
            lines.append('| ' + ' | '.join(str(r.get(k, '')) for _, k in cols) + ' |')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='runs/vision_v6')
    p.add_argument('--ir', action='append', default=[], help='another OpenVINO IR (.xml) to time, e.g. the policy')
    p.add_argument('--devices', help='comma-separated, default: all OpenVINO finds')
    p.add_argument('--runs', type=int, default=50)
    p.add_argument('--frame', help='image for the chain timing (default: a simulation render)')
    p.add_argument('--no-chain', action='store_true')
    p.add_argument('--tag', default='mac' if sys.platform == 'darwin' else 'site')
    a = p.parse_args()
    import openvino as ov
    core = ov.Core()
    devices = a.devices.split(',') if a.devices else [d for d in core.available_devices if d.split('.')[0] in HINTS]
    names = {d: str(core.get_property(d, 'FULL_DEVICE_NAME')) for d in devices}
    files = model_files(a.models)
    files.update({Path(x).stem: Path(x) for x in a.ir})
    rows = []
    for name, path in files.items():
        for device in devices:
            for hint in HINTS[device.split('.')[0]]:
                rows.append({'model': name, **time_model(core, path, device, hint, a.runs)})
                print(rows[-1], flush=True)
    chain = []
    if not a.no_chain:
        import cv2
        rgb = cv2.imread(a.frame)[..., ::-1].copy() if a.frame else render_frame()
        for device in devices:
            chain.append(time_chain(a.models, device.split('.')[0], rgb, max(a.runs // 2, 10)))
            print(chain[-1], flush=True)
    head = (f'OpenVINO {ov.__version__} on {platform.system()} {platform.machine()}; devices: '
            + '; '.join(f'{d} = {n}' for d, n in names.items()) + f'; models: {a.models}; {a.runs} runs after 5 warm-up runs')
    md = [f'# Latency ({a.tag})', '', head, '', '## Each model alone', '',
          table(rows, [('model', 'model'), ('device', 'device'), ('precision', 'precision'), ('input', 'input'),
                       ('median ms', 'median_ms'), ('p90 ms', 'p90_ms'), ('compile s', 'compile_s')], keys=3)]
    if chain:
        md += ['', '## Per view, as the sorter runs it (detector incl. pre/post-processing, crop, classifier, PatchCore)', '',
               table(chain, [('device', 'device'), ('detect ms', 'detect_ms'), ('classify ms', 'classify_ms'),
                             ('patchcore ms', 'patchcore_ms'), ('total median ms', 'total_median_ms'), ('total p90 ms', 'total_p90_ms')], keys=1)]
    out = Path('runs/bench')
    out.mkdir(parents=True, exist_ok=True)
    (out / f'latency_{a.tag}.md').write_text('\n'.join(md) + '\n')
    (out / f'latency_{a.tag}.json').write_text(json.dumps({'about': head, 'models': rows, 'chain': chain}, indent=1))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
