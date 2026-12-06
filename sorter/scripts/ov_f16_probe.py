#!/usr/bin/env python3
"""Why is a SmolVLA IR wrong in GPU f16, and which fix makes it right? Fixed inputs + PyTorch f32 outputs are made
once on the CPU (`ref`), then every IR variant / compile config is checked against them on the device (`run`, needs
the GPU for a minute or two).

    # CPU only, any time: inputs and PyTorch f32 outputs of the checkpoint (4 random + real hand frames)
    python ov_f16_probe.py ref ~/so101-models/grabplus_latest --frames '~/so101-data/grasp_tests/2026-12-06/1033*/p00_hand.jpg' \
        --out ~/so101-accel/grabplus_ref.npz
    # CPU only: IR variants (precision-sensitive parts kept in f32 via rt_info; see `mark`)
    python ov_f16_probe.py mark ~/so101-models/grabplus10k_ov/openvino/model.xml ~/so101-accel/f16probe/vlm_f32.xml --scope vlm
    # GPU: each variant on GPU f16 (and f32 for reference), max error vs PyTorch f32 and ms per chunk
    python ov_f16_probe.py run ~/so101-accel/grabplus_ref.npz --device GPU \
        --variant base=~/so101-models/grabplus10k_ov/openvino/model.xml \
        --variant nosdpa=~/so101-models/grabplus10k_ov/openvino/model.xml@GPU_ENABLE_SDPA_OPTIMIZATION=NO \
        --variant vlm_f32=~/so101-accel/f16probe/vlm_f32.xml

Variant syntax: name=path.xml[@KEY=VALUE[,KEY=VALUE]] (extra compile properties). The error is the max abs difference
on normalised actions; the yardstick is the flow-noise spread of the policy itself (GRAB+: median 1.51).
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def cmd_ref(a):
    sys.path.insert(0, str(Path(__file__).parent))
    import torch
    from smolvla_ov_export import examples, load, sampler
    cfg, policy, pre = load(Path(a.ckpt).expanduser().resolve(), a.threads)
    frames = sorted(glob.glob(os.path.expanduser(a.frames)))[-a.max_frames:] if a.frames else []
    xs, kinds = examples(cfg, pre, a.random, frames, a.prompt)
    w, names = sampler(cfg, policy)
    with torch.inference_mode():
        refs = [w(*x).float().numpy() for x in xs]
    np.savez(os.path.expanduser(a.out), names=np.array(names), kinds=np.array(kinds),
             refs=np.stack(refs), **{f'in{i}_{j}': v.numpy() for i, x in enumerate(xs) for j, v in enumerate(x)})
    print(f'saved {len(xs)} examples ({kinds.count("real")} real frames) to {a.out}')


def load_ref(path):
    z = np.load(os.path.expanduser(path))
    names = [str(n) for n in z['names']]
    n = len(z['refs'])
    feeds = [{name: z[f'in{i}_{j}'] for j, name in enumerate(names)} for i in range(n)]
    return feeds, z['refs'], [str(k) for k in z['kinds']]


def cmd_mark(a):
    """Keep a part of the graph in f32 under an f16 inference precision: rt_info disable_fp16_compression on its ops.
    scope vlm = the VLM prefix (vision tower + language model: where openvino#40374 sees the GPU f16 error);
    attn = every Softmax with the MatMuls feeding and fed by it; norms = the RMSNorm/LayerNorm reductions."""
    import openvino as ov
    model = ov.Core().read_model(os.path.expanduser(a.xml))
    marked = 0
    for op in model.get_ops():
        name, t = op.get_friendly_name(), op.get_type_name()
        hit = False
        if a.scope == 'vlm':
            hit = '/vlm/' in name or '.vlm.' in name
        elif a.scope == 'attn':
            if t == 'Softmax' or t == 'SoftMax':
                hit = True
            elif t == 'MatMul':
                ins = [op.input_value(i).get_node().get_type_name() for i in range(op.get_input_size())]
                outs = [x.get_node().get_type_name() for x in op.output(0).get_target_inputs()]
                hit = 'Softmax' in ins or 'SoftMax' in ins or 'Softmax' in outs or 'SoftMax' in outs
        elif a.scope == 'norms':
            hit = t in ('ReduceMean', 'Power', 'Sqrt', 'MVN', 'Divide') and ('norm' in name.lower())
        if hit:
            op.get_rt_info()['disable_fp16_compression_0'] = ''
            marked += 1
    out = Path(os.path.expanduser(a.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(out), compress_to_fp16=False)
    print(json.dumps({'in': a.xml, 'out': str(out), 'scope': a.scope, 'marked_ops': marked}))


def cmd_run(a):
    import openvino as ov
    feeds, refs, kinds = load_ref(a.ref)
    core = ov.Core()
    rows = []
    for spec in a.variant:
        name, rest = spec.split('=', 1)
        path, _, props = rest.partition('@')
        extra = dict(kv.split('=', 1) for kv in props.split(',') if kv)
        for prec in a.precisions.split(','):
            row = {'variant': name, 'device': a.device, 'precision': prec, **({'props': extra} if extra else {})}
            try:
                cfg = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': prec, **extra}
                t = time.perf_counter()
                compiled = core.compile_model(os.path.expanduser(path), a.device, cfg)
                row['compile_s'] = round(time.perf_counter() - t, 1)
                req = compiled.create_infer_request()
                errs, ms = [], []
                for f, r in zip(feeds, refs):
                    t = time.perf_counter()
                    o = np.asarray(req.infer(f)[compiled.output(0)]).copy()
                    ms.append((time.perf_counter() - t) * 1000)
                    errs.append(float(np.max(np.abs(o - r))) if np.isfinite(o).all() else float('inf'))
                for _ in range(a.timing_runs):
                    t = time.perf_counter()
                    req.infer(feeds[0])
                    ms.append((time.perf_counter() - t) * 1000)
                row.update(max_err=round(max(errs), 4), median_err=round(float(np.median(errs)), 4),
                           p50_ms=round(float(np.median(ms[2:] or ms)), 1))
                del req, compiled
            except Exception as exc:
                row['error'] = ' '.join(str(exc).split())[-240:]
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        Path(os.path.expanduser(a.out)).write_text(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('ref')
    r.add_argument('ckpt')
    r.add_argument('--out', required=True)
    r.add_argument('--frames')
    r.add_argument('--max-frames', type=int, default=8)
    r.add_argument('--random', type=int, default=4)
    r.add_argument('--threads', type=int, default=4)
    r.add_argument('--prompt', default='grasp the brick below the gripper')
    m = sub.add_parser('mark')
    m.add_argument('xml')
    m.add_argument('out')
    m.add_argument('--scope', choices=('vlm', 'attn', 'norms'), default='vlm')
    u = sub.add_parser('run')
    u.add_argument('ref')
    u.add_argument('--variant', action='append', required=True)
    u.add_argument('--device', default='GPU')
    u.add_argument('--precisions', default='f16')
    u.add_argument('--timing-runs', type=int, default=10)
    u.add_argument('--out')
    a = p.parse_args()
    {'ref': cmd_ref, 'mark': cmd_mark, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
