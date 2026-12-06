"""Where do s4's 51 ms go, and what would fewer flow steps or int8 weights buy? Exports s4's action sampling with
k flow steps (no retraining: the 10-step model just integrated more coarsely), times each on the iGPU, and compares
the actions with the 10-step PyTorch f32 reference on real wrist frames (same flow noise).

    ~/so101-vla-env/bin/python ov_steps_probe.py --ckpt <s4> --frames-glob '~/so101-data/grasp_tests/*/*/p00_hand.jpg' \
        --steps 1,2,5,10 --int8 --out ~/so101-bench/steps1

1 step timed = the fixed cost (vision encoder + VLM prefix + one expert pass), i.e. the floor that a one-step
distillation (SnapFlow, arXiv 2604.05656) could reach; the error of the naive 1-step row is what distillation has to
fix. Rows with error well above the 10-step IR's are not usable without retraining.
"""
import argparse
import contextlib
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from intel_bench import policy_examples  # noqa: E402


@contextlib.contextmanager
def traceable_kv_cache():
    """transformers' DynamicCache concatenates its first K/V onto an empty tensor, which OpenVINO cannot convert;
    during export the first write assigns directly (numerically identical). From src/training/export_openvino.py."""
    from transformers.cache_utils import DynamicLayer
    original = DynamicLayer.update

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized or self.keys is None or self.keys.numel() == 0:
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
            self.keys, self.values = key_states, value_states
            return self.keys, self.values
        return original(self, key_states, value_states, *args, **kwargs)
    DynamicLayer.update = update
    try:
        yield
    finally:
        DynamicLayer.update = original


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--frames-glob', required=True)
    p.add_argument('--n', type=int, default=12)
    p.add_argument('--steps', default='1,2,5,10')
    p.add_argument('--int8', action='store_true', help='also the 10-step IR with int8 weights (NNCF, no calibration)')
    p.add_argument('--device', default='GPU')
    p.add_argument('--precision', default='f16')
    p.add_argument('--runs', type=int, default=40)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import openvino as ov
    import torch
    frames = sorted(glob.glob(os.path.expanduser(a.frames_glob)))[:a.n]
    sampler, examples, names = policy_examples(a.ckpt, len(frames), frames=frames)
    cfg = sampler.p.config
    with torch.inference_mode():
        cfg.num_steps = 10
        ref = [sampler(*x).float().numpy() for x in examples]
    feeds = [{n: v.numpy() for n, v in zip(names, x)} for x in examples]
    core, rows = ov.Core(), []
    variants = [(int(k), 'fp16') for k in a.steps.split(',')] + ([(10, 'int8')] if a.int8 else [])
    for k, weights in variants:
        row = {'flow_steps': k, 'weights': weights}
        try:
            path = a.out / f's4_{k}steps_{weights}.xml'
            if not path.exists():
                cfg.num_steps = k
                t = time.perf_counter()
                with traceable_kv_cache(), torch.inference_mode():
                    ir = ov.convert_model(sampler, example_input=tuple(examples[0]))
                for port, name in zip(ir.inputs, names):
                    port.get_tensor().set_names({name})
                ir.reshape({n: list(v.shape) for n, v in zip(names, examples[0])})
                if weights == 'int8':
                    import nncf
                    ir = nncf.compress_weights(ir, mode=nncf.CompressWeightsMode.INT8_ASYM)
                ov.save_model(ir, str(path), compress_to_fp16=weights == 'fp16')
                row['export_s'] = round(time.perf_counter() - t, 1)
                del ir
            compiled = core.compile_model(str(path), a.device, {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': a.precision})
            req = compiled.create_infer_request()
            outs = [np.asarray(req.infer(f)[compiled.output(0)]).copy() for f in feeds]
            err = [float(np.max(np.abs(o - r))) for o, r in zip(outs, ref)]
            mean_err = [float(np.mean(np.abs(o - r))) for o, r in zip(outs, ref)]
            for _ in range(3):
                req.infer(feeds[0])
            ms = []
            for _ in range(a.runs):
                t = time.perf_counter()
                req.infer(feeds[0])
                ms.append((time.perf_counter() - t) * 1000)
            row.update(device=f'{a.device} {a.precision}', median_ms=round(float(np.median(ms)), 2), p90_ms=round(float(np.percentile(ms, 90)), 2),
                       max_err_vs_10step_torch=round(max(err), 4), mean_err_vs_10step_torch=round(float(np.mean(mean_err)), 4),
                       first_action_max_err=round(max(float(np.max(np.abs(o[:, 0] - r[:, 0]))) for o, r in zip(outs, ref)), 4))
        except Exception as exc:
            row['error'] = ' '.join(str(exc).split())[-300:]
        rows.append(row)
        print(row, flush=True)
        (a.out / 'steps.json').write_text(json.dumps({'frames': len(frames), 'rows': rows}, indent=1))


if __name__ == '__main__':
    main()
