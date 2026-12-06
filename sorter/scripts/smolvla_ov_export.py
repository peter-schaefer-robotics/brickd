#!/usr/bin/env python3
"""A SmolVLA checkpoint (s4, GRAB+, s4-low ...) as an OpenVINO IR, exported on the Intel laptop itself.

    systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 nice -n 19 taskset -c 8-11 \
        ~/so101-vla-env/bin/python smolvla_ov_export.py ~/so101-models/grabplus_latest \
        --out ~/so101-models/grabplus10k_ov --frames '~/so101-data/grasp_tests/2026-12-06/*/p00_hand.jpg'

Same graph as src/sorter/modal_export.py (which made s4's IR on Modal): camera images, the normalised state, the
prompt's tokens (padded to the tokenizer's fixed length), their attention mask and the flow noise in; one chunk of
normalised actions out, the 10 denoising steps unrolled, static shapes (the NPU needs them), weights stored as FP16.
Here it runs with the laptop's own LeRobot 0.7 / OpenVINO 2026.5, i.e. the versions the sort script uses.

--out becomes a checkpoint folder the sort script accepts (`-c <out>`): links to the checkpoint's files plus
openvino/model.xml|bin, export.json and model.json. The original folder is not touched, so nothing that already
loads the checkpoint (the chain sets SO101_POLICY_BACKEND=openvino and would pick up an IR next to it) changes.

Parity: the same inputs and the same flow noise through PyTorch CPU f32 and the IR, max abs difference on the
normalised actions, on random inputs plus real hand frames (--frames). --devices adds compiled checks (default CPU:f32
only; GPU:f16, GPU:f32, NPU:f16 when the accelerators are free). --contrast <other checkpoint> reports how far a
different policy is on the same inputs (the IR must be much closer to its own PyTorch than to the other policy).
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

PROMPT = 'grasp the brick below the gripper'


def load(ckpt, threads, keep_dtype=False):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    torch.set_num_threads(threads)
    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    cfg.device = 'cpu'
    policy = SmolVLAPolicy.from_pretrained(str(ckpt), config=cfg).to('cpu').eval()
    if not keep_dtype:   # keep_dtype: the weights' own dtype (bf16 where the checkpoint stores it), as modal_export.py did for s4
        policy = policy.float()
    pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(ckpt),
                                      preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    return cfg, policy, pre


def sampler(cfg, policy):
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    keys = list(cfg.image_features)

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
            return a[:, :, :int(cfg.output_features['action'].shape[0])]   # the arm's joints, not the padding
    return Sampler().eval(), keys + ['observation.state', OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, 'flow_noise']


def examples(cfg, pre, n_random, frames, prompt, seed=0):
    """Inputs as the sort script builds them: hand frame resized (INTER_AREA) to the policy's size, RGB in [0, 1];
    state random (radians, the sim policies' units), tokens padded to the fixed length, flow noise fixed per example."""
    import cv2
    import torch
    import torch.nn.functional as F
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    keys, length = list(cfg.image_features), int(cfg.tokenizer_max_length)
    g = torch.Generator().manual_seed(seed)
    out, kinds = [], []
    for i in range(n_random + len(frames)):
        b = {}
        for k, ft in cfg.image_features.items():
            c, h, w = ft.shape
            if i < len(frames):
                im = cv2.cvtColor(cv2.resize(cv2.imread(str(frames[i])), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                b[k] = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255
            else:
                b[k] = torch.rand(c, h, w, generator=g)
        b['observation.state'] = torch.randn(cfg.input_features['observation.state'].shape[0], generator=g) * .3
        b['task'] = prompt
        batch = pre(b)
        tok, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        if tok.shape[-1] < length:
            tok, mask = F.pad(tok, (0, length - tok.shape[-1])), F.pad(mask, (0, length - mask.shape[-1]))
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g)
        out.append([batch[k].float() for k in keys] + [batch['observation.state'].float(), tok, mask, noise])
        kinds.append('real' if i < len(frames) else 'random')
    return out, kinds


def link_checkpoint(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        if f.is_file() and not (dst / f.name).exists():
            (dst / f.name).symlink_to(f.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('ckpt', type=Path)
    p.add_argument('--out', type=Path, required=True, help='new checkpoint folder: links + openvino/')
    p.add_argument('--prompt', default=PROMPT)
    p.add_argument('--random', type=int, default=4, help='random examples for parity')
    p.add_argument('--frames', help='glob of real hand frames for parity (quote it)')
    p.add_argument('--max-frames', type=int, default=8)
    p.add_argument('--devices', default='CPU:f32', help='compiled checks, e.g. CPU:f32,GPU:f16,GPU:f32,NPU:f16')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--contrast', type=Path, help='another checkpoint: its PyTorch output on the same inputs')
    p.add_argument('--skip-convert', action='store_true', help='only the checks, on an existing <out>/openvino/model.xml')
    p.add_argument('--keep-dtype', action='store_true',
                   help="trace with the checkpoint's own dtypes (bf16 constants in the IR, like s4's Modal export) instead of f32")
    p.add_argument('--noise-spread', action='store_true',
                   help='scale for the errors: PyTorch itself with a second flow-noise draw on the same inputs')
    a = p.parse_args()
    import openvino as ov
    import torch
    ckpt = a.ckpt.expanduser().resolve()
    out = a.out.expanduser()
    ir_dir = out / 'openvino'
    xml = ir_dir / 'model.xml'
    t0 = time.perf_counter()
    cfg, policy, pre = load(ckpt, a.threads, a.keep_dtype)
    print(f'loaded {ckpt} in {time.perf_counter() - t0:.1f} s', flush=True)
    frames = sorted(glob.glob(os.path.expanduser(a.frames)))[-a.max_frames:] if a.frames else []
    xs, kinds = examples(cfg, pre, a.random, frames, a.prompt)
    wrapper, names = sampler(cfg, policy)
    with torch.inference_mode():
        ref, torch_ms = [], []
        for x in xs:
            t = time.perf_counter()
            ref.append(wrapper(*x).float().numpy())
            torch_ms.append((time.perf_counter() - t) * 1000)
    print(f'PyTorch CPU f32: {len(xs)} chunks, median {np.median(torch_ms):.0f} ms ({a.threads} threads)', flush=True)
    spread = None
    if a.noise_spread:                    # how far two flow-noise draws of the same policy land: the errors' yardstick
        g2 = torch.Generator().manual_seed(1)
        with torch.inference_mode():
            d = [float(np.max(np.abs(wrapper(*(x[:-1] + [torch.randn(x[-1].shape, generator=g2)])).float().numpy() - r)))
                 for x, r in zip(xs, ref)]
        spread = {'median_max_diff': round(float(np.median(d)), 4), 'min_max_diff': round(min(d), 4)}
        print('noise spread', spread, flush=True)
    report = {'checkpoint': str(ckpt), 'prompt': a.prompt, 'inputs': {n: list(v.shape) for n, v in zip(names, xs[0])},
              'chunk': [cfg.chunk_size, int(cfg.output_features['action'].shape[0])], 'flow_steps': cfg.num_steps,
              'weights': 'fp16', 'exported_on': os.uname().nodename, 'openvino': ov.__version__,
              'lerobot': __import__('lerobot').__version__, 'torch': torch.__version__,
              'parity_examples': {'random': kinds.count('random'), 'real_frames': kinds.count('real'),
                                  'frames': [str(f) for f in frames]},
              'pytorch_cpu_f32_ms_per_chunk': round(float(np.median(torch_ms)), 1)}
    if not a.skip_convert:
        t = time.perf_counter()
        ir = ov.convert_model(wrapper, example_input=tuple(xs[0]))   # outside inference_mode, as modal_export.py
        for port, name in zip(ir.inputs, names):
            port.get_tensor().set_names({name})
        ir.reshape({name: list(v.shape) for name, v in zip(names, xs[0])})
        ir.output(0).get_tensor().set_names({'actions'})
        ir_dir.mkdir(parents=True, exist_ok=True)
        ov.save_model(ir, str(xml), compress_to_fp16=True)
        del ir
        report['convert_s'] = round(time.perf_counter() - t, 1)
        print(f'converted and saved {xml} in {report["convert_s"]} s', flush=True)
        link_checkpoint(ckpt, out)
    feeds = [{n: v.numpy() for n, v in zip(names, x)} for x in xs]
    core = ov.Core()
    checks = []
    for spec in a.devices.split(','):
        device, prec = spec.split(':')
        row = {'device': device, 'precision': prec}
        try:
            cfg_ov = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': prec}
            if device == 'CPU':
                cfg_ov['INFERENCE_NUM_THREADS'] = a.threads
            t = time.perf_counter()
            compiled = core.compile_model(str(xml), device, cfg_ov)
            row['compile_s'] = round(time.perf_counter() - t, 1)
            req = compiled.create_infer_request()
            errs, ms = [], []
            for f, r in zip(feeds, ref):
                t = time.perf_counter()
                o = np.asarray(req.infer(f)[compiled.output(0)]).copy()
                ms.append((time.perf_counter() - t) * 1000)
                errs.append(float(np.max(np.abs(o - r))) if np.isfinite(o).all() else float('inf'))
            row.update(max_err=round(max(errs), 4), median_err=round(float(np.median(errs)), 4),
                       max_err_real=round(max([e for e, k in zip(errs, kinds) if k == 'real'], default=0.0), 4),
                       median_ms=round(float(np.median(ms[1:] or ms)), 1))
        except Exception as exc:
            row['error'] = ' '.join(str(exc).split())[-300:]
        checks.append(row)
        print(row, flush=True)
    report['checks'] = checks
    if spread:
        report['noise_spread'] = spread
    if a.contrast:
        _, other, _ = load(a.contrast.expanduser().resolve(), a.threads)
        w2, _ = sampler(cfg, other)
        with torch.inference_mode():
            d = [float(np.max(np.abs(w2(*x).float().numpy() - r))) for x, r in zip(xs, ref)]
        report['contrast'] = {'checkpoint': str(a.contrast), 'median_max_diff': round(float(np.median(d)), 4)}
        print('contrast', report['contrast'], flush=True)
    if xml.exists():
        old = json.loads((ir_dir / 'export.json').read_text()) if a.skip_convert and (ir_dir / 'export.json').exists() else {}
        if a.skip_convert:
            report = {**old, 'checks_' + time.strftime('%H%M'): checks, **({'contrast': report['contrast']} if a.contrast else {}),
                      **({'noise_spread': spread} if spread else {})}
        (ir_dir / 'export.json').write_text(json.dumps(report, indent=1))
        (ir_dir / 'model.json').write_text(json.dumps(report, indent=1))   # the spec the lab's PolicyRunner reads
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
