#!/usr/bin/env python3
"""The sort script's own Policy class on one real hand frame: PyTorch vs OpenVINO, pre- and post-processing included.
No arm, no camera. Prints load time, ms per chunk and the first and 20th action (the arm's m100 units) per backend.

    ~/so101-vla-env/bin/python policy_backend_check.py ~/so101-models/grabplus10k_ov <hand.jpg> \
        [--script ~/smolvla_grasp_test.py] [--torch-device xpu] [--ov GPU:f16] [--chunks 6]

The flow noise differs per chunk and backend, so the actions agree only within the sampling spread (about 1-2 units);
the exact comparison with the same noise is smolvla_ov_export.py's parity check.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint')
    p.add_argument('frame')
    p.add_argument('--script', default=str(Path(__file__).with_name('smolvla_grasp_test.py')))
    p.add_argument('--helpers', default=str(Path.home()), help="folder with the script's helper modules")
    p.add_argument('--torch-device', default='xpu')
    p.add_argument('--ov', default='GPU:f16', help='OpenVINO device:precision')
    p.add_argument('--chunks', type=int, default=6)
    p.add_argument('--skip-torch', action='store_true')
    a = p.parse_args()
    import cv2
    sys.path.insert(0, a.helpers)
    spec = importlib.util.spec_from_file_location('sort_script', os.path.expanduser(a.script))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    cal = json.loads((Path.home() / 'so101-lab/calibration/latest_follower_arm.json').read_text())
    hand = cv2.cvtColor(cv2.imread(os.path.expanduser(a.frame)), cv2.COLOR_BGR2RGB)
    top = np.zeros((720, 1280, 3), np.uint8)
    state = g.ss.REST.astype(np.float32)
    ckpt = g.checkpoint_path(a.checkpoint)
    out = {}
    for backend in (('openvino',) if a.skip_torch else ('torch', 'openvino')):
        os.environ['SO101_POLICY_BACKEND'] = backend
        os.environ['SO101_OV_DEVICE'], os.environ['SO101_OV_PRECISION'] = a.ov.split(':')
        t = time.time()
        pol = g.Policy(ckpt, a.torch_device, cal)
        load = time.time() - t
        acts, ms = [], []
        for _ in range(a.chunks):
            t = time.time()
            acts.append(pol.chunk(top, hand, state, g.SIM_PROMPT))
            ms.append((time.time() - t) * 1000)
        x = np.array(acts)
        out[backend] = {'device': pol.device, 'load_s': round(load, 1), 'first_ms': round(ms[0]),
                        'median_ms': round(float(np.median(ms[1:] or ms))), 'action0_mean': np.round(x[:, 0].mean(0), 1).tolist(),
                        'action0_spread': np.round(x[:, 0].std(0), 1).tolist(), 'action19_mean': np.round(x[:, 19].mean(0), 1).tolist()}
        print(backend, out[backend], flush=True)
        del pol
    if len(out) == 2:
        d0 = np.abs(np.array(out['torch']['action0_mean']) - np.array(out['openvino']['action0_mean'])).max()
        d19 = np.abs(np.array(out['torch']['action19_mean']) - np.array(out['openvino']['action19_mean'])).max()
        print(f'max difference of the mean actions: first {d0:.1f}, 20th {d19:.1f} (m100 units)')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
