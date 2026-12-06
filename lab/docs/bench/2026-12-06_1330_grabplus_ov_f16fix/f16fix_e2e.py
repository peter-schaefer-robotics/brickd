"""GRAB+: PyTorch XPU bf16 vs OV fixed IR @GPU f16 vs IR @GPU f32 through smolvla_grasp_test.Policy, alternated in one process."""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np
H = Path.home(); sys.path.insert(0, str(H))
os.environ['SO101_POLICY_BACKEND'] = 'openvino'; os.environ['SO101_OV_DEVICE'] = 'GPU'
import smolvla_grasp_test as g
cal = json.loads((H / 'so101-lab/calibration/latest_follower_arm.json').read_text())
hand = cv2.cvtColor(cv2.imread(str(H / 'so101-data/grasp_tests/2026-12-06/122740_t1/p00_hand.jpg')), cv2.COLOR_BGR2RGB)
top = np.zeros((720, 1280, 3), np.uint8); state = g.ss.REST.astype(np.float32)
pols = {}
for key, ck, prec in (('torch XPU bf16', 'grabplus10k_ov_f32', None), ('f16fix GPU f16', 'grabplus10k_ov_f16fix', 'f16'), ('IR GPU f32', 'grabplus10k_ov_f32', 'f32')):
    os.environ['SO101_POLICY_BACKEND'] = 'openvino' if prec else 'torch'
    if prec: os.environ['SO101_OV_PRECISION'] = prec
    pols[key] = g.Policy(str(H / 'so101-models' / ck), 'xpu', cal); print(key, pols[key].device, flush=True)
outs = {k: [] for k in pols}; ms = {k: [] for k in pols}
for rnd in range(16):
    for k in (list(pols) if rnd % 2 == 0 else list(pols)[::-1]):
        t = time.time(); o = pols[k].chunk(top, hand, state, g.SIM_PROMPT); dt = (time.time() - t) * 1000
        if rnd >= 4: outs[k].append(o); ms[k].append(dt)
ref = np.array(outs['torch XPU bf16'])
for k in pols:
    a = np.array(outs[k])
    d = max(np.abs(a[:, :20].mean(0) - ref[:, :20].mean(0)).max(), 0)
    print(json.dumps({'backend': k, 'median_ms': round(float(np.median(ms[k])), 1), 'p10': round(float(np.percentile(ms[k], 10)), 1),
                      'p90': round(float(np.percentile(ms[k], 90)), 1), 'max_abs_diff_mean_first20_vs_torch_m100': round(float(d), 2),
                      'noise_spread_a0': round(float(a[:, 0].std(0).mean()), 2), 'a19_mean': np.round(a[:, 19].mean(0), 2).tolist()}))
