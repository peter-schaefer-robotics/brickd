"""GRAB+ 10k: PyTorch XPU bf16 vs OpenVINO GPU f32 (and f16 for the record) through the grasp script's Policy, same real
wrist frame + rest pose, 12 chunks each. No arm, no camera."""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path.home()))
import smolvla_grasp_test as g
ck = sys.argv[1]
cal = json.loads((Path.home() / 'so101-lab/calibration/latest_follower_arm.json').read_text())
hand = cv2.cvtColor(cv2.imread(sys.argv[2]), cv2.COLOR_BGR2RGB)
top = np.zeros((720, 1280, 3), np.uint8)
state = g.ss.REST.astype(np.float32)
res = {}
for backend, prec in (('torch', None), ('openvino', 'f32'), ('openvino', 'f16')):
    os.environ['SO101_POLICY_BACKEND'] = backend
    os.environ['SO101_OV_DEVICE'] = 'GPU'
    if prec:
        os.environ['SO101_OV_PRECISION'] = prec
    t = time.time(); pol = g.Policy(ck, 'xpu', cal); load = time.time() - t
    outs, ms = [], []
    for _ in range(13):
        t = time.time(); outs.append(pol.chunk(top, hand, state, g.SIM_PROMPT)); ms.append((time.time() - t) * 1000)
    a = np.array(outs)
    key = backend + (f' GPU {prec}' if prec else ' XPU bf16')
    res[key] = {"device": str(pol.device), "load_s": round(load, 1), "first_ms": round(ms[0]), "median_ms": round(float(np.median(ms[1:]))),
                "p90_ms": round(float(np.percentile(ms[1:], 90))), "a0_mean": np.round(a[:, 0].mean(0), 2).tolist(),
                "a19_mean": np.round(a[:, 19].mean(0), 2).tolist(), "a0_spread": np.round(a[:, 0].std(0), 2).tolist()}
    print(key, json.dumps(res[key]), flush=True)
    del pol
ref = np.array(res['torch XPU bf16']['a19_mean'] + res['torch XPU bf16']['a0_mean'])
for k, v in res.items():
    d = np.abs(np.array(v['a19_mean'] + v['a0_mean']) - ref).max()
    print(f"{k:22s} median {v['median_ms']} ms  max |mean action - torch| {d:.2f} (m100 units; noise spread ~{np.mean(res['torch XPU bf16']['a0_spread']):.2f})")
json.dump(res, open('/tmp/grabplus_ov_bench.json', 'w'), indent=1)
