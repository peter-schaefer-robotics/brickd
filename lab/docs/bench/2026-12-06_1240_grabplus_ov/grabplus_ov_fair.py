"""Fair A/B: GRAB+ 10k PyTorch XPU bf16 vs OpenVINO GPU f32, both loaded in ONE process, chunks alternated (same load,
same thermal state), same real wrist frame + rest pose. 4 warm-up rounds, then 20 timed rounds each."""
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
pols = {}
os.environ['SO101_POLICY_BACKEND'] = 'torch'
pols['torch XPU bf16'] = g.Policy(ck, 'xpu', cal)
os.environ.update(SO101_POLICY_BACKEND='openvino', SO101_OV_DEVICE='GPU', SO101_OV_PRECISION='f32')
pols['OpenVINO GPU f32'] = g.Policy(ck, 'xpu', cal)
ms, outs = {k: [] for k in pols}, {k: [] for k in pols}
for rnd in range(24):
    order = list(pols) if rnd % 2 == 0 else list(pols)[::-1]
    for k in order:
        t = time.perf_counter(); a = pols[k].chunk(top, hand, state, g.SIM_PROMPT); dt = 1000 * (time.perf_counter() - t)
        if rnd >= 4:
            ms[k].append(dt); outs[k].append(a)
res = {}
for k in pols:
    a = np.array(outs[k])
    res[k] = {"median_ms": round(float(np.median(ms[k])), 1), "p10_ms": round(float(np.percentile(ms[k], 10)), 1),
              "p90_ms": round(float(np.percentile(ms[k], 90)), 1), "n": len(ms[k]),
              "a_mean": a[:, :20].mean(0), "spread": float(a[:, 0].std(0).mean())}
ref = res['torch XPU bf16']['a_mean']
for k, v in res.items():
    d = float(np.abs(v['a_mean'] - ref).max())
    print(f"{k:18s} median {v['median_ms']} ms (p10 {v['p10_ms']}, p90 {v['p90_ms']}, n {v['n']}); max |mean action (first 20 steps) - torch| {d:.2f}; noise spread {v['spread']:.2f}")
