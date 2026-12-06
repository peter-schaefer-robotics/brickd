"""Capture a fixed preprocessed feed (+fixed noise) and the GPU f32 IR output as reference."""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path.home()))
os.environ['SO101_POLICY_BACKEND'] = 'openvino'; os.environ['SO101_OV_DEVICE'] = 'GPU'; os.environ['SO101_OV_PRECISION'] = 'f32'
import smolvla_grasp_test as g
ck = str(Path.home() / 'so101-models/grabplus10k_ov_f32')
cal = json.loads((Path.home() / 'so101-lab/calibration/latest_follower_arm.json').read_text())
hand = cv2.cvtColor(cv2.imread(str(Path.home() / 'so101-data/grasp_tests/2026-12-06/122740_t1/p00_hand.jpg')), cv2.COLOR_BGR2RGB)
top = np.zeros((720, 1280, 3), np.uint8)
state = g.ss.REST.astype(np.float32)
pol = g.Policy(ck, 'xpu', cal)
cap = {}
orig = pol.ov.infer
def spy(feed):
    cap.update({k: np.asarray(v).copy() for k, v in feed.items()}); return orig(feed)
pol.ov.infer = spy
pol.chunk(top, hand, state, g.SIM_PROMPT)
rng = np.random.default_rng(0)
noises = [rng.standard_normal(cap['flow_noise'].shape).astype(np.float32) for _ in range(4)]
refs = []
for n in noises:
    f = dict(cap); f['flow_noise'] = n
    refs.append(np.asarray(orig(f)[0]).copy())
out = Path.home() / 'so101-bench/f16fix'; out.mkdir(exist_ok=True)
np.savez(out / 'feed.npz', **{k: v for k, v in cap.items() if k != 'flow_noise'}, noises=np.stack(noises), ref_gpu_f32=np.stack(refs))
print({k: (v.shape, v.dtype) for k, v in cap.items()}, np.stack(refs).shape, float(np.abs(refs[0]).max()))
