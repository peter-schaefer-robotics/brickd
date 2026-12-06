"""Same real wrist frame and rest pose through the grasp script's Policy: PyTorch XPU bf16 vs OpenVINO (env). First
actions of 3 chunks each, in the script's m100 units, plus timing. No arm, no camera."""
import os, sys, time, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path.home()))
import smolvla_grasp_test as g
cal = json.loads((Path.home() / 'so101-lab/calibration/latest_follower_arm.json').read_text())
hand = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
top = np.zeros((720, 1280, 3), np.uint8)
state = g.ss.REST.astype(np.float32)
for backend in ('torch', 'openvino'):
    os.environ['SO101_POLICY_BACKEND'] = backend
    t = time.time(); pol = g.Policy(g.checkpoint_path('s4'), 'xpu', cal); load = time.time() - t
    outs, ms = [], []
    for _ in range(6):
        t = time.time(); outs.append(pol.chunk(top, hand, state, g.SIM_PROMPT)); ms.append((time.time() - t) * 1000)
    a = np.array(outs)
    print(f'{backend:9s} on {pol.device}: load {load:.1f} s, chunk {a.shape[1:]}, ms first {ms[0]:.0f} then {np.median(ms[1:]):.0f}; '
          f'action[0] mean {np.round(a[:, 0].mean(0), 1)} spread {np.round(a[:, 0].std(0), 1)}; action[19] mean {np.round(a[:, 19].mean(0), 1)}')
    del pol
