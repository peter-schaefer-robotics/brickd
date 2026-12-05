"""Flow test of smolvla_grasp_test.main() on the robot laptop without touching the arm or the cameras: fake arm (FK only, a brick stops the jaws at 17 when
closed low), recorded camera pictures, a fake policy (grasp: down to 0.5 cm, then close; release: open).

    ~/so101-vla-env/bin/python ~/grasp_flow_test.py close brick 2 --sort        # grasps, carries, releases
    ~/so101-vla-env/bin/python ~/grasp_flow_test.py noclose nobrick 4 --sort    # misses, rescue close, retries
    ~/so101-vla-env/bin/python ~/grasp_flow_test.py close brick 2 --sort --scripted
"""
import sys, types, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, '~')
import station_shots as ss
import ik_start as iks
import smolvla_grasp_test as g
from so101_real_deploy import SafetyKinematics
H = Path.home()
meta = json.loads((H / 'so101-data/stills/top_2026-12-05/meta.json').read_text())['intrinsics']
K720 = np.array([[meta['fx'], 0, meta['cx']], [0, meta['fy'], meta['cy']], [0, 0, 1.]]); f = 1.5 * 4 / 9
K640 = np.array([[meta['fx'] * f, 0, (meta['cx'] * 1.5 - 240) * 4 / 9], [0, meta['fy'] * f, meta['cy'] * f], [0, 0, 1.]])
iks.color_intrinsics = lambda pipe, w=None, h=None: K720 if w is None else K640
ARM = {}
class FakeBus:
    def __init__(self, arm): self.arm, self.ser = arm, types.SimpleNamespace(close=lambda: None)
    def write_goal_positions_ticks(self, t): self.arm.t = np.asarray(t, float).copy()
    def read_positions_ticks(self): return self.arm.present()
    def disable_torque_all(self): pass
    def enable_torque_all(self): pass
    def set_torque_limit_pct(self, pct): pass
class FakeArm(ss.Arm):
    def __init__(self, a):
        self.kin = SafetyKinematics(a.xml, a.calib, floor_z_m=0.005)
        self.a, self.torque, self.holding = a, False, False
        self.t = self.kin.m100_to_ticks(np.asarray(ss.REST, float)); self.cmd = self.t.copy(); self.bus = FakeBus(self)
        ARM['arm'] = self
    def torque_on(self):
        self.cmd = self.present().copy(); self.torque = True
    def present(self):
        t = self.t.copy(); m = self.kin.ticks_to_m100(t); z = self.kin.fk_xyz(t)[2] * 100
        if m[5] < 17 and (z < 2.5 or self.holding):
            self.holding = MODE['brick']
            if self.holding:
                m[5] = 17.0
        elif m[5] > 25:
            self.holding = False
        return self.kin.m100_to_ticks(m)
class FakeCams:
    def __init__(self):
        self.top = cv2.cvtColor(cv2.imread(str(H / 'so101-data/stills/top_2026-12-05/0010_color.png')), cv2.COLOR_BGR2RGB)
        self.hand = cv2.cvtColor(cv2.imread(str(H / 'so101-data/grasp_tests/2026-12-05/214906_t1/p00_hand.jpg')), cv2.COLOR_BGR2RGB)
        self.pipe, self.hand_age_ms = None, 30
    def grab(self): return self.top.copy(), self.hand.copy()
    def close(self): pass
class FakePolicy:
    def __init__(self, path, device, cal):
        self.sim, self.device, self.bf16, self.cal = True, 'cpu', False, cal
        self.cfg, self.keys, self.hw = types.SimpleNamespace(type='fake'), [None, 'hand'], {}
    def chunk(self, top, hand, state, prompt):
        arm = ARM['arm']; ik = iks.IK(arm.kin); st = np.asarray(state, float); t0 = arm.kin.m100_to_ticks(st)
        pos, R = ik.pose(t0); acts = []
        if 'grasp' in prompt and MODE['close']:
            for k in range(50):
                z = max(0.005, pos[2] - 0.002 * (k + 1))
                q, _ = ik.solve(np.r_[pos[:2], z], R[:, 2], t0, iterations=40); m = arm.kin.ticks_to_m100(q)
                m[5] = 32.0 if z > 0.008 else 5.0
                acts.append(m)
        elif 'grasp' in prompt:  # hovers low, never closes (a late/no-close miss)
            for k in range(50):
                z = max(0.01, pos[2] - 0.002 * (k + 1))
                q, _ = ik.solve(np.r_[pos[:2], z], R[:, 2], t0, iterations=40); m = arm.kin.ticks_to_m100(q); m[5] = 32.0
                acts.append(m)
        else:  # release: open
            for k in range(50):
                m = st.copy(); m[5] = 40.0; acts.append(m)
        return np.array(acts, np.float32)
MODE = dict(close=sys.argv[1] == 'close', brick=sys.argv[2] == 'brick')
g.ss.Arm, g.Cameras, g.Policy = FakeArm, FakeCams, FakePolicy
g.checkpoint_path = lambda n: str(H / 'so101-models/peter_smolvla_sim_grasp_release_v4')
sys.argv = ['grasp', '-c', 's4', '--go', '--trials', sys.argv[3], '--view-port', '0', '--hz', '120',
            '--log', '/tmp/flowtest/2026-12-05.csv'] + sys.argv[4:]
Path('/tmp/flowtest').mkdir(exist_ok=True)
g.main()
