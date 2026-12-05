"""Shadow-run the runtime safety watchdog over teacher demonstrations.

Data generation runs the teacher without the watchdog; at runtime every VLA command goes through it.
If the watchdog rejects motions the teacher demonstrates (low grasps of flat plates, squeeze load on a
flex gripper, tilted tables...), a well-trained policy is stopped anyway. This logs every check the
watchdog *would* have tripped, plus the margins, without ever interrupting the teacher.

    python -m src.eval.guard_audit --seeds 40 --gripper flex --out audit.json
"""
import argparse, json
from collections import Counter
import numpy as np


class ShadowGuard:
    def __init__(self, guard):
        self.g = guard; self.robot = guard.robot; self.faults = Counter(); self.onsets = []; self.active = None
        self.z_min = np.inf; self.err_max = np.zeros(5); self.load_max = np.zeros(5); self.clipped = 0; self.ticks = 0; self.clip_max = 0.; self.trace = []
    def step(self, obs, q):
        from src.control.safety_watchdog import SafetyFault
        st = np.asarray(obs.state, float); self.ticks += 1
        self.z_min = min(self.z_min, float(obs.xyz[2])); self.trace.append(np.r_[obs.xyz[2], abs(st[6:11]), abs(st[12:17])].astype(np.float32))
        self.err_max = np.maximum(self.err_max, abs(st[6:11])); self.load_max = np.maximum(self.load_max, abs(st[12:17]))
        try:
            cmd = self.g.step(obs, q)
            d = float(np.max(abs(np.asarray(cmd) - np.asarray(q))))
            if d > 1e-6: self.clipped += 1; self.clip_max = max(self.clip_max, d)
            self.active = None
        except SafetyFault as exc:
            reason = str(exc); self.g.stalls = 0
            if reason != self.active: self.faults[reason] += 1; self.onsets.append(reason)
            self.active = reason
        return q  # never alter or stop the teacher


def audit(seeds, gripper='flex', profile='full_dr', tasks=(2, 3, 4), start=5000):
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher, IK
    from src.control.robot_interface import SimRobot
    from src.control.safety_watchdog import Watchdog
    import mujoco as mj
    rows = []; traces = []
    for i in range(seeds):
        seed = start + i; task = tasks[i % len(tasks)]
        e = SO101Env(dr_profile=profile, gripper_model=gripper, render=False)
        try:
            obs, _ = e.reset(seed=seed, options={'task': task})
            robot = SimRobot(e); robot.connect(); ik = IK(e)
            def fk(q, ik=ik, e=e):
                ik.d.qpos[e.qidx] = q; mj.mj_forward(e.model, ik.d); return ik.d.site_xpos[e.site].copy()
            shadow = ShadowGuard(Watchdog(robot, e.limits, fk))
            t = Teacher(e, phase_mode='vla'); t.watchdog = shadow; t.obs = obs
            res = t.run(obs, record=False, task=task)
            rows.append({'seed': seed, 'task': task, 'kind': next((b.kind for b in e.rnd.bricks), None), 'success': bool(res.success),
                         'reason': res.reason, 'faults': dict(shadow.faults), 'z_min': shadow.z_min, 'err_max': shadow.err_max.round(3).tolist(),
                         'load_max': shadow.load_max.round(3).tolist(), 'clipped_frac': shadow.clipped / max(shadow.ticks, 1), 'clip_max': shadow.clip_max})
            traces.append(np.asarray(shadow.trace))
        finally: e.close()
    ok = [r for r in rows if r['success']]
    summary = {'rollouts': len(rows), 'teacher_success': len(ok),
               'successful_with_any_fault': sum(bool(r['faults']) for r in ok),
               'fault_counts_in_successes': dict(sum((Counter(r['faults']) for r in ok), Counter())),
               'z_min_p01': float(np.quantile([r['z_min'] for r in ok], .01)) if ok else None,
               'err_max_p99': np.quantile([r['err_max'] for r in ok], .99, axis=0).round(3).tolist() if ok else None,
               'load_max_p99': np.quantile([r['load_max'] for r in ok], .99, axis=0).round(3).tolist() if ok else None,
               'clipped_frac_mean': float(np.mean([r['clipped_frac'] for r in ok])) if ok else None}
    return summary, rows, traces


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=40); p.add_argument('--start', type=int, default=5000)
    p.add_argument('--gripper', choices=['rigid', 'flex'], default='flex'); p.add_argument('--profile', default='full_dr')
    p.add_argument('--out')
    a = p.parse_args(); summary, rows, traces = audit(a.seeds, a.gripper, a.profile, start=a.start)
    print(json.dumps(summary, indent=1))
    by_kind = {}
    for r in rows: by_kind.setdefault(r['kind'], Counter()).update(r['faults'])
    print(json.dumps({k: dict(v) for k, v in by_kind.items()}, indent=1))
    if a.out:
        open(a.out, 'w').write(json.dumps({'summary': summary, 'rows': rows}, indent=1))
        np.savez_compressed(a.out.replace('.json', '_traces.npz'), *traces)
