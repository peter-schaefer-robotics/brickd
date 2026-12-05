import sys; sys.path.insert(0, '<repo>/so101-lab')
import json, sys, numpy as np
from src.sim.env import SO101Env
from src.control.run_sim import SimExecutor
e = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
e.reset(seed=1, options={"task": 4, "brick_count": 1})
t = SimExecutor(e, "classical_ik").teacher
print("base body pos", e.model.body("base").pos if "base" in [e.model.body(i).name for i in range(e.model.nbody)] else "?", file=sys.stderr)
res = []
for x in np.arange(0.0, 0.50, 0.02):
    for y in np.arange(-0.46, 0.461, 0.02):
        ok = {}
        for z in (0.035, 0.09):          # release over the table / hover-transport height
            p = np.array([x, y, z]); good = False
            for vw in (.10, .03):
                q, cost = t.solve(p, None, vertical_weight=vw)
                if t.position_error(q, p) < .008 and not t.self_collides(q): good = True; break
            ok[z] = good
        res.append([round(float(x), 3), round(float(y), 3), ok[0.035], ok[0.09]])
json.dump(res, open(sys.argv[1], "w"))
r = np.array([[a, b] for a, b, p, h in res if p and h])
d = np.hypot(r[:, 0], r[:, 1]); ang = np.degrees(np.arctan2(r[:, 1], r[:, 0]))
print(f"reachable points {len(r)}/{len(res)}; radius {d.min():.3f}-{d.max():.3f} m; angle {ang.min():.0f}..{ang.max():.0f} deg")
for rad in (0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40):
    sel = np.abs(d - rad) < 0.012
    if sel.any(): print(f"  r~{rad:.2f}: angle {ang[sel].min():.0f}..{ang[sel].max():.0f} deg ({sel.sum()} pts)")
