"""How is the target brick being held? Per-step contact probe for teacher and policy rollouts.

"Lifted >= 30 mm" also counts a brick that hangs on one jaw, is wedged by its studs or is speared against
the table (owner 2026-12-05: "stabs bricks like a fork"). The probe classifies every frame with jaw contact:

* ``clamp``    both jaws press on the brick's side faces with opposing normals (the grasp we want)
* ``stud``     a jaw holds the brick by a stud (jaw tip between / against the studs)
* ``top``      a jaw presses on the top or bottom face (contact normal mostly vertical in the brick frame)
* ``one_jaw``  only one jaw touches the brick
* ``other``    both jaws touch side faces, but not opposing ones (corner / diagonal wedge)
* ``no_jaw``   no jaw touches it (it rides on another link)

Carried frames run from the first frame the brick is 8 mm up to the last frame a jaw still touches it.
It also logs where the gripper is relative to the brick (TCP frame: x approach, y finger width, z closing axis),
so a miss can be read as "N mm off along the closing axis" = a jaw came down on the brick instead of beside it.

Usage: ``probe = GraspProbe(env, brick_name)``, ``probe.step()`` after every ``env.step``, ``probe.summary()``.
"""
from __future__ import annotations

import mujoco as mj
import numpy as np

CARRY_M = 0.008        # brick counts as carried above this height over its start
NEAR_M = 0.04          # TCP within this horizontal distance of the brick = "at the brick"
MODES = ("clamp", "stud", "top", "one_jaw", "other", "no_jaw")


class GraspProbe:
    def __init__(self, env, target: str):
        self.e = env
        m = env.model
        self.bid = m.body(target).id
        self.stud_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bid and "_stud" in (m.geom(g).name or "")}
        self.root = m.body("base").id
        self.z0 = float(env.data.xpos[self.bid][2])
        self.R0 = env.data.xmat[self.bid].reshape(3, 3).copy()
        self.rows: list[dict] = []

    def step(self) -> dict:
        e, m, d = self.e, self.e.model, self.e.data
        pos, R = d.xpos[self.bid], d.xmat[self.bid].reshape(3, 3)
        jaws: dict[str, list] = {}
        other_links, depth, force = set(), 0.0, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if self.bid not in (b1, b2):
                continue
            # Contact normal points from geom1 to geom2; keep it pointing from the brick towards the robot.
            robot, geom, sign = (b2, c.geom1, 1.0) if b1 == self.bid else (b1, c.geom2, -1.0)
            if m.body_rootid[robot] != self.root:
                continue
            if robot not in e.jaw_bodies:
                other_links.add(m.body(robot).name)
                continue
            mj.mj_contactForce(m, d, i, force)
            jaws.setdefault(e.jaw_bodies[robot], []).append(
                (R.T @ (c.pos - pos), R.T @ (sign * c.frame[:3]), geom in self.stud_geoms, float(force[0])))
            depth = max(depth, float(-c.dist))
        tcp, Rt = d.site_xpos[e.site], d.site_xmat[e.site].reshape(3, 3)
        closing, short = Rt[:, 2][:2], R[:, 1][:2]
        yaw = np.degrees(np.arctan2(closing[1], closing[0]) - np.arctan2(short[1], short[0]))
        row = {
            "lift": float(pos[2]) - self.z0,
            "jaws": len(jaws),
            "depth": depth,
            "tilt": float(np.degrees(np.arccos(np.clip(abs(R[:, 2] @ self.R0[:, 2]), -1, 1)))),
            "grip": float(e.q[5]),
            "mode": self._mode(jaws),
            "links": sorted(other_links),
            "force": max((f for cs in jaws.values() for *_, f in cs), default=0.0),
            "rel": Rt.T @ (pos - tcp),                       # brick centre in the TCP frame
            "dist_xy": float(np.linalg.norm((pos - tcp)[:2])),
            "tcp_z": float(tcp[2]),
            "yaw": float((yaw + 90) % 180 - 90),             # closing axis vs the brick's short axis
            # Strongest contact per jaw: [x, y, z, nx, ny, nz (brick frame), on_stud, force]
            "contacts": {j: [*np.round(c[0], 4).tolist(), *np.round(c[1], 2).tolist(), int(c[2]), round(c[3], 2)]
                         for j, c in ((j, max(cs, key=lambda c: c[3])) for j, cs in jaws.items())},
        }
        self.rows.append(row)
        return row

    @staticmethod
    def _mode(jaws: dict) -> str:
        if not jaws:
            return "no_jaw"
        normals = []
        for contacts in jaws.values():
            _, normal, on_stud, _ = max(contacts, key=lambda c: c[3])   # the strongest contact decides
            if on_stud:
                return "stud"
            if abs(normal[2]) >= 0.5:
                return "top"
            normals.append(normal)
        if len(jaws) < 2:
            return "one_jaw"
        return "clamp" if float(normals[0] @ normals[1]) <= -0.5 else "other"

    def raw(self) -> list:
        """Compact per-frame rows for offline re-analysis: [lift mm, mode, grip rad, rel x/y/z mm, yaw deg, tcp z mm, contacts]."""
        return [[round(r["lift"] * 1000, 1), MODES.index(r["mode"]), round(r["grip"], 3),
                 *np.round(r["rel"] * 1000, 1).tolist(), round(r["yaw"], 1), round(r["tcp_z"] * 1000, 1), r["contacts"] or 0]
                for r in self.rows]

    def summary(self) -> dict:
        rows = self.rows
        first = next((i for i, r in enumerate(rows) if r["lift"] >= CARRY_M), None)
        before = rows if first is None else rows[:first]
        out = {"max_lift_mm": round(1000 * max((r["lift"] for r in rows), default=0.0), 1)}
        # Where the gripper was at the bottom of its (last) descent onto the brick, before any lift.
        near = [r for r in before if r["dist_xy"] <= NEAR_M]
        if near:
            low = min(near, key=lambda r: r["tcp_z"])
            out["bottom"] = {"closing_mm": round(float(low["rel"][2]) * 1000, 1), "width_mm": round(float(low["rel"][1]) * 1000, 1),
                             "depth_mm": round(float(low["rel"][0]) * 1000, 1), "yaw_deg": round(low["yaw"], 1)}
        touched = [r["mode"] for r in before if r["jaws"]]
        out["pre_lift_contact_frames"] = {k: touched.count(k) for k in MODES if touched.count(k)}
        out["pre_lift_max_force_n"] = round(max((r["force"] for r in before), default=0.0), 2)
        if first is None:
            return {**out, "carry_frames": 0, "mode": None}
        held = [i for i, r in enumerate(rows) if r["jaws"]]
        carried = [r for r in rows[first:(held[-1] if held else first) + 1] if r["lift"] >= CARRY_M] or [rows[first]]
        share = {k: round(sum(r["mode"] == k for r in carried) / len(carried), 3) for k in MODES}
        # Deepest jaw-brick penetration from just before the lift on (a spear shows up before the brick rises).
        window = rows[max(0, first - 20):]
        return {
            **out,
            "carry_frames": len(carried),
            "mode": max(share, key=share.get),
            "share": share,
            "clamp_frac": share["clamp"],
            "max_depth_mm": round(1000 * max(r["depth"] for r in window), 2),
            "max_tilt_deg": round(max(r["tilt"] for r in carried), 1),
            "grip_rad_at_lift": round(rows[first]["grip"], 3),
            "max_force_n": round(max(r["force"] for r in window), 2),
            "other_links": sorted({name for r in carried for name in r["links"]}),
        }
