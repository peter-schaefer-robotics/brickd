"""Executors for compiled orchestrator tasks.

``SimIKExecutor`` runs a chain in MuJoCo with the classical IK teacher for picks and drop-offs (a stand-in until the
VLA skills are wired in) and the scripted IK inspection routines. The inspection score comes from a pluggable scorer
(``scorer.score(crop) -> (score, heatmap)``, e.g. ``inspection.AnomalibScorer``); with ``scorer=None`` a sim-truth
stub scores each frame from segmentation (defect mark visible -> 0.9, else 0.1) so the Gemma loop can be exercised
before the real inspection backend (owner 2026-12-05: Anomalib comes later with the 6-DoF tracking).
``ScriptedExecutor`` replays canned inspection reports (tests, UI work without MuJoCo).

Executor interface (all return plain dicts that go straight back to Gemma):
    pick(task) / place(task) -> {"ok": bool, "detail": str}
    investigate(brick_id, brick_source, version, extra_frames=0) -> inspection report (see inspection.py)
    refresh(ids)  update positions / in_goal of the frozen IDs after the scene changed
"""
from __future__ import annotations

import numpy as np

from src.orchestrator.commands import INVESTIGATE_ROUTINES
from src.orchestrator.inspection import InspectionLog

FACE_NAMES = {("roll", 1): "side_a", ("roll", -1): "side_b", ("tilt", 1): "top", ("tilt", -1): "bottom"}


class SimIKExecutor:
    def __init__(self, env, scorer, *, clean=0.35, reject=0.65, frames_per_view=3):
        from src.control.run_sim import SimExecutor

        self.e = env
        self.sim = SimExecutor(env, "classical_ik")
        self.t = self.sim.teacher
        self.scorer = scorer
        self.clean, self.reject, self.frames_per_view = clean, reject, frames_per_view
        self.logs: dict[str, InspectionLog] = {}
        self.held: str | None = None          # simulator name of the brick in the gripper
        self.lift_ref: dict[str, float] = {}

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _brick(self, name):
        return next(b for b in self.e.rnd.bricks if b.name == name)

    def holding(self, name=None, lift=0.03) -> bool:
        name = name or self.held
        return bool(name) and len(self.t.contacts(name)) == 2 and \
            self.e.brick_position(name)[2] > self.lift_ref.get(name, 0.0) + lift

    # ---- skills -----------------------------------------------------------------------------------------------
    def pick(self, task) -> dict:
        """Scripted grasp with the teacher's own grasp logic (yaw choice, jaw pre-shape, roll branch, grasp depth)."""
        from src.sim.duplo import grasp_dz

        e, t, c = self.e, self.t, self.e.cfg
        cfg, closed = c["teacher"], c["robot"]["closed"]
        name = task["brick_source"]
        brick = self._brick(name)
        self.lift_ref[name] = float(e.brick_position(name)[2])
        grasp_open = float(cfg.get("grasp_open", c["robot"]["open"]))
        for attempt in range(2):   # one regrasp from a fresh measurement, like an operator would retry
            p = e.brick_position(name)
            yaw = t.grasp_yaw(brick, p, t.grasp_target_yaw(brick), grasp_open, cfg["approach_height"])
            hover = p + [0, 0, cfg["approach_height"]]
            grasp = p + [0, 0, grasp_dz(brick.kind)]
            t.roll_hint = t.grasp_roll_branch(grasp, hover, yaw)
            if not t.approach(hover, yaw, grasp_open, p) and not any(
                    t.approach(goal, angle, grasp_open, p, vertical_weight=.015)
                    for goal, angle in ((p + [0, 0, .035], yaw), (hover, None), (p + [0, 0, .035], None))):
                return {"ok": False, "detail": "approach pose unreachable"}
            if not t.follow_line(grasp, yaw, grasp_open, vertical_weight=.055, speed=cfg.get("descent_speed")):
                return {"ok": False, "detail": "descent to the brick failed"}
            t.close_on(brick, closed)
            if len(t.contacts(name)) == 2:
                break
            q = t.command()
            q[-1] = grasp_open
            t.hold(q, 10)
            t.follow_line(e.xyz + [0, 0, .04], yaw, grasp_open, vertical_weight=.035)
        if len(t.contacts(name)) < 2:
            return {"ok": False, "detail": "no bilateral jaw contact after a regrasp"}
        t.follow_line(e.xyz + [0, 0, .056], yaw, closed, vertical_weight=.035)
        if not self.holding(name, .045):
            return {"ok": False, "detail": "brick not lifted (slipped)"}
        self.held = name
        return {"ok": True, "detail": f"holding {task['brick']}, lifted "
                f"{1000 * (e.brick_position(name)[2] - self.lift_ref[name]):.0f} mm"}

    def place(self, task) -> dict:
        e, t, c = self.e, self.t, self.e.cfg
        opened, closed = c["robot"]["open"], c["robot"]["closed"]
        name = task["brick_source"]
        if not self.holding(name, .02):
            return {"ok": False, "detail": f"{task['brick']} is not in the gripper"}
        x, y = task["goal_xyz"][:2]
        support = 0.0
        if task.get("goal_source"):
            spec = e.rnd.bin_specs.get(task["goal_source"], {})
            support = float(e.bin_position(task["goal_source"])[2] + spec.get("rim", .03))
        release = support + float(self._brick(name).size[2]) / 2 + .012
        high = max(c["teacher"]["transport_height"], release + .012)
        if not t.move([x, y, high], None, closed, vertical_weight=.008) or \
                not t.move([x, y, release], None, closed, vertical_weight=.008):
            return {"ok": False, "detail": "drop-off pose unreachable"}
        t.release(self._brick(name), opened, gentle=True)
        self.held = None
        self.sim.retreat()
        if task.get("goal_source"):
            ok = e.settled_in_bin(name, task["goal_source"])
            return {"ok": bool(ok), "detail": f"{'resting in' if ok else 'missed'} {task['goal']}"}
        pos = e.brick_position(name)
        off = float(np.linalg.norm(pos[:2] - np.asarray(task["goal_xyz"][:2])))
        return {"ok": off < .04 and pos[2] < .03, "detail": f"on the table {1000 * off:.0f} mm from the {task['goal']} centre"}

    def investigate(self, brick_id, brick_source, version=1, extra_frames=0) -> dict:
        """IK inspection routine + the scorer on every sharp inspect-camera frame; evidence accumulates per brick."""
        from src.perception.anomaly import crop_roi
        from src.perception.detector import GTDetector

        e, t, c = self.e, self.t, self.e.cfg
        closed = c["robot"]["closed"]
        routine = INVESTIGATE_ROUTINES[version]
        log = self.logs.setdefault(brick_source, InspectionLog(brick_id, self.clean, self.reject))
        if not self.holding(brick_source, .025):
            return {"brick": brick_id, "verdict": "error", "reason": "brick is not in the gripper"}
        point = np.asarray(c["teacher"].get("inspection_point", [.346, .025, .108]), float)
        held = lambda: self.holding(brick_source, .025)  # noqa: E731
        if not self.sim._move_to_inspection(point, closed, held):
            return {"brick": brick_id, "verdict": "error", "reason": "brick lost on the way to the inspection camera"}
        base = t.command()
        base[-1] = closed
        cfg = c["teacher"]
        detector = GTDetector(e.model)
        views = [("roll", 4, a) for a in routine["roll_rad"]] + [("tilt", 3, a) for a in routine["tilt_rad"]]
        for kind, joint, angle in views:
            q = base.copy()
            q[joint] = np.clip(base[joint] + angle, *e.limits[joint])
            if not self.sim._inspection_motion(q, cfg.get("inspection_roll_speed", 1.65), held,
                                               settle_frames=cfg.get("inspection_settle_frames", 4)):
                break
            face = FACE_NAMES[kind, 1 if angle > 0 else -1]
            for _ in range(self.frames_per_view + extra_frames):
                rgb, _, seg, _, _ = e.camera("inspect")
                mask = next((d.mask for d in detector.detect(seg) if d.label == brick_source), None)
                if mask is None or not mask.any():
                    log.rejected.append((f"{face}@v{version}", "brick not visible"))
                else:
                    scorer = self.scorer or _SimTruthScorer(e, seg, brick_source)
                    log.add(face, crop_roi(rgb, mask), scorer, view=f"{face}@v{version}")
                self.sim._inspection_motion(q, 1.0, held, settle_frames=2)   # new frame (sensor noise, tiny sway)
        self.sim._inspection_motion(base, cfg.get("inspection_roll_speed", 1.65), held, settle_frames=2)
        report = log.report(routine["name"], getattr(self.scorer, "name", _SimTruthScorer.name))
        if not held():
            report["lost"] = True
            report["warning"] = "the brick slipped out of the gripper during the inspection"
            self.held = None
        return report

    def refresh(self, ids):
        by_source = {g.source_id: g.id for g in ids.goals}
        for b in ids.bricks:
            b.xyz = self.e.brick_position(b.source_id)
            b.quadrant = ids.grid.locate(b.xyz)
            b.in_goal = next((by_source[d] for d in self.e.rnd.bins if self.e.in_bin(b.source_id, d)), None)


class _SimTruthScorer:
    """Placeholder inspection backend (sim only, never hardware): defect-mark pixels visible in this frame."""
    name = "sim-truth stub (segmentation, not a model)"

    def __init__(self, env, seg, brick_source):
        import mujoco as mj

        marks = [g for g in range(env.model.ngeom) if (env.model.geom(g).name or "").startswith(brick_source + "_mark")]
        self.visible = int(np.count_nonzero(np.isin(seg[..., 0], marks) & (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)))) if marks else 0

    def score(self, crop):
        return (0.9 if self.visible >= 8 else 0.1), None


class ScriptedExecutor:
    """No physics: every skill succeeds, investigations return the queued reports in order."""

    def __init__(self, reports=()):
        self.reports = list(reports)
        self.calls = []

    def pick(self, task):
        self.calls.append(("pick", task["brick"]))
        return {"ok": True, "detail": f"holding {task['brick']}"}

    def place(self, task):
        self.calls.append(("place", task["brick"], task["goal"]))
        return {"ok": True, "detail": f"dropped at {task['goal']}"}

    def investigate(self, brick_id, brick_source, version=1, extra_frames=0):
        self.calls.append(("investigate", brick_id, version, extra_frames))
        if not self.reports:
            return {"brick": brick_id, "verdict": "error", "reason": "no scripted report left"}
        return {"brick": brick_id, **self.reports.pop(0)}

    def refresh(self, ids):
        pass
