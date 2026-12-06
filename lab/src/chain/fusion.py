"""IK + VLA fusion: every move is first tried in a physics twin of the real table, and only an attempt that reached
its goal there is played on the real arm.

    fusion = Fusion(on_frame, on_report, should_stop)
    plan = fusion.rehearse_pick(world, q, task, vla=(policy, "pi05/pi05_deploy_003939"))
    if plan.ok: rig plays plan.q (joint targets, model radians, one row per 30 Hz control step)
    plan = fusion.rehearse_place(task)        # continues in the twin the executed pick left behind

The twin is the training simulator (SO101Env) built from what the real top camera tracks: every brick with its
catalogue kind, training colour, position and yaw; every plate at its measured size (src/sim/randomizer.py
`scene_spec`, src/sim/twin_render.py for cameras and look). The arm starts at the real joint angles.

Physics runs the training profile (full_dr, real servo mode, one fixed seed, cameras at the measured real poses):
the twin predicts what a command does with a realistic, constant servo error.

A pick rung tries, in order, until one reaches its goal in the twin:
  1. the VLA, closed loop on the twin's renders (the views, units and prompt of its training, sim_vla.py), up to
     `samples` times (pi0.5 and SmolVLA sample their chunks, so each try differs);
  2. the scripted IK teacher of the training data (src/orchestrator/executor.py SimIKExecutor), if `ik_fallback`.
Reached = the target brick held between both jaws and lifted, no other brick pushed more than KNOCK_MM, the tool
never under the table. Every attempt is recorded (twin frames every `frame_every` steps, the joint targets, the
numbers) for the page; the winner's targets go to the real arm, in "approve" mode only after the operator says so.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger("chain.fusion")

KNOCK_MM = 20.0          # another brick pushed further than this in the twin vetoes the attempt
TABLE_MM = -3.0          # gripperframe lower than this (mm) vetoes the attempt: the tool went into the table
LIFT_MM = 20.0           # the target brick must rise this much between the jaws
EXTRA_LIFT_M = 0.04      # after a VLA pick, the twin lifts on by this, so the real watchdog sees a clear lift
HOLD_STEPS = 12          # rows of the last target appended to a plan: the servos catch up before the check
KALAS_RIM_M = 0.028      # real plate (IKEA KALAS): rim height above the table
# Where the real table lies in the real arm's FK frame (14:12 calibration + zero offsets), metres. The twin raises
# its arm base by -TABLE_Z so that its joint angles at a grasp match the real ones. Default 0 = the training
# geometry. Measured 2026-12-05 (SmolVLA smolvla_deploy_015000 in the twin, same table, 2 tries each): table at 0
# -> picked on the first try (178 steps, 55 mm lift); arm base raised 25 mm -> no pick, closest 32 mm. The
# colleague's twin (so101-twin policy_view.py) also finds the arm reaching the real table at z ~ 0 with its joint
# offsets. RealIKTeacher.GRASP_Z (-8 mm) would argue for -25 mm: check with the Aim button / a dry run, then set
# rehearsal table_z_mm on the page.
TABLE_Z = 0.0
DEFAULT_KIND = "brick_2x2"


class Stop(Exception):
    """The operator pressed STOP during a rehearsal."""


@dataclass
class Attempt:
    id: int
    phase: str                       # pick | place
    strategy: str                    # "vla <ckpt> #k" | "ik"
    brick: str = ""
    goal: str | None = None
    ok: bool = False
    detail: str = ""
    veto: str = ""
    steps: int = 0
    ms: float = 0.0
    lift_mm: float = 0.0
    min_dist_mm: float | None = None
    knocked: dict = field(default_factory=dict)
    min_tcp_mm: float = 1e9
    status: str = "rehearsing"       # rehearsing | reached | failed | waiting | approved | rejected | executed | real_ok | real_failed
    real: str = ""
    t: float = field(default_factory=time.time)
    q: list = field(default_factory=list, repr=False)
    frames: list = field(default_factory=list, repr=False)

    def to_json(self) -> dict:
        return {"id": self.id, "phase": self.phase, "strategy": self.strategy, "brick": self.brick, "goal": self.goal,
                "ok": self.ok, "detail": self.detail, "veto": self.veto, "steps": self.steps, "ms": round(self.ms),
                "lift_mm": round(self.lift_mm, 1), "min_dist_mm": self.min_dist_mm,
                "knocked": {k: round(v, 1) for k, v in self.knocked.items()},
                "min_tcp_mm": None if self.min_tcp_mm > 1e8 else round(self.min_tcp_mm, 1),
                "status": self.status, "real": self.real, "t": round(self.t, 2), "frames": len(self.frames),
                "plan_steps": len(self.q)}


@dataclass
class Plan:
    ok: bool
    detail: str
    attempt: Attempt | None = None

    @property
    def q(self) -> np.ndarray:
        return np.asarray(self.attempt.q if self.attempt else [], float)


def _yaw(b: dict) -> float:
    if b.get("yaw_rad") is not None:
        return float(b["yaw_rad"])
    w, x, y, z = (list(b.get("quat") or [1, 0, 0, 0]) + [0, 0, 0])[:4]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _kind(kind: str | None) -> str:
    from src.sim.duplo import SHAPES
    from src.sim.twin_render import KIND_PROXY
    k = KIND_PROXY.get(kind or "", kind or "")
    return k if k in SHAPES else DEFAULT_KIND


def _color(name) -> tuple[str, list]:
    from src.sim.twin_render import TRAIN_COLORS, train_color
    try:
        return train_color(name if name in TRAIN_COLORS or not isinstance(name, str) else name)
    except (ValueError, TypeError):
        return "orange", list(TRAIN_COLORS["orange"])


def spec_from_world(world: dict) -> tuple[dict, list, list]:
    """Perception world (twin message v1) -> (scene_spec, brick rows, bin rows). Held bricks are left out: a
    rehearsal starts with empty jaws. Rows keep the chain's names so a task can be matched to twin bodies."""
    bricks, bins = [], []
    for b in world.get("bricks", []):
        if b.get("held"):
            continue
        name, rgb = _color(b.get("color_name") or "")
        bricks.append({"name": b.get("name"), "xy": [float(b["pos"][0]), float(b["pos"][1])], "yaw": _yaw(b),
                       "kind": _kind(b.get("kind")), "color_name": name, "color": rgb})
    for g in world.get("bins", []):
        radius = float(g.get("radius") or 0.095)
        rim = float(g.get("rim") or KALAS_RIM_M)
        bins.append({"name": g.get("name"), "xy": [float(g["pos"][0]), float(g["pos"][1])], "kind": "plate",
                     "radius": max(radius - 0.004, 0.005), "rim": max(rim - 0.004, 0.0005),
                     "color": [0.85, 0.85, 0.85]})
    spec = {"bricks": [{"kind": b["kind"], "color": b["color"], "xy": b["xy"], "yaw": b["yaw"]} for b in bricks],
            "bins": [{"kind": g["kind"], "xy": g["xy"], "radius": g["radius"], "rim": g["rim"], "color": g["color"]}
                     for g in bins]}
    return spec, bricks, bins


class Twin:
    """The physics twin: one SO101Env, rebuilt when the inventory changes, reset to the real state per attempt."""

    def __init__(self, seed: int | None = None, profile: str = "full_dr", table_z: float = TABLE_Z):
        from src.sim.twin_render import DEFAULT_SEED
        self.seed = DEFAULT_SEED if seed is None else int(seed)
        self.profile = profile
        self.table_z = float(table_z)
        self.env = None
        self.ex = None
        self.bricks: list = []
        self.bins: list = []
        self.z0: dict[str, float] = {}
        self.xy0: dict[str, np.ndarray] = {}
        self._key = None

    def build(self, world: dict, q) -> None:
        """Reset the twin to the tracked table and the arm at joint angles `q` (model radians)."""
        from src.orchestrator.executor import SimIKExecutor
        from src.sim.env import SO101Env
        from src.sim.real_align import paint_real_appearance
        from src.sim.twin_render import twin_cfg
        spec, self.bricks, self.bins = spec_from_world(world)
        if not self.bricks:
            raise ValueError("the top camera tracks no brick: nothing to rehearse")
        key = repr(spec)
        if self.env is None or key != self._key:
            import os
            # Owner's standing rule: every sim run uses the real servo mode. The seed is
            # fixed, so the twin's servo error is the same in every rehearsal (a realistic error, not noise).
            os.environ.setdefault("SO101_SERVO_DR", "real")
            if self.env is not None:
                self.env.close()
            cfg = twin_cfg(self.seed)
            cfg["scene_spec"] = spec
            self.env = SO101Env(cfg=cfg, dr_profile=self.profile, held_out=False, wrist_color_mode="rgb",
                                cameras=("top", "inspect", "wrist"), gripper_model="flex")
            self._key = key
        e = self.env
        e.reset(seed=self.seed, options={"task": 2})
        paint_real_appearance(e, self.seed)
        e.model.body_pos[e.model.body("base").id][2] = -self.table_z      # absolute: the model is reused
        q = np.clip(np.asarray(q, float), *e.limits.T)
        import mujoco as mj
        e.data.qpos[e.qidx] = q
        e.data.qvel[:] = 0.0
        e.target, e.applied = q.copy(), q.copy()
        e.data.ctrl[e.aidx] = q
        e.commands = deque([q.copy()] * e.commands.maxlen, maxlen=e.commands.maxlen)
        mj.mj_forward(e.model, e.data)
        for _ in range(8):                       # let the jaws and pads settle at the new pose
            e.step(q, observe=False)
        self.ex = SimIKExecutor(e, None)
        self.z0 = {f"brick_{i}": float(e.brick_position(f"brick_{i}")[2]) for i in range(len(self.bricks))}
        self.xy0 = {f"brick_{i}": e.brick_position(f"brick_{i}")[:2].copy() for i in range(len(self.bricks))}

    def body_of_brick(self, task: dict) -> str:
        """Twin body of the task's brick: same chain name if tracked, else the nearest brick to its position."""
        names = [b["name"] for b in self.bricks]
        if task.get("brick_source") in names:
            return f"brick_{names.index(task['brick_source'])}"
        xy = np.asarray(task["brick_xyz"][:2], float)
        i = int(np.argmin([np.hypot(*(np.asarray(b["xy"]) - xy)) for b in self.bricks]))
        return f"brick_{i}"

    def body_of_goal(self, task: dict) -> str | None:
        if not self.bins or task.get("goal_xyz") is None:
            return None
        xy = np.asarray(task["goal_xyz"][:2], float)
        d = [np.hypot(*(np.asarray(g["xy"]) - xy)) for g in self.bins]
        i = int(np.argmin(d))
        return f"bin_{i}" if d[i] < 0.06 else None

    def held(self, name: str) -> bool:
        return bool(name) and len(self.ex.t.contacts(name)) == 2

    def view(self) -> np.ndarray:
        """What the page shows of an attempt: the twin through the real top camera and the side camera."""
        e, tiles = self.env, []
        for cam in ("top", "inspect"):
            e.renderer.update_scene(e.data, camera=cam)
            tiles.append(cv2.resize(e.renderer.render(), (320, 240), interpolation=cv2.INTER_AREA))
        return np.hstack(tiles)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class Fusion:
    """Rehearses picks and places in the twin and hands the real rig the attempt that reached its goal."""

    def __init__(self, on_frame=None, on_report=None, should_stop=None, *, samples: int = 3, ik_fallback: bool = True,
                 mode: str = "auto", frame_every: int = 3, keep: int = 16):
        self.twin = Twin()
        self.on_frame = on_frame or (lambda rgb: None)
        self.on_report = on_report or (lambda att=None: None)
        self.should_stop = should_stop or (lambda: False)
        self.samples, self.ik_fallback, self.mode, self.frame_every = samples, ik_fallback, mode, frame_every
        self.attempts: deque[Attempt] = deque(maxlen=keep)
        self._next = 1
        self.pending: Attempt | None = None
        self._decision = threading.Event()
        self._approved = False
        self.lock = threading.Lock()

    # ---- what the page reads and sends ------------------------------------------------------------------------
    def to_json(self) -> dict:
        return {"mode": self.mode, "samples": self.samples, "ik_fallback": self.ik_fallback,
                "table_z_mm": round(1000 * self.twin.table_z, 1), "twin_profile": self.twin.profile,
                "servo_dr": __import__("os").environ.get("SO101_SERVO_DR", "default"),
                "pending": self.pending.id if self.pending else None,
                "attempts": [a.to_json() for a in list(self.attempts)[::-1]]}

    def get(self, aid: int) -> Attempt | None:
        return next((a for a in self.attempts if a.id == aid), None)

    def configure(self, req: dict) -> None:
        if req.get("mode") in ("auto", "approve"):
            self.mode = req["mode"]
        if "samples" in req:
            self.samples = int(np.clip(int(req["samples"]), 0, 8))
        if "ik_fallback" in req:
            self.ik_fallback = bool(req["ik_fallback"])
        if req.get("twin_profile") in ("full_dr", "nominal") and req["twin_profile"] != self.twin.profile:
            self.twin.profile, self.twin._key = req["twin_profile"], None      # rebuilt at the next rehearsal
        if "table_z_mm" in req:
            self.twin.table_z = float(np.clip(float(req["table_z_mm"]), -60, 30)) / 1000.0

    def decide(self, aid: int | None, approve: bool) -> str:
        p = self.pending
        if p is None or (aid is not None and int(aid) != p.id):
            raise ValueError("no rehearsed attempt is waiting" if p is None else f"attempt {p.id} is waiting, not {aid}")
        self._approved = bool(approve)
        self._decision.set()
        return f"attempt {p.id} {'approved: the arm plays it' if approve else 'rejected'}"

    def wait_approval(self, att: Attempt) -> bool:
        """Approve mode: block until the operator approves or rejects `att` (STOP counts as reject)."""
        if self.mode != "approve":
            return True
        self.pending, att.status = att, "waiting"
        self._decision.clear()
        self.on_report(att)
        try:
            while not self._decision.wait(0.2):
                if self.should_stop():
                    att.status = "rejected"
                    raise Stop()
            att.status = "approved" if self._approved else "rejected"
            return self._approved
        finally:
            self.pending = None
            self.on_report(att)

    # ---- recording ---------------------------------------------------------------------------------------------
    def _new(self, phase, strategy, task) -> Attempt:
        with self.lock:
            a = Attempt(self._next, phase, strategy, task.get("brick", ""), task.get("goal"))
            self._next += 1
            self.attempts.append(a)
        self.on_report(a)
        return a

    def _record(self, att: Attempt, target: str):
        """Hook the twin's env.step: keep every joint target, a frame every few steps, the safety numbers."""
        e, tw = self.twin.env, self.twin
        step = type(e).step.__get__(e)

        def hooked(action, *a, observe=True, **k):
            out = step(action, observe=False)
            att.q.append(np.asarray(e.target, float).copy())
            att.steps += 1
            att.min_tcp_mm = min(att.min_tcp_mm, 1000.0 * float(e.xyz[2]))
            if att.steps % self.frame_every == 0:
                rgb = tw.view()
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
                att.frames.append(buf.tobytes())
                self.on_frame(rgb)
            if self.should_stop():
                raise Stop()
            if observe:
                return e.observe() if hasattr(e, "observe") else out[0], *out[1:]
            return out
        e.step = hooked

    def _unhook(self):
        e = self.twin.env
        if e is not None and "step" in e.__dict__:
            del e.step

    def _judge(self, att: Attempt, target: str) -> None:
        """Veto an attempt that reached its goal at a cost: a pushed brick or the tool in the table."""
        e = self.twin.env
        for name, xy in self.twin.xy0.items():
            if name == target:
                continue
            moved = 1000.0 * float(np.hypot(*(e.brick_position(name)[:2] - xy)))
            if moved > KNOCK_MM:
                att.knocked[name] = moved
        if att.knocked:
            att.veto = "pushed " + ", ".join(f"{self._chain_name(n)} {v:.0f} mm" for n, v in att.knocked.items())
        elif att.min_tcp_mm < TABLE_MM:
            att.veto = f"tool {att.min_tcp_mm:.0f} mm into the table"

    def _chain_name(self, body: str) -> str:
        try:
            return self.twin.bricks[int(body.split("_")[-1])]["name"] or body
        except (ValueError, IndexError):
            return body

    def _finish(self, att: Attempt, ok: bool, detail: str, t0: float):
        att.ms = 1000 * (time.perf_counter() - t0)
        att.ok = ok and not att.veto
        att.detail = detail + (f"; vetoed: {att.veto}" if att.veto else "")
        att.status = "reached" if att.ok else "failed"
        if att.q:
            att.q.extend([att.q[-1]] * HOLD_STEPS)
        log.info("rehearsal %d %s %s: %s", att.id, att.phase, att.strategy, att.detail)
        self.on_report(att)

    # ---- pick ----------------------------------------------------------------------------------------------------
    def rehearse_pick(self, world: dict, q, task: dict, vla=None, budget: int = 420, replan: int = 0,
                      peter=None, samples: int | None = None, ik_fallback: bool | None = None) -> Plan:
        """Try the VLA (`vla` = (policy, checkpoint name) or None) or Peter's pipeline (`peter`, src/chain/peter.py:
        IK start, s4 grasp) `samples` times, then the IK teacher, each from the real state, until one picks the brick
        in the twin. -> Plan with the winning attempt, or why none won."""
        n = self.samples if samples is None else samples
        fallback = self.ik_fallback if ik_fallback is None else ik_fallback
        tries = []
        if peter is not None:
            tries += [("peter", k) for k in range(1, n + 1)]
        elif vla is not None:
            tries += [("vla", k) for k in range(1, n + 1)]
        if (vla is None and peter is None) or fallback:
            tries.append(("ik", 0))
        self._picked_by = None
        why = []
        for kind, k in tries:
            if self.should_stop():
                raise Stop()
            self.twin.build(world, q)
            target = self.twin.body_of_brick(task)
            label = {"vla": lambda: f"vla {vla[1]} #{k}", "peter": lambda: f"peter IK + s4 grasp #{k}",
                     "ik": lambda: "ik"}[kind]()
            att = self._new("pick", label, task)
            t0 = time.perf_counter()
            self._record(att, target)
            try:
                if kind == "vla":
                    from src.chain.sim_vla import rollout
                    goal = self.twin.body_of_goal(task)
                    dst = self.twin.env.bin_position(goal)[:2].copy() if goal else \
                        (np.asarray(task["goal_xyz"][:2], float) if task.get("goal_xyz") else None)
                    r = rollout(self.twin.env, vla[0], vla[1], target, dst, budget, self.twin.held,
                                z0=self.twin.z0[target], replan=replan, lift_mm=LIFT_MM)
                    ok, detail = r["ok"], r["detail"]
                    att.min_dist_mm = r["min_dist_mm"]
                    if ok:          # lift on, so the real watchdog sees a clear lift; the hold is checked on the way
                        e, t = self.twin.env, self.twin.ex.t
                        t.follow_line(e.xyz + [0, 0, EXTRA_LIFT_M], None, float(e.target[5]), vertical_weight=.035)
                        ok = self.twin.held(target)
                        detail += "" if ok else "; dropped it on the extra lift"
                elif kind == "peter":
                    r = peter.grasp(self.twin.env, self.twin.ex.t, target, self.twin.held, z0=self.twin.z0[target])
                    ok, detail = r["ok"], r["detail"]
                else:
                    r = self.twin.ex.pick({"brick": task.get("brick"), "brick_source": target})
                    ok, detail = r["ok"], "IK: " + r["detail"]
                att.lift_mm = 1000.0 * (float(self.twin.env.brick_position(target)[2]) - self.twin.z0[target])
                if ok:
                    self._judge(att, target)
            except Stop:
                att.status, att.detail = "failed", "stopped"
                raise
            except Exception as exc:                 # a rehearsal must never take the chain down
                log.exception("rehearsal %d", att.id)
                ok, detail = False, f"twin error: {exc}"
            finally:
                self._unhook()
            self._finish(att, ok, detail, t0)
            if att.ok:
                self.twin.ex.held, self.twin.ex.lift_ref[target] = target, self.twin.z0[target]
                self._picked_by = peter if kind == "peter" else None
                return Plan(True, f"twin: {label} reached the goal ({att.detail})", att)
            why.append(f"{label}: {att.detail}")
        return Plan(False, "no attempt reached the goal in the twin: " + " | ".join(why))

    # ---- place ---------------------------------------------------------------------------------------------------
    def rehearse_place(self, task: dict) -> Plan:
        """The carry and drop by the IK teacher, continued in the twin the executed pick left (brick in the jaws)."""
        tw = self.twin
        if tw.env is None or not tw.ex or not tw.ex.held:
            return Plan(False, "no rehearsed pick to continue from")
        target = tw.ex.held
        goal = tw.body_of_goal(task)
        att = self._new("place", "ik", task)
        t0 = time.perf_counter()
        self._record(att, target)
        sub = {"brick": task.get("brick"), "brick_source": target, "goal": task.get("goal"),
               "goal_source": goal, "goal_xyz": task["goal_xyz"]}
        peter = getattr(self, "_picked_by", None)
        if peter is not None:
            att.strategy = "peter IK carry + s4 release"
        try:
            if peter is not None:
                xy = tw.env.bin_position(goal)[:2] if goal else np.asarray(task["goal_xyz"][:2], float)
                r = peter.carry_release(tw.env, tw.ex.t, target, xy, goal)
                ok, detail = r["ok"], r["detail"]
            else:
                r = tw.ex.place(sub)
                ok, detail = r["ok"], "IK: " + r["detail"]
            if ok:
                self._judge(att, target)
        except Stop:
            att.status, att.detail = "failed", "stopped"
            raise
        except Exception as exc:
            log.exception("rehearsal %d", att.id)
            ok, detail = False, f"twin error: {exc}"
        finally:
            self._unhook()
        self._finish(att, ok, detail, t0)
        return Plan(att.ok, f"twin: place {'reached' if att.ok else 'failed'} ({att.detail})", att)

    def sheet(self, att: Attempt, n: int = 6) -> bytes | None:
        """A contact strip of an attempt: n frames evenly spread, as one JPEG."""
        if not att.frames:
            return None
        idx = np.linspace(0, len(att.frames) - 1, min(n, len(att.frames))).round().astype(int)
        tiles = [cv2.imdecode(np.frombuffer(att.frames[i], np.uint8), cv2.IMREAD_COLOR) for i in idx]
        tiles = [cv2.resize(t, (320, 120)) for t in tiles]
        ok, buf = cv2.imencode(".jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes()
