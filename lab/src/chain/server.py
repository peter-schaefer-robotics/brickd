"""The chain as one web page: speech -> plan -> world -> render -> policy -> watchdog -> arm.

    SO101_SERVO_DR=real MUJOCO_GL=egl python -m src.chain.server            # http://127.0.0.1:18800
    ... --planner gemma --gemma-url http://<robot-laptop-ip>:18790/v1            # real planner

Today the right half of the chain is a stand-in: a MuJoCo scene plays "reality" and scripted IK plays the policy
(``SimRig``). The page, the planner, the watchdog, the event log and the stage contracts are the real thing; the
stand-in is replaced backend by backend (see README.md). Everything a stage receives and returns is logged to
``runs/chain/<session>/events.jsonl`` and shown on the page.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue

import cv2
import numpy as np

from src.chain import speech
from src.chain.gemma_client import DEFAULT_URL, FastChat
from src.chain.planner import is_stop, job_commands, plan_rules, verdict_drop
from src.chain.watchdog import Obs, PickWatchdog, WatchdogConfig

log = logging.getLogger("chain")
HERE = Path(__file__).resolve().parent
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# id, label, backends: (id, label, ready, what is missing)
STAGES = [
    ("speech", "Speech", [("typed", "typed text", True, ""),
                          ("browser", "browser speech API (Chrome, cloud)", True, ""),
                          ("parakeet", "Parakeet TDT 0.6B v3 (CPU, this machine)", speech.installed(),
                           "" if speech.installed() else "onnx-asr is not installed: see src/chain/speech.py")]),
    ("plan", "Plan", [("rules", "keyword rules (no model)", True, ""),
                      ("gemma", "Gemma 4 E4B (tool calls)", True, ""),
                      ("auto", "rules first, Gemma when unsure", True, "")]),
    ("world", "World", [("sim", "MuJoCo scene (stand-in for reality)", True, ""),
                        ("twin-live", "so101-twin live tracker", False,
                         "twin/live.py does not exist: the tracker only runs on recordings (finding, row 3)")]),
    ("render", "Render", [("sim-cameras", "the sim's own cameras", True, ""),
                          ("train-renderer", "training renderer of the World", False,
                           "so101-lab/src/sim/twin_render.py does not exist (finding, rows 1-2)")]),
    ("policy", "Policy", [("ik-standin", "scripted IK (stand-in)", True, ""),
                          ("pi05", "Pi0.5 on the rendered views", False,
                           "sim closed loop is being built by another session; nothing executes a VlaTask yet (row 7)")]),
    ("watchdog", "Watchdog", [("on", "pickup watchdog", True, ""), ("off", "off", True, "")]),
    ("arm", "Arm", [("sim", "MuJoCo arm", True, ""),
                    ("real", "SO-101 follower", False,
                     "twin_drive.py does not exist; joint chain and calibration check open (rows 8-9)")]),
]


class StopRequested(Exception):
    pass


try:                                   # the real rig's halt counts as a stop
    from src.chain.rig_real import Halted as _Halted
except Exception:                      # pragma: no cover
    class _Halted(Exception):
        pass


class AttemptAborted(Exception):
    pass


def jpeg(rgb, q=82) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


class TracingChat:
    """Wraps the orchestrator's chat client: every model turn becomes an event (latency, tool calls)."""

    def __init__(self, chat, chain):
        self.chat, self.chain = chat, chain
        self.turns: list[dict] = []

    def __call__(self, messages, tools):
        t0 = time.perf_counter()
        self.chain.stage("plan", status="active", detail="Gemma is thinking…")
        msg = self.chat(messages, tools)
        ms = round((time.perf_counter() - t0) * 1000)
        calls = [(c["function"]["name"], c["function"].get("arguments")) for c in (msg.get("tool_calls") or [])]
        tm = dict(getattr(self.chat, "last", None) or {})
        self.turns.append(tm or {"wall_ms": ms})
        speed = f", {tm['gen_tokens']} tok at {tm['tok_s']}/s, {tm['prompt_cached']} cached" if tm.get("gen_tokens") else ""
        self.chain.stage("plan", latency_ms=ms)
        for name, args in calls:
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            self.chain.event("plan", "tool_call", f"{name} ({ms} ms{speed})", {"arguments": args, "timings": tm})
            if name == "submit_command_chain" and isinstance(args, dict):
                self.chain.gemma_submitted(args.get("commands") or [])
            if name == "choose_targets" and isinstance(args, dict) and args.get("reasoning"):
                self.chain.chat("planner", str(args["reasoning"]), {"tool": name})
        if not calls and (msg.get("content") or "").strip():
            self.chain.event("plan", "text", f"model text ({ms} ms{speed})", {"content": msg.get("content"), "timings": tm})
        return msg


class SimRig:
    """Stand-in for cameras + tracker + policy + arm: a MuJoCo scene with scripted IK skills.
    Implements what the chain asks of a rig: world(), frames(), obs(), attempt_pick(), place(), investigate(),
    refresh(), recover()."""

    mode = "sim stand-in"
    ladder = ("policy", "policy", "pick_only", "scripted_ik")
    stage_backends = None            # None: the stand-in backends of STAGES
    pick_budget = None
    fuse_pick_place = True           # the sim policy was trained on the combined prompt
    fps = 30

    def __init__(self, on_step):
        self.on_step = on_step
        self.env = self.ex = self.view = self.ids = None
        self.z0: dict[str, float] = {}
        self.target: str | None = None        # simulator name of the brick the current task is about

    @staticmethod
    def random_seed() -> int:
        return int(np.random.randint(1, 99999))

    # Demo scene options (owner 2026-12-05: "more colors of bricks and shapes"). "train" = the policy's training set.
    SHAPES = {"box": {"brick_2x2": 1.0, "brick_2x4": 1.0},
              "mixed": None,                                   # sim_env.yaml kinds (training mix incl. slopes, curves)
              "all": {"brick_2x2": .2, "brick_2x4": .2, "brick_1x2": .12, "plate_2x4": .1, "slope_2x2": .1,
                      "curved_2x2": .09, "curved_2x3": .09, "curved_2x4": .1}}
    COLORS = {"train": None,                                   # red, blue, yellow, green (sim_env.yaml)
              "all": [[0.8, 0.07, 0.07], [0.06, 0.38, 0.85], [0.95, 0.75, 0.06], [0.07, 0.65, 0.2], [0.95, 0.5, 0.1],
                      [0.5, 0.2, 0.6], [0.95, 0.5, 0.7], [0.1, 0.7, 0.85], [0.9, 0.9, 0.9], [0.45, 0.3, 0.15]]}

    def reset(self, seed: int, count: int, shapes="box", colors="train"):
        from src.orchestrator.executor import SimIKExecutor
        from src.orchestrator.overlay import OverheadView
        from src.sim.env import SO101Env

        if self.env is not None:
            self.env.close()
        env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
        shapes = {True: "mixed", False: "box"}.get(shapes, shapes)
        if self.SHAPES.get(shapes):
            env.cfg["brick"]["kinds"] = dict(self.SHAPES[shapes])
        if self.COLORS.get(colors):
            env.cfg["brick"]["colors"] = [list(c) for c in self.COLORS[colors]]
        env.reset(seed=seed, options={"task": 4, "brick_count": count})
        self.env, self.ex, self.view = env, SimIKExecutor(env, None), OverheadView()
        self.fps = env.fps
        self.ids, self.raw, self.overlay = self.view.snapshot(env)
        self.z0 = {b.name: float(env.brick_position(b.name)[2]) for b in env.rnd.bricks}
        self.target = None
        step = env.step

        def hooked(*a, **k):                 # every control step of every skill passes here
            out = step(*a, **k)
            self.on_step()
            return out
        env.step = hooked

    # ---- what the page and the watchdog read ------------------------------------------------------------
    def gripper(self) -> float:
        r = self.env.cfg["robot"]
        return float(np.clip((self.env.q[5] - r["closed"]) / (r["open"] - r["closed"]), 0, 1))

    def held(self, name) -> bool:
        return bool(name) and len(self.ex.t.contacts(name)) == 2

    def world(self) -> dict:
        """The twin's message v1 (twin/protocol.py) plus the fields the chain needs and the twin lacks ("ext")."""
        e, by = self.env, {b.source_id: b for b in self.ids.bricks}
        goals = {g.source_id: g for g in self.ids.goals}
        bricks = []
        for n, b in enumerate(e.rnd.bricks, 1):
            body = e.data.body(b.name)
            bricks.append({"id": n, "name": b.name, "chain_id": getattr(by.get(b.name), "id", None), "kind": b.kind,
                           "color_name": getattr(by.get(b.name), "color", ""), "pos": np.round(body.xpos, 4).tolist(),
                           "quat": np.round(body.xquat, 4).tolist(), "held": self.held(b.name) and b.name == self.target,
                           "confidence": 1.0})
        bins = []
        for n, name in enumerate(e.rnd.bins, 1):
            g = goals.get(name)
            bins.append({"id": n, "name": name, "chain_id": getattr(g, "id", None), "kind": getattr(g, "kind", "bin"),
                         "pos": np.round(e.bin_position(name), 4).tolist(), "radius": round(float(getattr(g, "radius", .06)), 3),
                         "role": getattr(g, "role", ""), "color_name": getattr(g, "color", "")})
        return {"type": "world", "v": 1, "source": "sim stand-in", "t": round(e.frame / e.fps, 3), "frame": int(e.frame),
                "unit": "rad", "joints": {k: round(float(v), 4) for k, v in zip(JOINTS, e.q)}, "bricks": bricks,
                "bins": bins, "unknowns": [], "table_z": 0.0,
                "ext": {"gripper_open": round(self.gripper(), 3), "age_s": 0.0, "tcp": np.round(e.xyz, 4).tolist()}}

    def frames(self, highlight=None) -> dict:
        e, out = self.env, {}
        for cam in ("top", "wrist", "inspect"):
            e.renderer.update_scene(e.data, camera=cam)
            out[cam] = e.renderer.render().copy()
        self.raw = self.view.render(e)
        try:
            out["overlay"] = self.view.annotate(self.raw, self.ids, highlight=highlight or {})
        except Exception:        # the overlay code is under active work: never let a drawing error stop the chain
            log.exception("overlay failed")
            out["overlay"] = self.raw
        return out

    def obs(self, task, step) -> Obs:
        e, name = self.env, task["brick_source"]
        pos = e.brick_position(name)
        goal = task.get("goal_xyz")
        g = next((x for x in self.ids.goals if x.id == task.get("goal")), None)
        return Obs(step, self.gripper(), self.held(name), 1000 * (float(pos[2]) - self.z0.get(name, 0.0)),
                   None if goal is None else 1000 * float(np.linalg.norm(pos[:2] - np.asarray(goal[:2]))),
                   1000 * float(getattr(g, "radius", .05)) + 15)

    # ---- skills -----------------------------------------------------------------------------------------
    def attempt_pick(self, task, strategy: str, fault: str | None, budget: int) -> dict:
        self.target = task["brick_source"]
        if fault == "stall" and strategy != "scripted_ik":
            q = self.ex.t.command()
            self.ex.t.hold(q, budget + 40)                     # the policy does nothing: the watchdog must notice
            return {"ok": False, "detail": "policy did not move (injected stall)"}
        if fault == "miss" and strategy != "scripted_ik":
            return self._miss(task)
        return self.ex.pick(task)

    def _miss(self, task) -> dict:
        """A failed grasp that leaves the brick where it is: the jaws close 5 cm above it (the measured failure of
        pi05 003939 is the same kind, stopping too high)."""
        e, t, c = self.env, self.ex.t, self.env.cfg
        brick = self.ex._brick(task["brick_source"])
        p = e.brick_position(brick.name)
        opened = float(c["teacher"].get("grasp_open", c["robot"]["open"]))
        t.approach(p + [0, 0, c["teacher"]["approach_height"]], None, opened, p)
        t.follow_line(p + [0, 0, .055], None, opened, vertical_weight=.055)
        q = t.command()
        q[-1] = c["robot"]["closed"]
        t.hold(q, 45)
        return {"ok": False, "detail": "jaws closed above the brick (injected miss)"}

    def place(self, task) -> dict:
        return self.ex.place(task)

    def investigate(self, *a, **k) -> dict:
        return self.ex.investigate(*a, **k)

    def refresh(self, ids):
        self.ex.refresh(ids)

    def recover(self):
        self.ex.held = None
        self.ex.sim.recover()


class Chain:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.cmds: Queue = Queue()
        self.frames: dict[str, tuple[int, bytes]] = {}
        self.events = deque(maxlen=400)
        self._eid = 0
        self.stop_flag = False
        self.session = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
        self.session.mkdir(parents=True, exist_ok=True)
        self.logfile = (self.session / "events.jsonl").open("a", buffering=1)
        self.wd = PickWatchdog(WatchdogConfig(pick_budget_steps=args.pick_budget))
        kind = getattr(args, "rig", "sim")
        if kind == "sim":
            self.rig = SimRig(self._on_step)
        else:                            # replay | dry | live: the real-rig path (src/chain/rig_real.py)
            from src.chain.rig_real import RealRig
            self.rig = RealRig(self._on_step, source=kind, session=args.session, episode=args.episode,
                               checkpoint=args.checkpoint, policy=args.policy, device=args.device,
                               geometry=args.geometry, detector_device=args.detector_device,
                               side_cutout=not args.no_side_cutout, armed=args.armed, max_step_deg=args.max_step_deg,
                               torque_pct=args.torque_pct, force_calib=args.force_calib)
        self.wd.cfg.ladder = tuple(self.rig.ladder)
        self._arm_status = self.rig.arm_status() if hasattr(self.rig, "arm_status") else None
        if self.rig.pick_budget and args.pick_budget == 250:
            self.wd.cfg.pick_budget_steps = self.rig.pick_budget
        self.task = None                 # task the watchdog is watching
        self.steps_in_attempt = 0
        self.faults: list[str] = []
        self.pending = None              # (instruction, question) while the operator is being asked
        self.stt = speech.Parakeet()
        self._batch_base = 0
        self._highlight = {}
        self._needs_home = False
        self._gemma: FastChat | None = None
        backends = {s: next(b[0] for b in bs if b[2]) for s, _, bs in STAGES}
        backends["plan"] = args.planner
        if getattr(args, "speech", None):
            backends["speech"] = args.speech
        stages = [(s, label, list(bs)) for s, label, bs in STAGES]
        if self.rig.stage_backends:      # a real rig names its own world / render / policy / arm backends
            stages = [(s, label, [(self.rig.stage_backends[s][0], self.rig.stage_backends[s][1], True, "")]
                       if s in self.rig.stage_backends else bs) for s, label, bs in stages]
            if hasattr(self.rig, "policy_options"):        # VLAs, IK teacher, replay, hold: switchable on the page
                stages = [(s, label, self.rig.policy_options() if s == "policy" else bs) for s, label, bs in stages]
            backends.update({s: v[0] for s, v in self.rig.stage_backends.items()})
        self.state = {
            "rev": 0, "phase": "loading", "mode": self.rig.mode, "session": str(self.session),
            "stages": [{"id": s, "label": label, "backend": backends[s], "status": "idle", "detail": "", "latency_ms": None,
                        "runs": 0, "backends": [{"id": b, "label": bl, "ready": ok, "needs": needs} for b, bl, ok, needs in bs]}
                       for s, label, bs in stages],
            "chat": [], "chain": {"instruction": "", "planner": "", "steps": [], "status": ""}, "watchdog": self.wd.to_json(),
            "live": {}, "world": {}, "scene": {}, "frames": {}, "arm": self._arm_status,
            "config": {"realtime": True, "seed": args.seed if kind == "sim" else args.episode, "count": args.count,
                       "mixed": False, "shapes": "box", "colors": "train", "faults": [],
                       "gemma_url": args.gemma_url, "publish_every": 3, "review_speech": False},
        }

    # ---- state ------------------------------------------------------------------------------------------
    def publish(self, **kw):
        with self.lock:
            self.state = {**self.state, **kw, "rev": self.state["rev"] + 1}

    def stage(self, sid, **kw):
        with self.lock:
            stages = [dict(s, **kw, runs=s["runs"] + (1 if kw.get("status") == "active" and s["status"] != "active" else 0))
                      if s["id"] == sid else s for s in self.state["stages"]]
            self.state = {**self.state, "stages": stages, "rev": self.state["rev"] + 1}

    def backend(self, sid) -> str:
        return next(s["backend"] for s in self.state["stages"] if s["id"] == sid)

    def event(self, stage, kind, text, data=None):
        self._eid += 1
        ev = {"id": self._eid, "t": round(time.time(), 3), "clock": time.strftime("%H:%M:%S"), "stage": stage,
              "kind": kind, "text": text, "data": data}
        try:
            self.logfile.write(json.dumps(ev, default=str) + "\n")
        except ValueError:
            pass
        self.events.append(ev)
        log.info("[%s] %s: %s", stage, kind, text)
        self.publish()

    def chat(self, role, text, meta=None):
        with self.lock:
            chat = (self.state["chat"] + [{"clock": time.strftime("%H:%M:%S"), "role": role, "text": text, "meta": meta}])[-80:]
        self.publish(chat=chat)
        self.event("chat", role, text, meta)

    def set_chain(self, **kw):
        with self.lock:
            chain = {**self.state["chain"], **kw}
        self.publish(chain=chain)

    def step_status(self, index, status, detail=None, **kw):
        with self.lock:
            steps = [dict(s) for s in self.state["chain"]["steps"]]
        if 0 <= index < len(steps):
            steps[index].update(status=status, **({"detail": detail} if detail is not None else {}), **kw)
            self.set_chain(steps=steps)

    def refresh_views(self, world=True):
        frames = self.rig.frames(self._highlight)
        with self.lock:
            rev = self.state["rev"] + 1
        for name, rgb in frames.items():
            self.frames[name] = (rev, jpeg(rgb))
        kw = {"frames": {k: v[0] for k, v in self.frames.items()}}
        if world:
            kw["world"] = self.rig.world()
            ids = self.rig.ids
            kw["scene"] = {"bricks": [{"id": b.id, "color": b.color, "kind": b.kind, "quadrant": b.quadrant,
                                       "in_goal": b.in_goal, "pickable": b.pickable} for b in ids.bricks],
                           "goals": [{"id": g.id, "color": g.color, "kind": g.kind, "role": g.role, "quadrant": g.quadrant}
                                     for g in ids.goals],
                           "quadrants": [{"id": q.id, "name": q.name} for q in ids.quadrants]}
        self.publish(**kw)

    # ---- every control step of the rig -------------------------------------------------------------------
    def _on_step(self):
        if self.stop_flag:
            raise StopRequested()
        self.steps_in_attempt += 1
        cfg = self.state["config"]
        if self.task is not None:
            obs = self.rig.obs(self.task, self.steps_in_attempt)
            live = {"step": obs.step, "gripper": round(obs.gripper, 3), "held": obs.held, "lift_mm": round(obs.lift_mm, 1),
                    "goal_dist_mm": None if obs.goal_dist_mm is None else round(obs.goal_dist_mm)}
            if self.backend("watchdog") == "on" and self.wd.attempt and self.wd.attempt.outcome == "running":
                was_picked = self.wd.picked
                d = self.wd.update(obs)
                if self.wd.picked and not was_picked:
                    self.event("watchdog", "picked", f"pickup seen at step {obs.step} (lift {obs.lift_mm:.0f} mm)")
                if d.kind == "abort":
                    self.publish(live=live, watchdog=self.wd.to_json())
                    raise AttemptAborted(d.reason)
            if self.steps_in_attempt % cfg["publish_every"] == 0:
                self.publish(live=live, watchdog=self.wd.to_json())
        if self.steps_in_attempt % cfg["publish_every"] == 0:
            self.refresh_views(world=self.steps_in_attempt % (cfg["publish_every"] * 3) == 0)
            if cfg["realtime"]:
                time.sleep(max(0.0, cfg["publish_every"] / self.rig.fps - 0.02))

    # ---- executor interface (what src/orchestrator/gemma.py and the rule engine call) -------------------------
    def _run_steps(self, task, which):
        base = self._batch_base
        return [base + i - 1 for i in task["steps"]][(0 if which == "first" else -1)]

    def pick(self, task) -> dict:
        idx = self._run_steps(task, "first")
        self._highlight = {task["brick"]: (60, 255, 90), **({task["goal"]: (80, 140, 255)} if task.get("goal") else {})}
        self.task = task
        strategy = self.wd.start_task(f"{task['brick']}" + (f" -> {task['goal']}" if task.get("goal") else ""))
        self.step_status(idx, "running", f"attempt 1: {strategy}", attempts=1)
        watch = self.backend("watchdog") == "on"
        self.stage("watchdog", status="active" if watch else "idle", detail=f"watching {task['brick']}" if watch else "off")
        while True:
            n = len(self.wd.attempts)
            fault = self.faults.pop(0) if self.faults and strategy != "scripted_ik" else None
            self.publish(config={**self.state["config"], "faults": list(self.faults)}, watchdog=self.wd.to_json())
            self.steps_in_attempt = 0
            self.stage("policy", status="active", detail=f"{strategy}: pick {task['brick']}" + (f" [fault: {fault}]" if fault else ""))
            self.stage("arm", status="active", detail="moving")
            self.event("policy", "attempt", f"attempt {n} ({strategy}) on {task['brick']}" + (f", injected fault: {fault}" if fault else ""),
                       {"task": task, "strategy": strategy})
            t0 = time.perf_counter()
            try:
                result = self.rig.attempt_pick(task, strategy, fault, self.wd.cfg.pick_budget_steps)
            except AttemptAborted as exc:
                result = {"ok": False, "detail": str(exc), "by": "watchdog"}
                self.event("watchdog", "abort", f"attempt {n} stopped: {exc}", {"steps": self.steps_in_attempt})
            except RuntimeError as exc:
                if type(exc).__name__ != "RigError":
                    raise
                result = {"ok": False, "detail": f"rig: {exc}"}
                self.event("arm", "error", str(exc))
            self.stage("policy", status="ok" if result["ok"] else "error", latency_ms=round((time.perf_counter() - t0) * 1000),
                       detail=result["detail"])
            if result["ok"]:      # the attempt stays open: the watchdog keeps watching the carry in place()
                self.event("policy", "picked", result["detail"])
                self.step_status(idx, "ok", result["detail"], attempts=n)
                if task["skill"] == "pick" or not watch:
                    self.wd.attempt_done(True, result["detail"])
                    self.task = None if task["skill"] == "pick" else self.task
                self.publish(watchdog=self.wd.to_json())
                return result
            decision = self.wd.attempt_done(False, result["detail"])
            self.publish(watchdog=self.wd.to_json())
            self.task = None
            self.rig.recover()
            self._refreeze(task)
            if decision.kind != "next" or not watch:
                why = decision.reason if watch else result["detail"] + " (watchdog off: no retry)"
                self.event("watchdog", "ask_operator", why)
                self.stage("watchdog", status="error", detail=why)
                self.step_status(idx, "failed", why, attempts=n)
                return {"ok": False, "detail": why}
            strategy = decision.strategy
            self.event("watchdog", "next", f"{result['detail']} -> retry {n + 1} with {strategy}", decision.to_json())
            self.stage("watchdog", status="active", detail=f"retry {n + 1}: {strategy}")
            self.step_status(idx, "running", f"attempt {n + 1}: {strategy} (after: {result['detail']})", attempts=n + 1)
            self.task = task

    def _refreeze(self, task):
        """After a failed attempt: the crosshair goes to where the brick lies now, not where it lay at planning time."""
        self.rig.refresh(self.rig.ids)
        brick = next((b for b in self.rig.ids.bricks if b.id == task["brick"]), None)
        if brick is not None:
            moved = 1000 * float(np.linalg.norm(np.asarray(brick.xyz[:2]) - np.asarray(task["brick_xyz"][:2]))) if task.get("brick_xyz") else 0.0
            task["brick_xyz"] = [round(float(v), 4) for v in brick.xyz[:3]]
            if moved > 3:
                self.event("watchdog", "refreeze", f"{task['brick']} moved {moved:.0f} mm; crosshair re-frozen at its new position")

    def place(self, task) -> dict:
        idx = self._run_steps(task, "last")
        self.step_status(idx, "running", "carrying")
        self.task = task
        while True:
            self.stage("policy", status="active", detail=f"place {task['brick']} at {task['goal']}")
            try:
                result = self.rig.place(task)
            except RuntimeError as exc:
                if type(exc).__name__ != "RigError":
                    raise
                self.event("arm", "error", str(exc))
                result = {"ok": False, "detail": f"rig: {exc}"}
                break
            except AttemptAborted as exc:      # lost during the carry: pick it up again where it lies now
                self.event("watchdog", "abort", f"carry stopped: {exc}")
                decision = self.wd.attempt_done(False, str(exc))
                self.task = None
                self.rig.recover()
                self._refreeze(task)
                if decision.kind != "next":
                    result = {"ok": False, "detail": decision.reason}
                    break
                self.event("watchdog", "next", f"re-pick with {decision.strategy}", decision.to_json())
                self.task = task
                self.steps_in_attempt = 0
                again = self.rig.attempt_pick(task, decision.strategy, None, self.wd.cfg.pick_budget_steps)
                if not again["ok"]:
                    result = {"ok": False, "detail": "re-pick failed: " + again["detail"]}
                    break
                continue
            break
        if self.wd.attempt and self.wd.attempt.outcome == "running":
            self.wd.attempt_done(result["ok"], result["detail"])
        self.task = None
        self._highlight = {}
        self.stage("policy", status="ok" if result["ok"] else "error", detail=result["detail"])
        self.stage("arm", status="idle", detail="home")
        self.stage("watchdog", status="ok" if result["ok"] else "error", detail=result["detail"])
        self.step_status(idx, "ok" if result["ok"] else "failed", result["detail"])
        self.event("policy", "placed" if result["ok"] else "place_failed", result["detail"], {"task": task})
        self.publish(watchdog=self.wd.to_json())
        self.refresh_views()
        return result

    def investigate(self, brick_id, brick_source, version=1, extra_frames=0) -> dict:
        steps = self.state["chain"]["steps"]
        idx = next((i for i, s in enumerate(steps) if s["status"] == "pending" and s["text"].lower().startswith("ik investigate")), -1)
        self.step_status(idx, "running", f"inspection v{version}")
        self.task = None
        if self.wd.attempt and self.wd.attempt.outcome == "running":
            self.wd.attempt_done(True, "picked; inspecting")
        self.stage("policy", status="active", detail=f"IK inspection v{version} of {brick_id}")
        report = self.rig.investigate(brick_id, brick_source, version, extra_frames)
        ok = report.get("verdict") not in ("error", None) and not report.get("lost")
        text = f"{brick_id}: {report.get('verdict')} (score {report.get('score')}) {report.get('reason') or ''}".strip()
        self.step_status(idx, "ok" if ok else "failed", text)
        self.event("policy", "inspection", text, report)
        self.stage("policy", status="ok" if ok else "error", detail=text)
        return report

    def refresh(self, ids):
        self.rig.refresh(ids)
        self.refresh_views()

    # ---- planners ---------------------------------------------------------------------------------------
    def gemma_submitted(self, commands):
        """Gemma called submit_command_chain: show the chain before it runs (a rejected chain is replaced)."""
        with self.lock:
            steps = [dict(s) for s in self.state["chain"]["steps"]]
        while steps and steps[-1]["status"] == "pending":
            steps.pop()
        self._batch_base = len(steps)
        steps += [{"n": len(steps) + i + 1, "text": str(c), "status": "pending", "detail": "", "attempts": 0}
                  for i, c in enumerate(commands)]
        self.set_chain(steps=steps)

    def run_instruction(self, text: str):
        if self.pending:
            instruction, question = self.pending
            alone = self.backend("plan") != "gemma" and plan_rules(text, self.rig.ids)["status"] == "ok"
            text = text if alone else f"{instruction} {text}" if self.backend("plan") == "rules" else \
                f"{instruction}\n(You asked the operator: {question!r}. The operator answered: {text!r})"
            self.pending = None
        planner = self.backend("plan")
        if planner == "auto":            # keyword rules answer at once when they are sure; Gemma gets the rest
            sure = plan_rules(text, self.rig.ids)["status"] == "ok"
            planner = "rules" if sure else "gemma"
            self.event("plan", "route", f"auto -> {planner}" + ("" if sure else " (the rules would have to ask back)"))
        self.publish(phase="planning")
        if self._needs_home:             # a stop left the arm mid-motion: every skill starts from home
            self._needs_home = False
            self.rig.recover()
        self.set_chain(instruction=text, planner=planner, steps=[], status="planning")
        self._batch_base = 0
        self.rig.refresh(self.rig.ids)
        self.refresh_views()
        ids = self.rig.ids
        self.stage("world", status="ok", detail=f"{len(ids.bricks)} bricks, {len(ids.goals)} goals")
        self.stage("render", status="ok", detail="overlay with IDs + 3 cameras")
        self.stage("plan", status="active", detail=planner)
        t0 = time.perf_counter()
        try:
            if planner == "rules":
                status = self._plan_rules(text, ids, t0)
            else:
                try:
                    status = self._plan_gemma(text, ids)
                except RuntimeError as exc:      # server down or unreachable: say so, fall back to the rules
                    if "Gemma endpoint" not in str(exc) or self.state["chain"]["steps"]:
                        raise
                    self.event("plan", "error", str(exc))
                    self.chat("system", f"{exc}. Using the keyword planner instead.")
                    self.set_chain(planner="rules (Gemma unreachable)")
                    status = self._plan_rules(text, ids, time.perf_counter())
        except (StopRequested, _Halted):
            status, self._needs_home = "stopped", True
            self.chat("system", "Stopped. The arm holds where it is; reset the scene or give a new instruction.")
        self.set_chain(status=status)
        self.task = None
        self.publish(phase="asking" if status == "clarify" else "idle", watchdog=self.wd.to_json())
        self.refresh_views()

    def _plan_rules(self, text, ids, t0) -> str:
        from src.orchestrator.commands import compile_chain, parse_chain
        plan = plan_rules(text, ids)
        self.stage("plan", status="ok" if plan["status"] == "ok" else "error", latency_ms=round((time.perf_counter() - t0) * 1000),
                   detail=plan["status"])
        self.event("plan", "plan", f"rules: {plan['status']}", plan)
        if plan["status"] == "clarify":
            self.pending = (text, plan["question"])
            self.chat("robot", plan["question"], {"ask": True})
            return "clarify"
        if plan["status"] != "ok":
            self.chat("robot", "I cannot plan that: " + plan["explanation"])
            return "failed"
        self.chat("planner", "Plan: " + "; ".join(plan["commands"]))
        self.set_chain(steps=[{"n": i + 1, "text": c, "status": "pending", "detail": "", "attempts": 0}
                              for i, c in enumerate(plan["commands"])], status="running")
        self.publish(phase="running")
        base, ok_all = 0, True
        for job in plan["jobs"]:
            lines = job_commands(job)
            shown = len(lines) + (0 if job["drop"] else 1)
            self._batch_base = base
            tasks = [t.to_json() for t in compile_chain(parse_chain(lines), ids, open_end=True,
                                                        fuse_pick_place=self.rig.fuse_pick_place)]
            ok = True
            for task in tasks:
                if task["skill"] in ("pick", "pick_place"):
                    ok = self.pick(task)["ok"]
                if ok and task["kind"] == "ik":
                    report = self.investigate(task["brick"], task["brick_source"], 1)
                    ok = report.get("verdict") not in ("error", None) and not report.get("lost")
                    if ok and not job["drop"]:
                        goal = verdict_drop(report, ids)
                        self.chat("planner", f"{task['brick']} is {report.get('verdict')}: it goes to {goal}.")
                        if goal is None:
                            ok = False
                        else:
                            drop = [t.to_json() for t in compile_chain(parse_chain([f"Drop off at goal object {goal}"]), ids,
                                                                       holding=task["brick"])][0]
                            self._batch_base = base + shown - 1
                            self.step_status(self._batch_base, "pending", text=f"Drop off at goal object {goal} (verdict)")
                            ok = self.place(drop)["ok"]
                            self._batch_base = base
                if ok and task["skill"] in ("place", "pick_place"):
                    ok = self.place(task)["ok"]
                if not ok:
                    break
            self.rig.refresh(ids)
            base += shown
            if not ok:
                ok_all = False
                self.chat("robot", f"I could not finish {job['brick']}. I need a hand: check the table, then tell me what to do.",
                          {"ask": True})
                break
        if ok_all:
            self.chat("robot", "Done.")
        return "done" if ok_all else "failed"

    def gemma(self) -> FastChat:
        url = self.state["config"]["gemma_url"] or DEFAULT_URL
        if self._gemma is None or self._gemma.base_url != url.rstrip("/"):
            self._gemma = FastChat(url)
        return self._gemma

    def warm_gemma(self):
        """Background: put the planner's fixed prompt into the server's cache so the first plan is not the slow one."""
        def work():
            chat = self.gemma()
            if not chat.health():
                self.event("plan", "warm", f"Gemma server at {chat.base_url} does not answer")
                self.stage("plan", detail=f"Gemma not reachable at {chat.base_url}")
                return
            try:
                r = chat.warm()
                self.event("plan", "warm", f"Gemma warmed in {r['wall_ms']} ms ({r['prompt_new']} new, {r['prompt_cached']} cached prompt tokens)", r)
                self.stage("plan", detail=f"Gemma ready ({r['wall_ms']} ms warm-up)")
            except Exception as exc:
                self.event("plan", "warm", f"warm-up failed: {exc}")
        threading.Thread(target=work, daemon=True, name="gemma-warm").start()

    def _plan_gemma(self, text, ids) -> str:
        from src.orchestrator.gemma import Orchestrator
        tracer = TracingChat(self.gemma(), self)
        orch = Orchestrator(tracer, fuse_pick_place=self.rig.fuse_pick_place)
        self.publish(phase="running")
        self.set_chain(status="running")
        plan = orch.run(text, ids, self.rig.overlay, executor=self)
        model_s = round(sum(t.get("wall_ms", 0) for t in tracer.turns) / 1000, 1)
        self.stage("plan", status="ok" if plan.status in ("ok", "done") else "error",
                   detail=f"{plan.status}: {len(tracer.turns)} model turns, {model_s} s")
        self.event("plan", "plan", f"gemma: {plan.status} ({len(tracer.turns)} model turns, {model_s} s in the model, "
                   f"{plan.seconds} s with execution)",
                   {"commands": plan.commands, "explanation": plan.explanation, "question": plan.question,
                    "executed": plan.executed, "selection": plan.selection, "turns": tracer.turns})
        try:
            (self.session / f"plan_{self._eid}.json").write_text(json.dumps(plan.to_json(), indent=1, default=str))
        except OSError:
            pass
        if plan.status == "clarify":
            self.pending = (text, plan.question)
            self.chat("robot", plan.question, {"ask": True})
            return "clarify"
        if plan.explanation:
            self.chat("planner", plan.explanation)
        self.chat("robot", "Done." if plan.status == "done" else f"I stopped with status '{plan.status}'.")
        return plan.status

    # ---- worker -----------------------------------------------------------------------------------------
    def reset(self, seed, count, shapes="box", colors="train"):
        self.publish(phase="loading")
        self.stage("world", status="active", detail="building the scene")
        self.rig.reset(seed, count, shapes, colors)
        self._needs_home = False             # a new scene starts with the arm at home
        self.pending, self.task, self._highlight = None, None, {}
        self.set_chain(instruction="", steps=[], status="")
        self.publish(config={**self.state["config"], "seed": seed, "count": count, "shapes": shapes, "colors": colors,
                             "mixed": shapes != "box"}, phase="idle", live={})
        self.refresh_views()
        self.stage("world", status="ok", detail=f"seed {seed}: {len(self.rig.ids.bricks)} bricks, {len(self.rig.ids.goals)} goals")
        self.event("world", "reset", f"scene {seed}: {count} bricks, shapes {shapes}, colours {colors}",
                   {"scene": self.rig.ids.describe()})
        self.chat("system", f"New scene {seed}: {len(self.rig.ids.bricks)} bricks, {len(self.rig.ids.goals)} goals.")

    def run(self):
        c = self.state["config"]
        self.reset(c["seed"], c["count"], c["shapes"], c["colors"])
        self.chat("system", "Chain ready. Right half is a stand-in (MuJoCo scene, scripted IK); see the stage cards."
                  if isinstance(self.rig, SimRig) else f"Chain ready: {self.rig.mode}. Scene field = episode to play."
                  if getattr(self.rig, "replay", None) else f"Chain ready: {self.rig.mode}.")
        if self.backend("plan") in ("gemma", "auto"):
            self.warm_gemma()
        while True:
            cmd, arg = self.cmds.get()
            self.stop_flag = False
            try:
                if cmd == "reset":
                    self.reset(*arg)
                elif cmd == "policy":
                    t0 = time.perf_counter()
                    try:
                        label = self.rig.set_policy(arg)
                        self.stage("policy", backend=arg, status="ok", detail=label,
                                   latency_ms=round((time.perf_counter() - t0) * 1000))
                        self.event("policy", "backend", f"policy -> {label} ({time.perf_counter() - t0:.1f} s)")
                        self.chat("system", f"Policy: {label}.")
                    except Exception as exc:
                        self.stage("policy", status="error", detail=f"{type(exc).__name__}: {exc}")
                        self.chat("system", f"Could not switch the policy: {exc}")
                    self.publish(phase="idle")
                elif cmd == "say":
                    self.run_instruction(arg)
            except (StopRequested, _Halted):
                self._needs_home = True
                self.chat("system", "Stopped.")
                self.publish(phase="idle")
            except Exception as exc:
                log.exception("command failed")
                self.event("chain", "error", f"{type(exc).__name__}: {exc}", {"trace": traceback.format_exc()[-4000:]})
                self.chat("system", f"Error: {type(exc).__name__}: {exc}")
                for s in self.state["stages"]:
                    if s["status"] == "active":
                        self.stage(s["id"], status="error", detail=f"{type(exc).__name__}: {exc}")
                self.publish(phase="idle")

    # ---- requests from the page -------------------------------------------------------------------------
    def say(self, text: str, source="typed") -> tuple[int, dict]:
        text = (text or "").strip()
        if not text:
            return 400, {"error": "empty"}
        self.stage("speech", status="ok", detail=f"{source}: {text[:60]}")
        self.chat("operator", text, {"source": source})
        if is_stop(text):
            self.stop_flag = True
            if hasattr(self.rig, "halt"):
                self.rig.halt()
            self.event("chain", "stop", "stop word: bypasses the planner")
            return 202, {"stopped": True}
        if self.state["phase"] in ("planning", "running", "loading"):
            self.chat("system", "Busy with the current instruction. Say or press Stop first.")
            return 409, {"error": "busy"}
        self.cmds.put(("say", text))
        return 202, {}

    def configure(self, req: dict) -> tuple[int, dict]:
        if "stage" in req:
            st = next((s for s in self.state["stages"] if s["id"] == req["stage"]), None)
            b = next((b for b in st["backends"] if b["id"] == req.get("backend")), None) if st else None
            if b is None:
                return 400, {"error": "unknown stage or backend"}
            if not b["ready"]:
                self.event(req["stage"], "placeholder", f"{b['label']}: {b['needs']}")
                return 409, {"error": b["needs"]}
            if req["stage"] == "policy" and hasattr(self.rig, "set_policy"):
                if self.state["phase"] in ("planning", "running", "loading"):
                    return 409, {"error": "busy; press Stop first"}
                self.publish(phase="loading")
                self.stage("policy", status="active", detail=f"loading {b['label']}…")
                self.cmds.put(("policy", b["id"]))
                return 202, {}
            self.stage(req["stage"], backend=b["id"], detail=b["label"])
            self.event(req["stage"], "backend", f"backend -> {b['id']}")
            if req["stage"] == "plan" and b["id"] in ("gemma", "auto"):
                self.warm_gemma()
        cfg = dict(self.state["config"])
        for key in ("realtime", "gemma_url", "review_speech"):
            if key in req:
                cfg[key] = req[key]
        if "fault" in req and req["fault"] in ("miss", "stall"):
            self.faults.append(req["fault"])
            self.event("chain", "fault", f"queued fault for the next policy attempt: {req['fault']}")
        if req.get("clear_faults"):
            self.faults.clear()
        cfg["faults"] = list(self.faults)
        if isinstance(req.get("watchdog"), dict):
            for k, v in req["watchdog"].items():
                if hasattr(self.wd.cfg, k) and k != "ladder":
                    setattr(self.wd.cfg, k, type(getattr(self.wd.cfg, k))(v))
            if isinstance(req["watchdog"].get("ladder"), list) and req["watchdog"]["ladder"]:
                self.wd.cfg.ladder = tuple(str(x) for x in req["watchdog"]["ladder"])
            self.event("watchdog", "config", "watchdog settings changed", self.wd.to_json()["config"])
        url_changed = cfg["gemma_url"] != self.state["config"]["gemma_url"]
        self.publish(config=cfg, watchdog=self.wd.to_json())
        if url_changed and self.backend("plan") in ("gemma", "auto"):
            self.warm_gemma()
        return 200, {}

    def audio(self, body: bytes) -> tuple[int, dict]:
        """A 16 kHz mono WAV recorded by the page -> text. Every recording is kept in the session folder."""
        n = len(list(self.session.glob("audio_*.wav"))) + 1
        path = self.session / f"audio_{n:03d}.wav"
        path.write_bytes(body)
        seconds = max(0.0, (len(body) - 44) / 32000)
        if self.backend("speech") != "parakeet" or not speech.installed():
            self.event("speech", "audio", f"recorded {seconds:.1f} s -> {path.name} (no speech-to-text backend active)")
            return 501, {"error": f"Speech backend 'parakeet' is not active or not installed; recording saved to {path}."}
        self.stage("speech", status="active", detail=f"transcribing {seconds:.1f} s" + ("" if self.stt.model else " (loading the model first)"))
        try:
            text, took = self.stt.transcribe(path)
        except Exception as exc:
            log.exception("speech-to-text failed")
            self.stage("speech", status="error", detail=f"{type(exc).__name__}: {exc}")
            self.event("speech", "error", f"{type(exc).__name__}: {exc}", {"file": path.name})
            return 500, {"error": f"speech-to-text failed: {type(exc).__name__}: {exc}"}
        self.stage("speech", status="ok", latency_ms=round(took * 1000), detail=f"heard: {text[:70] or '(nothing)'}")
        self.event("speech", "transcript", f"{text!r} ({seconds:.1f} s audio in {took:.2f} s)",
                   {"file": path.name, "audio_s": round(seconds, 2), "seconds": took, "model": speech.MODEL, "load_s": self.stt.load_s})
        if not text:
            return 422, {"error": "I heard nothing in that recording."}
        return 200, {"text": text, "seconds": took, "review": bool(self.state["config"]["review_speech"])}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        ch = self.server.chain
        path, _, query = self.path.partition("?")
        if path == "/":
            return self.send(200, (HERE / "chain.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            with ch.lock:
                st = ch.state
            if query == f"after={st['rev']}":
                return self.send(204, b"")
            return self.send(200, {**st, "events": list(ch.events)[-160:]})
        if path.startswith("/api/frame/"):
            frame = ch.frames.get(path.rsplit("/", 1)[-1])
            return self.send(200, frame[1], "image/jpeg") if frame else self.send(404, b"")
        if path == "/api/session.jsonl":
            return self.send(200, (ch.session / "events.jsonl").read_bytes(), "application/x-ndjson")
        self.send(404, b"{}")

    def do_POST(self):
        ch = self.server.chain
        body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 8_000_000))
        if self.path == "/api/audio":
            return self.send(*ch.audio(body))
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            return self.send(400, {"error": "bad json"})
        if self.path in ("/api/stop", "/api/estop"):
            ch.stop_flag = True
            if hasattr(ch.rig, "halt"):
                if getattr(ch.rig, "_teleop", None) is not None:
                    ch.rig._teleop.stop()
                ch.rig.halt(estop=self.path == "/api/estop")
                if hasattr(ch.rig, "arm_status"):
                    ch.publish(arm=ch.rig.arm_status())
            ch.event("chain", "stop", "E-STOP: torque off" if self.path == "/api/estop" else "stop button")
            return self.send(202, {})
        if self.path == "/api/aim":
            b = next((x for x in ch.rig.ids.bricks if x.id == str(req.get("brick", "")).upper()), None)
            if b is None or not hasattr(ch.rig, "aim"):
                return self.send(400, {"error": "unknown brick or no real arm"})
            if ch.state["phase"] in ("planning", "running", "loading"):
                return self.send(409, {"error": "busy"})
            try:
                tr = next((t for t in ch.rig.world().get("bricks", []) if t.get("name") == b.source_id), {})
                res = ch.rig.aim(b.xyz[:2], tr.get("yaw_rad"))
            except Exception as exc:
                ch.event("arm", "error", f"aim: {exc}")
                return self.send(409, {"error": str(exc)})
            ch.event("arm", "aim", f"aim {b.id}: target {res['target_mm']} mm, FK {res['measured_fk_mm']} mm "
                     f"(sag {res['sag_mm']} mm, IK err {res['ik_error_mm']} mm)", res)
            ch.refresh_views()
            return self.send(200, res)
        if self.path == "/api/teleop":
            try:
                if req.get("on"):
                    ch.stop_flag = True              # stop the running instruction first
                msg = ch.rig.set_teleop(bool(req.get("on")))
            except Exception as exc:
                ch.event("arm", "error", str(exc))
                return self.send(409, {"error": str(exc)})
            ch.event("arm", "teleop", msg)
            ch.stage("arm", detail=msg, status="active" if req.get("on") else "idle")
            ch.publish(arm=ch.rig.arm_status())
            return self.send(200, {"msg": msg})
        if self.path == "/api/torque":
            try:
                msg = ch.rig.set_torque(bool(req.get("on")), bool(req.get("force")))
            except Exception as exc:
                ch.event("arm", "error", str(exc))
                return self.send(409, {"error": str(exc)})
            ch.event("arm", "torque", msg, ch.rig.arm_status())
            ch.stage("arm", detail=msg, status="active" if req.get("on") else "idle")
            ch.publish(arm=ch.rig.arm_status(), mode="REAL RIG, torque ON" if req.get("on") else "real rig, torque off")
            return self.send(200, {"msg": msg})
        if self.path == "/api/say":
            return self.send(*ch.say(req.get("text", ""), req.get("source", "typed")))
        if self.path == "/api/config":
            return self.send(*ch.configure(req))
        if self.path == "/api/reset":
            if ch.state["phase"] in ("planning", "running", "loading"):
                return self.send(409, {"error": "busy"})
            seed = int(req["seed"]) if str(req.get("seed", "")).strip() not in ("", "None") else ch.rig.random_seed()
            shapes = req.get("shapes") if req.get("shapes") in SimRig.SHAPES else ("mixed" if req.get("mixed") else "box")
            colors = req.get("colors") if req.get("colors") in SimRig.COLORS else "train"
            ch.stop_flag = False
            ch.cmds.put(("reset", (seed, max(1, min(int(req.get("count", 4)), 8)), shapes, colors)))
            return self.send(202, {})
        self.send(404, {})

    def log_message(self, fmt, *args):
        if "/api/state" not in self.path and "/api/frame" not in self.path:
            log.info("http " + fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=18800)
    ap.add_argument("--bind", nargs="+", default=["127.0.0.1"])
    ap.add_argument("--seed", type=int, default=91005)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--planner", choices=["rules", "gemma", "auto"], default="rules")
    ap.add_argument("--speech", choices=["typed", "browser", "parakeet"], default="parakeet" if speech.installed() else "typed")
    ap.add_argument("--gemma-url", default=os.environ.get("GEMMA_BASE_URL", DEFAULT_URL))
    ap.add_argument("--pick-budget", type=int, default=250, help="control steps without a pickup before the watchdog acts")
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "runs" / "chain")
    ap.add_argument("--rig", choices=["sim", "replay", "mock", "dry", "live"], default="sim",
                    help="sim = MuJoCo stand-in; replay = a recorded real session plays reality (no hardware); "
                         "dry = live cameras, arm read-only; live = live cameras and arm (needs --armed for torque)")
    ap.add_argument("--session", default="/tmp/so101-rec100/NoDepth_1705", help="replay: LeRobot session folder")
    ap.add_argument("--episode", type=int, default=0, help="replay: episode to play (the page's scene field changes it)")
    ap.add_argument("--checkpoint", help="real rig: LeRobot pretrained_model folder (Pi0.5 real v3)")
    ap.add_argument("--policy", choices=["auto", "replay", "hold", "ik"], default="auto",
                    help="auto = the checkpoint if given, else recorded actions (replay), IK teacher (mock) or hold (dry/live)")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--detector-device", default="cpu", help="brick detector: cpu | cuda | npu | gpu (OpenVINO on Intel)")
    ap.add_argument("--geometry", choices=["prep", "rig"], default="prep",
                    help="top-view geometry: the training prep's calib.json, or the rig camera calibration")
    ap.add_argument("--no-side-cutout", action="store_true")
    ap.add_argument("--armed", action="store_true", help="live only: torque on at start (owner present!); else use the page")
    ap.add_argument("--max-step-deg", type=float, default=3.0, help="real arm: max joint change per 30 Hz step")
    ap.add_argument("--torque-pct", type=int, default=50)
    ap.add_argument("--force-calib", action="store_true", help="allow torque although the EEPROM homing differs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if os.environ.get("SO101_SERVO_DR") != "real":
        log.warning("SO101_SERVO_DR is %r, the standing rule is 'real'", os.environ.get("SO101_SERVO_DR"))
    chain = Chain(args)
    servers = []
    for host in args.bind:
        srv = ThreadingHTTPServer((host, args.port), Handler)
        srv.chain = chain
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        log.info("chain page: http://%s:%d/", host, args.port)
    chain.run()


if __name__ == "__main__":
    main()
