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
import re
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue

import cv2
import numpy as np

from src.chain import chipstat, speech
from src.chain.gemma_client import DEFAULT_URL, FastChat
from src.chain.planner import is_stop, job_commands, plan_rules, verdict_drop
from src.chain.watchdog import Obs, PickWatchdog, WatchdogConfig

log = logging.getLogger("chain")

# brickd 12-06: a question about the table ("how many bricks are red?", "what colour is B12") is answered, not run
# as an instruction (and not appended to an open question as its answer). "can you / please ..." stay instructions.
_ASK_RE = re.compile(r"^\s*(what|which|where|how|who|why|is|are|does|did|was|were|tell me|wie|was|welche[rsmn]?|"
                                   r"wo|wieviele|sind|ist|gibt es)\b", re.I)
_DO_RE = re.compile(r"^\s*(can|could|would|will|please|bitte|kannst|k\u00f6nntest)\b", re.I)


# owner 2026-12-06 09:17 ("why is it putting all bricks in the same box"): Gemma, told "sort by defects" and then
# "put b5 into green", sent every remaining brick to green without inspecting. A sort-by-defect / by-colour sentence
# now runs the deterministic auto-sort (inspect each brick, class -> plate in code; skips unreachable bricks).
_SORT_RE = re.compile(r"\b(sort\w*|sortier\w*)\b", re.I)
_BY_CLASS_RE = re.compile(r"\b(defect\w*|class\w*|anomal\w*|inspect\w*|mark\w*|fehler\w*|cross|circle)\b", re.I)
_BY_COLOUR_RE = re.compile(r"\b(colou?r\w*|farbe\w*)\b", re.I)


_PLAIN_SORT_RE = re.compile(r"^\s*(please\s+|bitte\s+)?(sort|sortier\w*)(\s+(all|the|every|each|of|my|our|alle|die))*"
                            r"(\s+(bricks?|blocks?|steine?|klötze))?\s+(by|nach)(\s+(their|the|ihre[rn]?))?\s+(?P<by>\w+)"
                            r"(\s+(class(es)?|type))?\s*[.!]?\s*$", re.I)


_RULE_RE = re.compile(r"\b(into|in the|put|place|if|otherwise|else|->|then|corner|box|bowl|plate|bin|pink|purple|cyan|"
                      r"blue|green|red|orange|yellow|half circle|arc|line|row|grid|circle shape)\b", re.I)


def autosort_intent(text: str) -> str | None:
    """'class' / 'colour' for a sort-everything sentence without its own rule: "sort the bricks by defects", "please
    keep sorting after defect type" (owner 12:41: that went to Gemma and ended "Done" without inspecting), "sort by
    colour". A sentence that states its own rule or shape ("crosses into pink", "in a half circle", "put ...") goes to
    the planner (owner 09:25: "whenever I give it any sort command it always does sort by class")."""
    t = text or ""
    if not _SORT_RE.search(t):
        return None
    m = _PLAIN_SORT_RE.match(t)
    if m and _BY_CLASS_RE.fullmatch(m.group("by")):
        return "class"
    if m and _BY_COLOUR_RE.fullmatch(m.group("by")):
        return "colour"
    if _BY_CLASS_RE.search(t) and not _RULE_RE.search(t.replace("circle", "").replace("cross", "")):
        return "class"
    if re.search(r"\b(by|after|nach)\s+(their\s+|the\s+)?colou?rs?\b", t, re.I) and not _RULE_RE.search(
            re.sub(r"colou?rs?", "", t, flags=re.I)):
        return "colour"
    return None


_SHAPE_RE = re.compile(r"\b(half[ -]?circle|semi[ -]?circle|arc|curve|circle)\b", re.I)
_HUE_RE = re.compile(r"\b(hue|rainbow|colou?rs?|farbe\w*)\b", re.I)
_CLASS_TOK = [(re.compile(r"\bcross(es)?\b|\bkreuz\w*", re.I), ["cross"]),
              (re.compile(r"\bcircles?\b|\bkreis\w*", re.I), ["circle"]),
              (re.compile(r"\b(good|clean|fine|ok|okay|gut\w*|perfect)\b", re.I), ["clean"]),
              (re.compile(r"\b(defect\w*|damaged|broken|bad|faulty|anomal\w*)\b", re.I), ["circle", "defect", "uncertain"]),
              (re.compile(r"\b(other\w*|rest|remaining|else|everything else|anything else|sonst\w*)\b", re.I), ["_rest"])]
_BOX_TOK = [(re.compile(r"\b(purple|violet|lila)\b", re.I), "purple"), (re.compile(r"\bpink\b", re.I), "pink"),
            (re.compile(r"\b(cyan|blue|turquoise|blau)\b", re.I), "cyan"), (re.compile(r"\b(green|grün|gruen)\b", re.I), "green"),
            (re.compile(r"\bred\b", re.I), "red"), (re.compile(r"\borange\b", re.I), "orange"),
            (re.compile(r"\byellow\b", re.I), "yellow")]


def class_rules(text: str) -> dict:
    """Simple class -> box rules from the operator's words, in code: "if they have a cross put them in pink otherwise
    into green" -> {cross: pink, clean/circle/defect/uncertain: green}. Each class word takes the first box colour
    after it (before the next class word)."""
    t = text or ""
    hits = sorted((m.start(), m.end(), labels) for rx, labels in _CLASS_TOK for m in rx.finditer(t))
    boxes = sorted((m.start(), box) for rx, box in _BOX_TOK for m in rx.finditer(t))
    out, rest = {}, None
    for i, (st, en, labels) in enumerate(hits):
        nxt = hits[i + 1][0] if i + 1 < len(hits) else len(t)
        box = next((b for p, b in boxes if en <= p < nxt), None)
        if box is None:
            continue
        for lab in labels:
            if lab == "_rest":
                rest = box
            elif lab not in out:
                out[lab] = box
    if rest:
        for lab in ("clean", "cross", "circle", "defect", "uncertain"):
            out.setdefault(lab, rest)
    return out


def sort_route(text: str) -> dict | None:
    """Every sort instruction gets a code path, never the planner (owner 12:44: "make sure other sorts don't go to
    gemma"): a shape + hue/colour -> the arrangement in code; class words or class rules -> auto-sort by class (with
    the rules as its map); colour -> auto-sort by colour; any other sort -> auto-sort by class. None: not a sort."""
    t = text or ""
    if not _SORT_RE.search(t):
        return None
    if _SHAPE_RE.search(t) and (_HUE_RE.search(t) or not _BY_CLASS_RE.search(t)):
        return {"mode": "arrange", "shape": "arc", "order": "hue"}
    rules = class_rules(t)
    if rules or _BY_CLASS_RE.search(t):
        return {"mode": "class", "map": rules}
    if _HUE_RE.search(t):
        return {"mode": "colour"}
    return {"mode": "class", "map": {}}


def is_question(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and not _DO_RE.match(t) and (t.endswith("?") or bool(_ASK_RE.match(t)))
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


class _GateVeto(Exception):
    """The twin rehearsal did not finish the task and the gate is in 'gate' mode: the real worker does not run."""


class AttemptAborted(Exception):
    pass


def jpeg(rgb, q=82) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


# The page fetches every frame whose rev changed. 2026-12-06 08:57: all 10 frames got a new rev 3.6 times a second
# whether or not they changed (~640 kB per refresh, ~2.3 MB/s; Tailscale to the owner carries ~1.4 MB/s): the page
# fell behind and the streams stuttered. Now a frame is re-sent only when its pixels changed (a sparse signature),
# and the slow views at most this often (s); the live cameras (top, wrist, p_hand) as often as they change.
FRAME_MIN_S = {"overlay": 1.0, "fits": 0.5, "depth": 1.0, "textures": 2.0, "inspect_sheet": 2.0, "inspect_best": 1.0, "inspect": 0.5,
               "p_inspect": 0.5, "xo_top": 0.5, "twin": 0.5}


def frame_sig(rgb) -> bytes:
    a = np.asarray(rgb)
    return str(a.shape).encode() + np.ascontiguousarray(a[::17, ::23]).tobytes()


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
        chipstat.record("Gemma planner (gemma-4-E4B)", ms, "GPU (llama.cpp Vulkan)")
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

    def __init__(self, on_step, args=None):
        self.on_step = on_step
        self.env = self.ex = self.view = self.ids = None
        self.z0: dict[str, float] = {}
        self.target: str | None = None        # simulator name of the brick the current task is about
        # A VLA can drive the sim scene as well: any LeRobot checkpoint under ~/so101-models, switched on the page.
        from src.chain.rig_real import find_checkpoints
        self.device = getattr(args, "device", None) or "xpu"
        self.replan = int(getattr(args, "vla_replan", 0) or 0)    # 0 = the checkpoint's own n_action_steps
        self.checkpoints = find_checkpoints()
        self.policy, self._ckpt = None, None              # policy None = the scripted IK stand-in
        self.peter = None                                 # Peter's IK -> s4 grasp -> IK -> s4 release (src/chain/peter.py)
        self.stage_backends = {"policy": ("ik-standin", "scripted IK (stand-in)")}
        ck = getattr(args, "checkpoint", None)
        if ck:
            p = Path(ck)
            self.checkpoints = {p.parent.name: p, **self.checkpoints}
            if getattr(args, "policy", "auto") != "ik":
                self.set_policy(f"ckpt:{p.parent.name}")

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

    # ---- VLA on the sim scene ---------------------------------------------------------------------------
    def policy_options(self) -> list[tuple[str, str, bool, str]]:
        """(id, label, ready, what is missing) for the page's Policy card."""
        from src.chain.peter import S4
        opts = [("ik-standin", "scripted IK (stand-in)", True, "")]
        for name in self.checkpoints:
            opts.append((f"ckpt:{name}", f"VLA {name}", True, ""))
        if S4 in self.checkpoints:
            opts.append((f"peter:{S4}", "Peter: IK -> s4 grasp -> IK carry -> s4 release", True, ""))
        for name in self.checkpoints:            # GRAB+ / s4-low (s4 trained on; same inputs and prompts) in Peter's pipeline
            m = "s4-low" if "s4low" in name else "GRAB+" if "grabplus" in name else None
            if m:
                opts.append((f"peter:{name}", f"Peter: IK -> {m} grasp -> IK carry -> {m} release ({name})", True, ""))
        return opts

    def set_policy(self, pid: str) -> str:
        """Switch the sim policy. One model in memory at a time; loading a checkpoint can take a minute."""
        from src.chain.rig_real import LeRobotChunkPolicy, RigError
        self.peter = None
        if pid.startswith("peter:") and pid[6:] in self.checkpoints:
            from src.chain.peter import Peter
            self.policy, self._ckpt = None, None
            self.peter = Peter(str(self.checkpoints[pid[6:]]), self.device)
            self.stage_backends["policy"] = (pid, self.peter.label)
            return self.peter.label
        if pid == "ik-standin":
            self.policy, self._ckpt = None, None
            self.stage_backends["policy"] = ("ik-standin", "scripted IK (stand-in)")
            return "scripted IK (stand-in)"
        if pid.startswith("ckpt:") and pid[5:] in self.checkpoints:
            self.policy = None                           # free the old model before loading the next
            self._ckpt = None                            # a failed load must not leave the old label on the card
            self.stage_backends["policy"] = ("ik-standin", "scripted IK (stand-in)")
            import gc
            gc.collect()
            name = pid[5:]
            self.policy = LeRobotChunkPolicy(str(self.checkpoints[name]), self.device)
            self._ckpt = name
            self.stage_backends["policy"] = (f"ckpt:{name}", self.policy.label)
            return self.policy.label
        raise RigError(f"unknown policy {pid}")

    def _vla_pick(self, task, budget: int) -> dict:
        """Closed loop in the MuJoCo scene through the shared src/chain/sim_vla.py (views, joint units, prompt and
        horizon per checkpoint; the twin rehearsal of the real rig uses the same code)."""
        from src.chain.sim_vla import rollout
        e, name = self.env, task["brick_source"]
        dst_xy = None
        g = next((x for x in self.ids.goals if x.id == task.get("goal")), None)
        if g is not None:
            try:
                dst_xy = np.asarray(e.bin_position(g.name)[:2], float).copy()
            except Exception:                            # a goal without a sim body: run without the circle
                dst_xy = None
        r = rollout(e, self.policy, self._ckpt, name, dst_xy, budget, self.held,
                    z0=self.z0.get(name, float(e.brick_position(name)[2])), replan=self.replan)
        return {"ok": r["ok"], "detail": r["detail"]}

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
        if self.peter is not None and strategy != "scripted_ik":
            name = task["brick_source"]
            z0 = self.z0.get(name, float(self.env.brick_position(name)[2]))
            r = self.peter.grasp(self.env, self.ex.t, name, self.held, z0)
            if r["ok"]:
                self.ex.held, self.ex.lift_ref[name] = name, z0
            return {"ok": r["ok"], "detail": r["detail"]}
        if self.policy is not None and strategy != "scripted_ik":
            return self._vla_pick(task, budget)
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
        if self.peter is not None and self.ex.held == task["brick_source"]:
            g = next((x for x in self.ids.goals if x.id == task.get("goal")), None)
            src = getattr(g, "source_id", None) if g is not None else None          # the sim body (bin_good, ...)
            name = src if src in self.env.rnd.bins else None
            xy = self.env.bin_position(name)[:2] if name else np.asarray(task["goal_xyz"][:2], float)
            r = self.peter.carry_release(self.env, self.ex.t, task["brick_source"], xy, name)
            self.ex.held = None
            return {"ok": r["ok"], "detail": r["detail"]}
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
        self._frame_sent: dict[str, tuple[bytes, float]] = {}   # name -> (signature, when) of the frame on the page
        self._live_names: set = set()                     # frames the live loop owns (set once it has sent them)
        self._evidence: dict = {}                          # brick id -> (inspection evidence folder, its verdict)
        self.chip = chipstat.ChipMonitor(thread_names=chipstat.python_thread_names).start()   # GET /api/chip
        self.skips: dict = {}                              # brick source id -> (xy, reason, t): left out of plans
        self.events = deque(maxlen=400)
        self._eid = 0
        self.stop_flag = False
        self.session = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
        self.session.mkdir(parents=True, exist_ok=True)
        self.logfile = (self.session / "events.jsonl").open("a", buffering=1)
        self.wd = PickWatchdog(WatchdogConfig(pick_budget_steps=args.pick_budget))
        kind = getattr(args, "rig", "sim")
        if kind == "sim":
            self.rig = SimRig(self._on_step, args)
        elif kind in ("sort", "sort-fake"):  # Peter's sort demo script as the worker (src/chain/rig_sort.py)
            from src.chain.rig_sort import SortRig
            self.rig = SortRig(self._on_step, script_dir=args.sort_dir, fake=kind == "sort-fake", device=args.device,
                               top_still=args.sort_top, hand_still=args.sort_hand,
                               inspect_cls=args.inspect_cls, inspect_patchcore=args.inspect_patchcore,
                               detector_device=args.detector_device, inspect_device=args.inspect_device,
                               residual_gain=args.residual_gain, checkpoint=args.sort_policy,
                               grasp_lower_mm=args.grasp_lower_mm)
            threading.Thread(target=self._live_loop, daemon=True, name="live-frames").start()
        else:                            # replay | dry | live: the real-rig path (src/chain/rig_real.py)
            from src.chain.rig_real import RealRig
            self.rig = RealRig(self._on_step, source=kind, session=args.session, episode=args.episode,
                               checkpoint=args.checkpoint, policy=args.policy, device=args.device,
                               geometry=args.geometry, detector_device=args.detector_device,
                               side_cutout=not args.no_side_cutout, armed=args.armed, max_step_deg=args.max_step_deg,
                               torque_pct=args.torque_pct, force_calib=args.force_calib)
        self.wd.cfg.ladder = tuple(self.rig.ladder)
        self.fusion = None
        self._gate_worker = None
        if hasattr(self.rig, "fusion") or hasattr(self.rig, "gate_state"):
            # IK + VLA fusion (moves rehearsed in a physics twin, src/chain/fusion.py) and the generic
            # "try in sim, run in real" gate in front of any worker that reports gate_state()
            from src.chain.fusion import Fusion
            self.fusion = Fusion(self._twin_frame, self._twin_report, lambda: self.stop_flag,
                                 samples=getattr(args, "fusion_samples", 3), mode=getattr(args, "fusion_mode", "auto"))
            if hasattr(self.rig, "fusion"):
                self.rig.fusion = self.fusion
        self._arm_status = self.rig.arm_status() if hasattr(self.rig, "arm_status") else None
        if self.rig.pick_budget and args.pick_budget == 250:
            self.wd.cfg.pick_budget_steps = self.rig.pick_budget
        if kind in ("sort", "sort-fake"):
            self.wd.cfg.attempt_limit_steps = 10 ** 6
        self._wd_base = (self.wd.cfg.pick_budget_steps, self.wd.cfg.attempt_limit_steps)
        self.task = None                 # task the watchdog is watching
        self.steps_in_attempt = 0
        self.faults: list[str] = []
        self.pending = None              # (instruction, question) while the operator is being asked
        self.history = deque(maxlen=4)   # brickd 12-06: the last exchanges, for Gemma ("b5 too", "again")
        self._said = ""                  # the operator's own words of the instruction being run
        self.stt = speech.Parakeet()
        from src.chain import tts as _tts                 # robot lines spoken on this machine (--tts kokoro)
        self.tts = _tts.Speaker() if getattr(args, "tts", "off") == "kokoro" and _tts.installed() else None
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
            "live": {}, "world": {}, "scene": {}, "frames": {}, "arm": self._arm_status, "layout": None,
            "rehearsal": self.fusion.to_json() if self.fusion else None,
            "gate": {"mode": getattr(args, "gate", "advisory") if hasattr(self.rig, "gate_state") else "off",
                     "samples": 1, "available": hasattr(self.rig, "gate_state"), "worker": "sort demo in the twin (peter.py s4)",
                     "record": []},
            "config": {"realtime": True, "seed": args.seed if kind == "sim" else args.episode, "count": args.count,
                       "mixed": False, "shapes": "box", "colors": "train", "faults": [],
                       "gemma_url": args.gemma_url, "publish_every": int(getattr(self.rig, "publish_every", 3)),
                       "review_speech": False},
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
        if role == "robot" and getattr(self, "tts", None) is not None:
            self.tts.say(text)

    def set_layout(self, view):
        """Gemma's arrange tool laid out (or failed to lay out) a shape: the console draws it (state 'layout') in the
        twin and its Plan panel (owner 2026-12-06 10:40: "a proper visualiser for our geometric planning")."""
        with self.lock:
            n = (self.state.get("layout") or {}).get("n", 0) + 1
        view = {**view, "n": n, "t": round(time.time(), 3), "clock": time.strftime("%H:%M:%S"),
                "instruction": getattr(self, "_said", None) or self.state["chain"].get("instruction", "")}
        self.publish(layout=json.loads(json.dumps(view, default=str)))
        self.event("plan", "layout", f"arrange {view.get('shape')}: {'fits' if view.get('ok') else 'does not fit'}"
                   + (f" (adjusted {', '.join(view['adjusted'])})" if view.get("adjusted") else ""), {"n": n})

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

    # 8 fps (was 15): every live frame bumps the state rev, and the twin console re-renders everything on each new
    # state (Firefox ~37 % CPU at 18 revs/s); the kiosk froze first under load (owner 12:47 "FIX THE FREEZES")
    LIVE_FPS = float(os.environ.get("SO101_LIVE_FPS", "8"))

    def _live_loop(self):
        """The overhead and hand cameras on the page at up to LIVE_FPS (rig.live_now(): the camera readers' newest
        pictures), independent of the chain's 3-4 Hz refresh. Only changed pictures are encoded and announced."""
        last = {}
        while not hasattr(self, "state"):                 # started while the Chain is still being built
            time.sleep(0.2)
        while True:
            t0 = time.time()
            try:
                live = self.rig.live_now() if hasattr(self.rig, "live_now") else {}
                kw = {}
                for name, rgb in live.items():
                    if rgb is None or last.get(name) is rgb:
                        continue
                    last[name] = rgb
                    with self.lock:
                        rev = self.state["rev"] + 1
                    t_j = time.perf_counter()
                    self.frames[name] = (rev, jpeg(rgb, 75))
                    chipstat.record("live video (JPEG encode)", 1000 * (time.perf_counter() - t_j), "CPU")
                    self._live_names.add(name)
                    kw[name] = rev
                if kw:
                    self.publish(frames={k: v[0] for k, v in self.frames.items()})
                if hasattr(self.rig, "detect_now") and self.rig.detect_now():
                    self._last_views = 0.0                    # a new detection: publish world + tracker views now
                # owner 12:36 "brick tracking is completely broken" / "doesn't update tracking in the UI": the world and
                # the tracker views were only published from the chain thread (arm steps, or idle); auto-sort's
                # "waiting for more bricks" loop only sleeps. Publish them from here whenever nobody did for 0.7 s.
                if time.time() - getattr(self, "_last_views", 0.0) > 0.7:
                    self.refresh_views()
            except Exception:
                log.exception("live frames")
                time.sleep(1.0)
            time.sleep(max(0.005, 1.0 / self.LIVE_FPS - (time.time() - t0)))

    def refresh_views(self, world=True):
        if not hasattr(self, "_views_lock"):
            self._views_lock = threading.Lock()
        if not self._views_lock.acquire(timeout=2.0):     # the live loop and the chain thread both call this
            return
        try:
            self._last_views = time.time()
            self._refresh_views(world)
        finally:
            self._views_lock.release()

    def _refresh_views(self, world=True):
        if world and getattr(self.rig, "ids", None) is None:
            world = False                                  # before the first look (start-up): frames only
        frames = self.rig.frames(self._highlight)
        with self.lock:
            rev = self.state["rev"] + 1
        now = time.time()
        for name, rgb in frames.items():
            if name in self._live_names:                  # the live loop sends the newest camera pictures
                continue
            sig, sent = frame_sig(rgb), self._frame_sent.get(name)
            if sent is not None and (sent[0] == sig or now - sent[1] < FRAME_MIN_S.get(name, 0.0)):
                continue                                  # unchanged, or a slow view sent moments ago
            self._frame_sent[name] = (sig, now)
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

    # ---- IK + VLA fusion: the twin's rehearsals ------------------------------------------------------------
    def _twin_frame(self, rgb):
        """A rehearsal frame: shown live as frame 'twin' (the rehearsal itself runs faster than real time)."""
        with self.lock:
            rev = self.state["rev"] + 1
        self.frames["twin"] = (rev, jpeg(rgb, 75))
        self.publish(frames={k: v[0] for k, v in self.frames.items()})

    def _twin_report(self, att=None):
        if att is not None:
            last = getattr(att, "_reported", None)
            if att.status != last:
                att._reported = att.status
                text = {"rehearsing": f"rehearsal {att.id}: {att.phase} {att.brick} with {att.strategy} in the twin",
                        "waiting": f"rehearsal {att.id} reached the goal in the twin: approve it to play it on the arm",
                        "executed": f"rehearsal {att.id} ({att.strategy}) is played on the arm"}.get(
                    att.status, f"rehearsal {att.id} {att.status}: {att.real or att.detail}")
                self.event("policy", "rehearsal", text, att.to_json())
                if att.status == "waiting":
                    self.chat("robot", f"Rehearsal {att.id} ({att.strategy}) worked in the twin. Approve it to run it on the arm.",
                              {"ask": True})
                if att.status in ("rehearsing", "reached", "failed", "executed"):
                    self.stage("policy", status="active", detail=text)
        self.publish(rehearsal=self.fusion.to_json())

    # ---- try in sim, run in real (generic gate in front of the rig's worker) --------------------------------
    def _gate(self, task):
        """Rehearse the task in the twin with the sim twin of the worker before the real worker runs. -> {ok, detail}
        or None when the gate is off. Modes: advisory (always run, show and log the twin's verdict), gate (run only
        a task the twin finished), approve (a finished rehearsal waits for the operator)."""
        g = self.state["gate"]
        if self.fusion is None or g["mode"] == "off" or not hasattr(self.rig, "gate_state"):
            return None
        from src.chain.fusion import Stop
        try:
            want = getattr(self.rig, "gate_checkpoint", lambda: None)()
            if self._gate_worker is None or (want and str(want) != getattr(self._gate_worker, "checkpoint", None)):
                from src.chain.peter import S4, Peter
                from src.chain.rig_real import find_checkpoints
                # the same checkpoint the real worker loads (the sort script's own lookup), else ~/so101-models;
                # reloaded when the page switches the worker's checkpoint (s4 <-> GRAB+)
                path = want or find_checkpoints().get(S4)
                if path is None:
                    raise RuntimeError(f"no {S4} checkpoint under ~/so101-models")
                self._gate_worker = None
                self.stage("policy", status="active",
                           detail=f"loading the sim twin of the worker ({Path(str(path)).name}) for the gate…")
                self._gate_worker = Peter(str(path), getattr(self.args, "gate_device", "cpu"))
                self._gate_worker.checkpoint = str(path)
            world, q = self.rig.gate_state()
            sub = dict(task)
            if not any(b.get("name") == task.get("brick_source") for b in world.get("bricks", [])):
                sub["brick_source"] = None
            self.stage("policy", status="active", detail=f"twin: rehearsing {task['brick']}" +
                       (f" -> {task['goal']}" if task.get("goal") else ""))
            plan = self.fusion.rehearse_pick(world, q, sub, peter=self._gate_worker, samples=int(g["samples"]),
                                             ik_fallback=False)
            ok, detail, att = plan.ok, plan.detail, plan.attempt
            pick_ok, place_ok = plan.ok, None
            if ok and task.get("goal_xyz") is not None:
                place = self.fusion.rehearse_place(sub)
                place_ok = place.ok
                ok, detail, att = place.ok, detail + " | " + place.detail, place.attempt or att
            if ok and g["mode"] == "approve" and att is not None:
                self.fusion.mode = "approve"
                try:
                    if not self.fusion.wait_approval(att):
                        return {"ok": False, "detail": "the operator rejected the rehearsal"}
                finally:
                    self.fusion.mode = "auto"
        except Stop:
            raise StopRequested()
        except Exception as exc:                     # a broken twin never blocks the real worker
            log.exception("gate")
            self.event("policy", "gate", f"twin rehearsal failed ({type(exc).__name__}: {exc}); running the worker anyway")
            return None
        self.event("policy", "gate", f"twin {'finished' if ok else 'did NOT finish'} {task['brick']}: {detail}")
        return {"ok": ok, "detail": detail, "pick_ok": pick_ok, "place_ok": place_ok}

    def _gate_record(self, task, gate, result):
        """Calibration of the gate: what the twin said against what the real worker did."""
        g = dict(self.state["gate"])
        rec = {"brick": task["brick"], "goal": task.get("goal"), "twin_pick": gate.get("pick_ok"),
               "twin_place": gate.get("place_ok"), "real_pick": result["ok"]}
        g["record"] = (g["record"] + [rec])[-50:]
        agree = sum(r["twin_pick"] == r["real_pick"] for r in g["record"])
        g["agreement"] = f"pick {agree}/{len(g['record'])}"
        self.publish(gate=g)
        self.event("policy", "gate", f"twin pick {'yes' if gate.get('pick_ok') else 'no'}"
                   + ("" if gate.get("place_ok") is None else f", twin place {'yes' if gate['place_ok'] else 'no'}")
                   + f"; real pick {'ok' if result['ok'] else 'failed'} (agreement so far {g['agreement']})", rec)

    def _fusion_budget(self, on: bool):
        """A rehearsed move is played whole: its pick may need more steps than a policy run is given."""
        pick, limit = self._wd_base
        self.wd.cfg.pick_budget_steps = max(pick, 700) if on else pick
        self.wd.cfg.attempt_limit_steps = max(limit, 1100) if on else limit
        self.publish(watchdog=self.wd.to_json())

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

    BRICK_REACH, GOAL_REACH = 0.44, 0.43      # m from the base: further = refused before the arm moves

    def _reach_problem(self, task) -> str | None:
        """Owner 10:44: "if they are so far clearly out of reach skip the pickup and directly complain"."""
        ids = self.rig.ids
        if ids is None:
            return None
        b = next((x for x in ids.bricks if x.id == task.get("brick")), None)
        if b is not None and float(np.hypot(*b.xyz[:2])) > self.BRICK_REACH:
            return (f"{b.id} is out of the arm's reach ({100 * float(np.hypot(*b.xyz[:2])):.0f} cm from the base, "
                    f"max {100 * self.BRICK_REACH:.0f}): please move it closer")
        g = next((x for x in ids.goals if x.id == task.get("goal")), None)
        if g is not None and not self._goal_reachable(g):
            return (f"{g.id} ({g.color}) is out of the arm's reach ({100 * float(np.hypot(*g.xyz[:2])):.0f} cm from "
                    f"the base): please move it closer")
        return None

    def _goal_reachable(self, g) -> bool:
        """A plate/bowl is reachable when its part nearest the base (3.5 cm inside the rim) is within GOAL_REACH."""
        near = float(np.hypot(*g.xyz[:2])) - max(float(getattr(g, "radius", 0.0)) - 0.035, 0.0)
        return near <= self.GOAL_REACH

    def pick(self, task) -> dict:
        why = self._reach_problem(task)
        if why:                                    # nothing moves
            if why.startswith(str(task.get("brick"))):
                self._skip(self.rig.ids, task.get("brick"), "out of the arm's reach")
            self.event("watchdog", "unreachable", why)
            self.chat("robot", why)
            return {"ok": False, "detail": why}
        idx = self._run_steps(task, "first")
        steps = self.state["chain"]["steps"]
        last = self._run_steps(task, "last")
        # an inspection follows this pick: a worker that carries right after its grasp (the sort demo) must hold
        # the brick and wait for the drop-off Gemma picks from the report
        nxt = steps[last + 1]["text"].lower() if last + 1 < len(steps) else ""
        task["hold"] = bool(not task.get("goal") and (nxt.startswith("ik investigate") or nxt.startswith("drop off at place")))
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
            gate = self._gate(task) if strategy != "scripted_ik" and not fault else None
            try:
                if gate is not None and not gate["ok"] and self.state["gate"]["mode"] == "gate":
                    raise _GateVeto(gate["detail"])
                result = self.rig.attempt_pick(task, strategy, fault, self.wd.cfg.pick_budget_steps)
                if gate is not None:
                    self._gate_record(task, gate, result)
            except _GateVeto as exc:
                result = {"ok": False, "detail": f"not run on the arm: {exc}", "by": "gate"}
                self.event("policy", "gate", f"the twin vetoed {task['brick']}: {exc}")
            except AttemptAborted as exc:
                result = {"ok": False, "detail": str(exc), "by": "watchdog"}
                self.event("watchdog", "abort", f"attempt {n} stopped: {exc}", {"steps": self.steps_in_attempt})
            except RuntimeError as exc:
                if not any(c.__name__ == "RigError" for c in type(exc).__mro__):   # SortError etc. are rig errors too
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
            if any(w in str(result.get("detail", "")) for w in ("out of the arm's reach", "unreachable", "out of reach",
                                                                  "not seen near its place")):
                self._skip(self.rig.ids, task.get("brick"), "failed: " + str(result["detail"])[:70])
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

    def _goal_now(self, task):
        """Bowls and plates move: before a drop-off, look again and take the goal's position now (by its ID)."""
        if not task.get("goal") or not str(task["goal"]).startswith("G"):
            return
        try:
            self.rig.refresh(self.rig.ids)
        except Exception as exc:                 # a refresh is optional; never fail the place on it
            log.warning("goal refresh: %s", exc)
            return
        g = next((x for x in self.rig.ids.goals if x.id == task["goal"]), None)
        if g is None or task.get("goal_xyz") is None:
            return
        moved = 1000 * float(np.linalg.norm(np.asarray(g.xyz[:2], float) - np.asarray(task["goal_xyz"][:2], float)))
        if moved > 10:
            self.event("world", "goal_moved", f"{task['goal']} moved {moved:.0f} mm since the plan: dropping at its new place")
        task["goal_xyz"] = [round(float(v), 4) for v in g.xyz[:3]]
        task["goal_source"] = g.source_id

    def place(self, task) -> dict:
        idx = self._run_steps(task, "last")
        self._goal_now(task)
        self.step_status(idx, "running", "carrying")
        self.task = task
        while True:
            self.stage("policy", status="active", detail=f"place {task['brick']} at {task['goal']}")
            try:
                result = self.rig.place(task)
            except RuntimeError as exc:
                if not any(c.__name__ == "RigError" for c in type(exc).__mro__):   # SortError etc. are rig errors too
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
        self._record_decision(task, result)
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
        self._note_evidence(brick_id, report)
        return report

    # owner 11:35: three groups: good / cross / other problems
    WHY = {"clean": "it is good", "cross": "it has a cross", "circle": "it has another problem (a circle mark)",
           "defect": "it has another problem (the anomaly score)", "uncertain": "it has another problem (the inspection was not sure)"}

    def _why_text(self, brick_id, goal, label, seen="") -> str:
        """Owner 09:37 / 09:45: "put into X box because it is ..." (no "because we saw")."""
        where = f"the {goal.color} box" if goal is not None and getattr(goal, "color", None) else (
            f"{goal.id}" if goal is not None else "a box")
        return f"Put {brick_id} into {where} because {self.WHY.get(str(label), f'it is {label}')}"

    def _note_evidence(self, brick_id, report):
        """Remember an inspection's evidence folder until the brick is dropped (decision.json goes there)."""
        if isinstance(report, dict) and report.get("evidence"):
            self._evidence[brick_id] = (report["evidence"], {k: report.get(k) for k in (
                "label", "verdict", "score", "decided_by", "reason", "routine", "early_exit")})

    def _record_decision(self, task, result):
        """Owner 09:35: "record all input data and decision of the anomaly things for review". After the drop-off of
        an inspected brick: decision.json in its evidence folder (what the inspection said, which goal and plate it
        went to, who chose that, whether it landed) + a line in the day's index.jsonl."""
        ent = self._evidence.pop(task.get("brick"), None)
        if not ent:
            return
        d, insp = ent
        try:
            ids = getattr(self.rig, "ids", None)
            goal = next((g for g in ids.goals if g.id == task.get("goal")), None) if ids is not None else None
            chain = self.state.get("chain") or {}
            rec = {"t": round(time.time(), 3), "clock": time.strftime("%H:%M:%S"), "brick": task.get("brick"),
                   "inspection": insp, "goal": task.get("goal"), "goal_colour": getattr(goal, "color", None),
                   "goal_xyz": task.get("goal_xyz"),
                   "chosen_by": task.get("decision") or {"planner": chain.get("planner"), "instruction": chain.get("instruction")},
                   "placed": bool(result.get("ok")), "detail": result.get("detail"),
                   "grasp_policy": self.backend("policy")}
            Path(d, "decision.json").write_text(json.dumps(rec, indent=1, default=str))
            with open(Path(d).parent / "index.jsonl", "a") as f:
                f.write(json.dumps({"kind": "decided", "dir": Path(d).name, **rec}, default=str) + "\n")
        except Exception:
            log.exception("decision record")

    def refresh(self, ids):
        self.rig.refresh(ids)
        self._apply_skips(self.rig.ids)
        self.refresh_views()

    SKIP_S = 900.0                                         # a skip expires after this long (s)

    def _apply_skips(self, ids):
        """Owner 10:17: "it always gets stuck on B1-B3 and asks me if I want to ignore them; if I say yes it just
        asks again": every instruction re-planned from scratch. Bricks that failed (out of reach, not seen) or that
        the operator said to ignore stay out of every plan (scene: SKIPPED) until they move > 3 cm, the operator
        names them again, or SKIP_S passes."""
        if ids is None:
            return ids
        now = time.time()
        for b in ids.bricks:                   # keyed by the brick ID (stable since the 11:08 position tracking)
            sk = self.skips.get(b.id)
            if sk is None:
                continue
            xy, why, t = sk
            if now - t > self.SKIP_S or (xy is not None and float(np.linalg.norm(np.asarray(b.xyz[:2]) - xy)) > 0.03):
                self.skips.pop(b.id, None)
                continue
            b.skipped = why
        return ids

    def _skip(self, ids, brick_id, why):
        b = next((x for x in (ids.bricks if ids is not None else []) if x.id == brick_id), None)
        if b is not None:
            self.skips[b.id] = (np.asarray(b.xyz[:2], float), why, time.time())
            b.skipped = why

    def _operator_skips(self, text):
        """'ignore B1 to B3', 'skip B2 and B5', 'leave B4' -> skipped; 'try B1 again', 'retry B2' -> not anymore."""
        ids = self.rig.ids
        if ids is None:
            return
        t = text or ""
        named = set()
        for a, b in re.findall(r"\bB(\d+)\s*(?:-|to|bis|through)\s*B?(\d+)\b", t, re.I):
            named |= {f"B{i}" for i in range(int(a), int(b) + 1)}
        named |= {f"B{i}" for i in re.findall(r"\bB(\d+)\b", t, re.I)}
        if re.search(r"\b(ignore|skip|leave|forget|ignorier\w*|lass\w*)\b", t, re.I):
            for bid in named:
                self._skip(ids, bid, "the operator said to leave it out")
        elif re.search(r"\b(again|retry|include|nochmal|wieder)\b", t, re.I):
            for b in ids.bricks:
                if b.id in named:
                    self.skips.pop(b.id, None)
                    b.skipped = None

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

    def scene_now(self):
        """For the re-planning planner after a drop-off: the IDs and planner picture after one fresh look."""
        t0 = time.time()
        while getattr(self.rig, "_last_world", None) is not None and self.rig._last_world < t0 + 0.3 and time.time() - t0 < 4:
            if self.stop_flag:
                raise StopRequested()
            time.sleep(0.1)
        self.rig.refresh(self.rig.ids)
        self._apply_skips(self.rig.ids)
        self.refresh_views()
        return self.rig.ids, self.rig.overlay

    def answer_question(self, text: str):
        """A question about the table: Gemma answers from the scene (counted by code); nothing moves, an open
        question to the operator stays open."""
        from src.orchestrator.gemma import Orchestrator, scene_counts
        ids = self.rig.ids
        if ids is None:
            self.chat("robot", "I have not looked at the table yet.")
            return
        self.stage("plan", status="active", detail="answering a question")
        t0 = time.perf_counter()
        try:
            answer = Orchestrator(TracingChat(self.gemma(), self)).answer(text, ids, self.rig.overlay, history=list(self.history))
        except Exception as exc:
            log.exception("answer")
            answer = f"The planner did not answer ({str(exc)[:80]}). What I see: {scene_counts(ids)}"
        self.stage("plan", status="ok", latency_ms=round((time.perf_counter() - t0) * 1000), detail="answered a question")
        self.event("plan", "answer", answer)
        self.history.append(f"question {text.strip()!r} -> answered: {answer!r}")
        self.chat("robot", answer)
        self.publish(phase="asking" if self.pending else "idle")

    def run_instruction(self, text: str):
        if hasattr(self.rig, "forget_seen"):              # owner 13:19: no sides of bricks carried over between prompts
            try:
                self.rig.forget_seen()
            except Exception:
                log.exception("forget seen")
        if hasattr(self.rig, "goal_notes"):
            self.rig.goal_notes = {}                       # the class labels belong to the defect sort only
        if is_question(text) and self.backend("plan") != "rules":
            return self.answer_question(text)
        route = sort_route(text) if hasattr(self.rig, "attempt_pick") and hasattr(self, "run_autosort") else None
        if route is not None:
            self.pending = None
            self._said = text.strip()
            if route["mode"] == "arrange":
                self.history.append(f"{text.strip()!r} -> arrangement by hue (code)")
                return self.run_code_arrange(text, route)
            by = route["mode"]
            if route.get("map"):
                self.chat("planner", "Your rules: " + ", ".join(f"{k} -> {v}" for k, v in route["map"].items())
                          + "; the rest as usual (good -> green, cross -> purple, other problems -> blue).")
            else:
                self.chat("planner", f"Sorting every brick by {'defect class (inspected one by one)' if by == 'class' else 'colour'}"
                                     " with the auto-sort; bricks the arm cannot reach are skipped.")
            self.history.append(f"{text.strip()!r} -> auto-sort by {by}" + (f" with {route['map']}" if route.get("map") else ""))
            return self.run_autosort({"by": by, "map": route.get("map") or {}, "keep": True})
        self._said = text.strip()
        if self.pending:
            instruction, question = self.pending
            alone = self.backend("plan") != "gemma" and plan_rules(text, self.rig.ids)["status"] == "ok"
            text = text if alone else f"{instruction} {text}" if self.backend("plan") == "rules" else \
                f"{instruction}\n(You asked the operator: {question!r}. The operator answered: {text!r})"
            self._said = f"{instruction.splitlines()[0]} (asked {question!r}, answered {self._said!r})"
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
                    self._operator_skips(self._said or text)
                    self._apply_skips(ids)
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
        if status in ("clarify", "done"):    # brickd 12-06: steps of the plan that did not run: on hold while the
            with self.lock:                  # operator is asked (the answer re-plans them), gone when the run is done
                steps = [dict(x) for x in self.state["chain"]["steps"]]
            if any(x["status"] == "pending" for x in steps):
                steps = [{**x, "status": "paused", "detail": "on hold: waiting for your answer"} if x["status"] == "pending" else x
                         for x in steps] if status == "clarify" else [x for x in steps if x["status"] != "pending"]
                self.set_chain(steps=steps)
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

    def run_code_arrange(self, text, route):
        """The hue arrangement without the planner (owner 12:44)."""
        from src.orchestrator.gemma import Orchestrator
        self.rig.refresh(self.rig.ids)
        ids = self._apply_skips(self.rig.ids)
        orch = Orchestrator(None, fuse_pick_place=self.rig.fuse_pick_place, replan=True, on_layout=self.set_layout)
        self.publish(phase="running")
        self.set_chain(instruction=text, planner="code: arrangement by hue", status="running", steps=[])
        self.stage("plan", status="ok", detail="arrangement by hue in code (no planner)")
        plan = orch.run_code_arrange(text, ids, self, shape=route.get("shape", "arc"), order=route.get("order", "hue"))
        self.event("plan", "plan", f"code arrangement: {plan.status} ({plan.seconds} s)", {"commands": plan.commands,
                   "explanation": plan.explanation})
        if plan.explanation:
            self.chat("planner", plan.explanation)
        self.chat("robot", "Done." if plan.status == "done" else f"I stopped with status '{plan.status}'.")
        self.set_chain(status="done" if plan.status == "done" else "failed")
        self.publish(phase="idle")
        return plan.status

    def _plan_gemma(self, text, ids) -> str:
        from src.orchestrator.gemma import Orchestrator
        tracer = TracingChat(self.gemma(), self)
        orch = Orchestrator(tracer, fuse_pick_place=self.rig.fuse_pick_place, replan=True, on_layout=self.set_layout)
        self.publish(phase="running")
        self.set_chain(status="running")
        plan = orch.run(text, ids, self.rig.overlay, executor=self, history=list(self.history))
        did = ", ".join(orch.moved) or "nothing moved"
        self.history.append(f"{self._said!r} -> {plan.status}: {did}"
                            + (f"; you asked: {plan.question!r}" if plan.status == "clarify" else ""))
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
            try:
                cmd, arg = self.cmds.get(timeout=0.3)
            except Empty:                    # idle: keep the live cameras and the tracker view current on the page
                if getattr(self.rig, "live_frames", False) and self.state["phase"] in ("idle", "asking"):
                    try:
                        self.refresh_views()
                    except Exception:
                        log.exception("idle refresh")
                continue
            self.stop_flag = False
            try:
                if cmd == "reset":
                    self.reset(*arg)
                elif cmd == "policy":
                    t0 = time.perf_counter()
                    try:
                        label = self.rig.set_policy(arg)
                        self._fusion_budget(str(arg).startswith("fusion:"))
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
                elif cmd == "autosort":
                    try:
                        self.run_autosort(arg)
                    finally:
                        self._autosort_waiting = False
                elif cmd == "separate":
                    self.stage("arm", status="active", detail="running through touching bricks")
                    r = self.rig.separate(arg)
                    self.event("arm", "separate", r["detail"], r)
                    self.chat("robot", ("Separated: " if r["ok"] else "Could not separate: ") + r["detail"])
                    self.stage("arm", status="idle", detail=r["detail"][:80])
                    time.sleep(2.0)
                    self.refresh_views()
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

    # ---- auto-sort: no text, no planner, every free brick into its plate as fast as the worker goes ---------
    # owner 2026-12-06 10:41: "green is fine, purple is for crosses, blue is for all other defects (circles, anomalib
    # scores etc)"; the camera's plates are pink / cyan / green: purple -> the pink plate, blue -> the cyan one
    AUTOSORT_CLASS = {"clean": "green", "cross": "purple", "circle": "blue", "defect": "blue", "uncertain": "blue"}
    AUTOSORT_COLOUR = {"green": "green", "blue": "cyan"}            # the sort demo's own rule; the rest -> pink

    def _goal_for(self, want: str):
        """A goal by ID (G2) or plate colour (cyan also matches blue)."""
        ids = self.rig.ids
        w = str(want or "").strip()
        g = next((x for x in ids.goals if x.id.lower() == w.lower()), None)
        if g is None:
            alias = {"cyan": ("cyan", "blue"), "blue": ("blue", "cyan"), "purple": ("purple", "violet", "pink"),
                     "pink": ("pink", "purple")}.get(w.lower(), (w.lower(),))
            g = next((x for x in ids.goals if (x.color or "").lower() in alias), None)
        return g

    def run_autosort(self, cfg: dict):
        by = cfg.get("by", "class")
        cmap = {**self.AUTOSORT_CLASS, **(cfg.get("map") or {})}
        self.pending, t0, done, failed, tried = None, time.time(), [], [], {}
        sweeps, waiting, far = 0, False, set()     # far: goal IDs found out of reach (their bricks are skipped)
        self.set_chain(instruction=f"auto-sort all bricks by {by}", planner="auto-sort", status="running", steps=[])
        self.chat("system", f"Auto-sort by {by}: " + (", ".join(f"{k} -> {v}" for k, v in cmap.items()) if by == "class"
                  else "green -> green, blue -> cyan, the rest -> pink") + ". STOP ends it.")
        if by == "class":                          # owner 12:36: label the boxes with the classes they take
            notes = {}
            for label, plate in cmap.items():
                g = self._goal_for(plate)
                if g is not None:
                    name = {"clean": "good", "cross": "cross"}.get(label, "other problems")
                    if name not in notes.get(g.id, ""):
                        notes[g.id] = (notes.get(g.id, "") + " / " + name).strip(" /")
            self.rig.goal_notes = notes
        far_g = [g for g in self.rig.ids.goals if not self._goal_reachable(g)]
        if far_g:
            far |= {g.id for g in far_g}
            self.chat("robot", "Out of the arm's reach, please move closer: " + ", ".join(
                f"{g.id} ({g.color}, {100 * float(np.hypot(*g.xyz[:2])):.0f} cm)" for g in far_g)
                + ". Their bricks stay where they are.")
        self.publish(phase="running")
        self.stage("plan", status="ok", backend=self.backend("plan"), detail=f"auto-sort by {by} (no planner)")
        while True:
            ids = self.rig.ids
            # a second pass for misses; never a brick already in a plate (09:42: B25, sorted earlier, was picked again,
            # the script drops bricks inside plates from its list and the chain waited on it for minutes)
            free = [b for b in ids.bricks if b.pickable and not b.in_goal and tried.get(b.id, 0) < 2]
            # no sweeps through touching bricks here any more (owner 10:42 "what is going on with the sort": after
            # the drops failed it ran the gripper through the arranged bricks 3x); the "separate" command still can
            if False and not free and getattr(self.rig, "clusters", None) and sweeps < 3:
                # touching bricks the worker can't grasp one by one: run through them, look again, go on
                r = self.rig.separate()
                sweeps += 1
                self.event("arm", "separate", r["detail"], r)
                self.chat("robot", "Touching bricks: " + r["detail"])
                time.sleep(3.0)
                continue
            if not free:
                if cfg.get("keep") and not self.stop_flag:
                    # keep running (owner 04:50): wait for bricks laid on the table; a brick that left the free set
                    # (sorted, or picked up by hand) may come back and is then sorted again
                    if not waiting:
                        self.chat("robot", "Table sorted; waiting for more bricks (STOP ends auto-sort).")
                        self.publish(phase="running")
                    waiting = True
                    self._autosort_waiting = True          # POST /api/recalibrate may run now (arm parked, no task)
                    names = {x.id for x in ids.bricks if x.pickable}
                    tried = {k: v for k, v in tried.items() if k in names}
                    time.sleep(2.0)
                    continue
                break
            lk = self._recal_lk()
            if not lk.acquire(timeout=0.05):              # the camera is being recalibrated: look again after it
                time.sleep(0.3)
                continue
            waiting = False
            self._autosort_waiting = False
            lk.release()
            b = min(free, key=lambda x: float(np.hypot(x.xyz[0] - 0.28, x.xyz[1])))
            pre = None
            if by == "colour":
                g = self._goal_for(self.AUTOSORT_COLOUR.get((b.color or "").lower(), "pink"))
                if g is not None and g.id in far:          # its plate is out of reach: leave the brick
                    tried[b.id] = 2
                    failed.append(f"{b.id}: {g.id} out of reach")
                    continue
                texts = [f"Pick up brick {b.id}", f"Drop off at goal object {g.id if g else '?'}"]
            else:
                g = None
                texts = [f"Pick up brick {b.id}", "IK investigate", "Drop off at goal object (by the inspection)"]
                pre = None
                try:
                    pre = getattr(self.rig, "pre_inspect", lambda _b: None)(b.id)
                except Exception:
                    log.exception("pre-inspection")
                if pre and not pre.get("label"):
                    self.event("policy", "pre_inspection", f"{b.id}: overhead faces " + ", ".join(
                        f"{k} " + (f"{v['mark']} {v['mark_p']:.2f}" if v['mark_p'] > v['clean_p'] else f"clean {v['clean_p']:.2f}")
                        for k, v in pre["faces"].items()), pre)
                    pre = None
                if pre:                                     # decided from above: pick straight to its plate
                    g = self._goal_for(cmap.get(pre["label"], cmap.get("defect", "pink")))
                    self._note_evidence(b.id, pre)
                    self.event("policy", "inspection", f"{b.id}: {pre['label']} (overhead) {pre['reason']}", pre)
                    texts = [f"Pick up brick {b.id}", self._why_text(b.id, g, pre["label"], "seen from above")]
            self._batch_base = 0
            self.set_chain(steps=[{"n": i + 1, "text": t, "status": "pending", "detail": "", "attempts": 0}
                                  for i, t in enumerate(texts)])
            task = {"kind": "vla", "skill": "pick_place" if g is not None else "pick", "prompt": None, "brick": b.id,
                    "brick_source": b.source_id, "brick_xyz": [float(v) for v in b.xyz[:3]],
                    "goal": g.id if g is not None else None, "goal_source": g.source_id if g is not None else None,
                    "goal_xyz": [float(v) for v in g.xyz[:3]] if g is not None else None, "params": {},
                    "steps": [1, 2] if g is not None else [1]}
            if by == "colour" and g is None:
                tried[b.id] = 1
                failed.append(f"{b.id} (no plate for {b.color})")
                continue
            r = self.pick(task)
            if not r["ok"]:
                # out of the worker's reach: a second pass can't help (04:30: B1 was tried twice in a row, 4 s each)
                reach = any(w in r["detail"] for w in ("out of the arm's reach", "unreachable"))
                stuck = "would not take" in r["detail"]           # lies against a plate: a second pass can't help
                if stuck:
                    self.chat("robot", f"{b.id} lies against a plate, I can't pick it there: please slide it free.")
                tried[b.id] = 2 if reach or stuck else tried.get(b.id, 0) + 1
                failed.append(f"{b.id}: {r['detail'][:80]}")
                continue
            label = pre["label"] if pre else ""
            if by == "class" and not pre:
                rep = self.investigate(b.id, b.source_id, version=0)
                label = rep.get("label") or rep.get("verdict") or "uncertain"
                g = self._goal_for(cmap.get(label, cmap.get("defect", "pink")))
                if g is None:
                    g = next(iter(ids.goals), None)
                steps = [dict(s) for s in self.state["chain"]["steps"]]
                where = "hand camera" if str(rep.get("early_exit") or "").endswith("hand camera") else "station"
                steps[2]["text"] = self._why_text(b.id, g, label, f"seen at the {where}")
                self.set_chain(steps=steps)
                task = {**task, "skill": "place", "goal": g.id, "goal_source": g.source_id,
                        "goal_xyz": [float(v) for v in g.xyz[:3]], "steps": [3]}
            if by == "class":
                task["decision"] = {"by": "auto-sort class map", "label": label, "map": cmap,
                                    "plate": cmap.get(label, cmap.get("defect", "pink"))}
                gg = next((x for x in ids.goals if x.id == task.get("goal")), None)
                self.chat("robot", self._why_text(b.id, gg, label, "seen from above" if pre else "inspected"))
            p = self.place(task)
            if not p["ok"] and "out of reach" in str(p.get("detail", "")) and task.get("goal"):
                if task["goal"] not in far:
                    far.add(task["goal"])
                    self.chat("robot", f"{task['goal']} is out of the arm's reach: please move it closer; I leave its "
                                       "bricks where they are until then.")
            (done if p["ok"] else failed).append(f"{b.id}" + (f" {label}" if label else "") + f" -> {task['goal']}"
                                                 + ("" if p["ok"] else f" ({p['detail'][:60]})"))
            tried[b.id] = 2                   # sorted (or its drop failed): not again
        took = time.time() - t0
        self.set_chain(status="done")
        self.chat("robot", f"Auto-sort done in {took:.0f} s: {len(done)} sorted" + (f" ({', '.join(done)})" if done else "")
                  + (f"; not sorted: {'; '.join(failed)}" if failed else "") + ".")
        self.event("chain", "autosort", f"{len(done)} sorted, {len(failed)} not, {took:.0f} s",
                   {"done": done, "failed": failed, "by": by, "map": cmap})
        self.publish(phase="idle")

    # ---- camera recalibration (POST /api/recalibrate) -------------------------------------------------------
    def _recal_lk(self) -> threading.Lock:
        return self.__dict__.setdefault("_recal_lock", threading.Lock())

    def _recal_refusal(self) -> str | None:
        """Why the camera can't be recalibrated now (None = it can): only while the arm is still: chain idle or asking,
        or auto-sort waiting for bricks (no task on the worker)."""
        phase = self.state.get("phase")
        if phase in ("idle", "asking"):
            return None
        if phase == "running" and getattr(self, "_autosort_waiting", False) and getattr(self.rig, "task", None) is None:
            return None
        return (f"The arm is busy ({phase}): recalibrate when the chain is idle or auto-sort waits for bricks "
                f"(or press Stop first).")

    def recalibrate(self, req: dict) -> tuple[int, dict]:
        """The overhead camera was knocked: re-base it on the chain's own live frames (src/chain/topcam_recal.py, the
        same computation as scripts/recal_topcam.py), write the files (backups) and hot-reload the arm's map and the
        tracker. {"force": re-base even below 3 px, "dry_run": measure only, "frames": 6}. The before/after picture
        becomes frame 'recal'."""
        from src.chain import topcam_recal as R
        lk = self._recal_lk()
        if not lk.acquire(blocking=False):
            return 409, {"ok": False, "error": "a recalibration is already running"}
        try:
            why = self._recal_refusal()
            if why:
                return 409, {"ok": False, "error": why}
            self.event("perception", "recal", "recalibrating the overhead camera on live frames")
            try:
                res = R.live_recalibrate(self.rig, n=max(2, min(int(req.get("frames", 6)), 12)),
                                         force=bool(req.get("force")), dry_run=bool(req.get("dry_run")),
                                         paths=getattr(self, "recal_paths", None))
            except R.RecalError as exc:
                pic = exc.picture
                if pic is not None:
                    self._recal_frame(pic)
                self.event("perception", "recal_refused", str(exc))
                self.chat("system", f"Camera not recalibrated: {exc}")
                return 422, {"ok": False, "error": str(exc), "frame": "recal" if pic is not None else None}
            except Exception as exc:
                log.exception("recalibrate")
                self.event("perception", "error", f"recalibrate: {type(exc).__name__}: {exc}")
                return 500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            lk.release()
        res["frame"] = "recal"
        self._recal_frame(res.pop("picture"))
        self.event("perception", "recal_done" if res["changed"] else "recal_checked", res["message"],
                   {k: v for k, v in res.items() if k != "per_frame"})
        self.chat("robot" if res["changed"] else "system", res["message"])
        if res["changed"]:
            with self.lock:
                self.state = {**self.state, "recal": {"clock": time.strftime("%H:%M:%S"), "shift_px": res["shift_px"],
                                                      "message": res["message"], "n": (self.state.get("recal") or {}).get("n", 0) + 1}}
            self.publish()
        return 200, res

    def _recal_frame(self, bgr):
        with self.lock:
            rev = self.state["rev"] + 1
        self.frames["recal"] = (rev, jpeg(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.publish(frames={k: v[0] for k, v in self.frames.items()})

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
        if isinstance(req.get("residual"), dict) and hasattr(self.rig, "residual_gain"):
            self.rig.residual_gain = float(np.clip(float(req["residual"].get("gain", self.rig.residual_gain)), 0.0, 1.0))
            self.event("policy", "config", f"grasp residual gain {self.rig.residual_gain:.2f} (0 = off)")
            self.publish(config={**self.state["config"], "residual_gain": self.rig.residual_gain})
        if isinstance(req.get("gate"), dict):
            gg = dict(self.state["gate"])
            if req["gate"].get("mode") in ("off", "advisory", "gate", "approve") and gg.get("available"):
                gg["mode"] = req["gate"]["mode"]
            if "samples" in req["gate"]:
                gg["samples"] = int(np.clip(int(req["gate"]["samples"]), 1, 5))
            self.publish(gate=gg)
            self.event("policy", "config", f"try-in-sim gate: {gg['mode']}, {gg['samples']} rehearsal(s) per task")
        if isinstance(req.get("rehearsal"), dict) and self.fusion:
            self.fusion.configure(req["rehearsal"])
            self.event("policy", "config", "rehearsal settings changed", self.fusion.to_json())
            self.publish(rehearsal=self.fusion.to_json())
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
            chipstat.record("speech-to-text (Parakeet TDT 0.6B)", 1000 * took, "CPU (onnxruntime)")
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
        if path == "/api/chip":                        # what uses which part of the chip (src/chain/chipstat.py)
            return self.send(200, ch.chip.snapshot())
        if path == "/api/tts":                         # GET /api/tts?text=...: the sentence as a WAV (Kokoro)
            from urllib.parse import parse_qs
            from src.chain import tts as _tts
            text = (parse_qs(query).get("text") or [""])[0][:400]
            if not text or not _tts.installed():
                return self.send(400 if not text else 501, {"error": "text= missing" if not text else "kokoro-onnx not installed"})
            spk = ch.tts or getattr(ch, "_tts_api", None) or _tts.Speaker()
            ch._tts_api = spk
            return self.send(200, spk.wav(text), "audio/wav")
        if path == "/api/state":
            with ch.lock:
                st = ch.state
            if query == f"after={st['rev']}":
                return self.send(204, b"")
            return self.send(200, {**st, "events": list(ch.events)[-160:]})
        if path.startswith("/api/frame/"):
            frame = ch.frames.get(path.rsplit("/", 1)[-1])
            return self.send(200, frame[1], "image/jpeg") if frame else self.send(404, b"")
        if path.startswith("/api/rehearsal"):
            return self.rehearsal_get(ch, path)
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
            if ch.pending and ch.task is None:   # brickd 12-06: Stop also drops an open question, so the next message is a
                ch.pending = None                # new instruction, not an answer appended to the old one (a B9 loop)
                ch.set_chain(status="stopped")
                ch.publish(phase="idle")
                ch.chat("system", "Stopped. The open question is dropped; give a new instruction.")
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
        if self.path == "/api/rehearsal":       # {"approve": true|false, "id": n} or settings {"mode", "samples", ...}
            if ch.fusion is None:
                return self.send(404, {"error": "this rig has no twin rehearsal"})
            if "approve" in req:
                try:
                    return self.send(200, {"msg": ch.fusion.decide(req.get("id"), bool(req["approve"]))})
                except ValueError as exc:
                    return self.send(409, {"error": str(exc)})
            return self.send(*ch.configure({"rehearsal": req}))
        if self.path == "/api/separate":         # {"cluster": n} or {} for every cluster of touching bricks
            if not hasattr(ch.rig, "separate"):
                return self.send(404, {"error": "this rig cannot separate bricks"})
            if ch.state["phase"] in ("planning", "running", "loading"):
                return self.send(409, {"error": "busy; press Stop first"})
            ch.cmds.put(("separate", req.get("cluster")))
            return self.send(202, {})
        if self.path == "/api/autosort":        # {"by": "class"|"colour", "map": {"circle": "cyan", ...}}
            if ch.state["phase"] in ("planning", "running", "loading"):
                return self.send(409, {"error": "busy; press Stop first"})
            if req.get("by", "class") not in ("class", "colour"):
                return self.send(400, {"error": "by: class or colour"})
            ch.stop_flag = False
            ch.cmds.put(("autosort", {"by": req.get("by", "class"), "map": req.get("map") or {},
                                      "keep": bool(req.get("keep", True))}))
            return self.send(202, {})
        if self.path == "/api/recalibrate":     # the overhead camera was knocked: re-base it live (no restart)
            return self.send(*ch.recalibrate(req))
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

    def rehearsal_get(self, ch, path):
        """/api/rehearsal (all attempts), /api/rehearsal/<id> (one), .../frame/<i> and .../sheet (JPEG)."""
        if ch.fusion is None:
            return self.send(404, {"error": "this rig has no twin rehearsal"})
        parts = path.strip("/").split("/")[2:]
        if not parts:
            return self.send(200, ch.fusion.to_json())
        att = ch.fusion.get(int(parts[0])) if parts[0].isdigit() else None
        if att is None:
            return self.send(404, {"error": "no such rehearsal"})
        if len(parts) == 1:
            return self.send(200, att.to_json())
        if parts[1] == "sheet":
            img = ch.fusion.sheet(att)
            return self.send(200, img, "image/jpeg") if img else self.send(404, b"")
        if parts[1] == "frame" and len(parts) > 2 and parts[2].lstrip("-").isdigit():
            i = int(parts[2])
            if -len(att.frames) <= i < len(att.frames):
                return self.send(200, att.frames[i], "image/jpeg")
        return self.send(404, b"")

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
    ap.add_argument("--tts", choices=["off", "kokoro"], default="off",
                    help="speak the robot's chat lines on this machine (Kokoro, src/chain/tts.py)")
    ap.add_argument("--gemma-url", default=os.environ.get("GEMMA_BASE_URL", DEFAULT_URL))
    ap.add_argument("--pick-budget", type=int, default=250, help="control steps without a pickup before the watchdog acts")
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "runs" / "chain")
    ap.add_argument("--rig", choices=["sim", "replay", "mock", "dry", "live", "sort", "sort-fake"], default="sim",
                    help="sim = MuJoCo stand-in; replay = a recorded real session plays reality (no hardware); "
                         "dry = live cameras, arm read-only; live = live cameras and arm (needs --armed for torque); "
                         "sort = Peter's sort demo script drives the real arm; sort-fake = the same on a fake arm")
    ap.add_argument("--session", default="/tmp/so101-rec100/NoDepth_1705", help="replay: LeRobot session folder")
    ap.add_argument("--episode", type=int, default=0, help="replay: episode to play (the page's scene field changes it)")
    ap.add_argument("--checkpoint", help="real rig: LeRobot pretrained_model folder (Pi0.5 real v3)")
    ap.add_argument("--policy", choices=["auto", "replay", "hold", "ik"], default="auto",
                    help="auto = the checkpoint if given, else recorded actions (replay), IK teacher (mock) or hold (dry/live)")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--detector-device", default="auto",
                    help="brick detector: auto (NPU when OpenVINO has one, else CPU) | cpu | cuda | npu | gpu")
    ap.add_argument("--inspect-device", default="auto",
                    help="PatchCore: auto (iGPU when OpenVINO has one, else CPU) | CPU | GPU | NPU")
    ap.add_argument("--geometry", choices=["prep", "rig"], default="prep",
                    help="top-view geometry: the training prep's calib.json, or the rig camera calibration")
    ap.add_argument("--gate", choices=("off", "advisory", "gate", "approve"), default="advisory",
                    help="try in sim, run in real: rehearse each task in the twin first (rigs with gate_state: sort)")
    ap.add_argument("--gate-device", default="cpu", help="device of the twin's s4 (the real one keeps the XPU)")
    ap.add_argument("--inspect-cls", default=None,
                    help="IK investigate: the mark classifier (Ultralytics .pt or OpenVINO folder; classes e.g. circle, "
                         "cross, clean). Default: IntelHack/so101-sorter-vision vision_v6r (renders)")
    ap.add_argument("--inspect-patchcore", default=None,
                    help="IK investigate: PatchCore OpenVINO model.xml or folder (+ calibration.json). Default: "
                         "IntelHack/so101-anomalib-inspection patchcore_v1")
    ap.add_argument("--grasp-lower-mm", type=float, default=0.0,
                    help="--rig sort: push the grasp's commanded gripper point this much lower below 6 cm (s4-low closed "
                         "too high on the real arm: sag + elbow zero offset); the script's floor guard still applies")
    ap.add_argument("--residual-gain", type=float, default=0.6,
                    help="--rig sort: pull s4's grasp descent toward the brick centre (0 = off; real s4 grasps closed "
                         "12 mm short in x on average, centred in sim)")
    ap.add_argument("--sort-policy", default="s4",
                    help="--rig sort: the script's grasp/release checkpoint: s4, grabplus (~/so101-models/"
                         "grabplus_latest, scripts/pull_grabplus.sh --intel), s4low (~/so101-models/s4low_latest, "
                         "scripts/pull_grabplus.sh --model s4low --intel), xo (~/so101-models/xo_latest: XO navigates too) "
                         "or a checkpoint folder; switchable on the page (also sort:xo-ik)")
    ap.add_argument("--sort-dir", default=None,
                    help="--rig sort: folder with smolvla_grasp_test.py and its helpers (default: home, as ~/sort_demo)")
    ap.add_argument("--sort-top", default=None, help="--rig sort-fake: the still top picture (1280x720)")
    ap.add_argument("--sort-hand", default=None, help="--rig sort-fake: the still hand picture")
    ap.add_argument("--fusion-samples", type=int, default=3,
                    help="IK + VLA fusion: VLA tries in the twin per pick rung before the IK teacher is tried")
    ap.add_argument("--fusion-mode", choices=("auto", "approve"), default="auto",
                    help="auto: a rehearsal that reached its goal is played at once; approve: the operator approves it")
    ap.add_argument("--vla-replan", type=int, default=0,
                    help="sim VLA: actions executed per chunk before re-planning; 0 = the checkpoint's own "
                         "n_action_steps (50 for our pi0.5 runs). Lower values restart the approach: measured "
                         "closest approach 10 -> >29 mm, 25 -> 48 mm, 50 -> 15 mm")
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
