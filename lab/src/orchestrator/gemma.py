"""Gemma orchestrator: natural language -> chosen targets -> command chain -> VLA/IK tasks.

Gemma gets the operator instruction, the overhead image with ID overlays (B# bricks, G# goal objects, Q## quadrants)
and the same scene as a text table. It works through tools:

    describe_scene()                         the ID table again (cheap re-read for small models)
    choose_targets(pairs, reasoning)         commit to [{pick, drop}, ...]; the tool resolves and checks them
    submit_command_chain(commands, ...)      the final chain; parsed, validated and compiled, errors go back to Gemma
    ask_operator(question)                   the instruction is ambiguous or impossible

Any OpenAI-compatible chat endpoint works (llama.cpp ``llama-server --jinja``, Ollama, vLLM, OpenVINO Model Server,
Google AI Studio's OpenAI endpoint). Configure with GEMMA_BASE_URL / GEMMA_MODEL / GEMMA_API_KEY.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.orchestrator.commands import (EXAMPLES, INVESTIGATE_ROUTINES, ChainError, Command, compile_chain,
                                       parse_chain, resolve_drop, resolve_pick, validate)
from src.orchestrator.scene import ID_RE, Goal, Quadrant, SceneIds, normalize_id

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "gemma-4-E4B-it"

SYSTEM_PROMPT = """You are the task orchestrator of an SO-101 robot arm that sorts toy bricks on a table.
You never move the robot yourself. You turn the operator's instruction into a short command chain; a
vision-language-action (VLA) policy executes picks and drop-offs, scripted IK executes inspections.

The overhead image is labelled:
- B1, B2, ...  bricks (white labels). Grey labels are not pickable (hidden or already in a goal object).
- G1, G2, ...  goal objects (cyan): bins, bowls, plates; a dashed circle is a drop spot with no receptacle.
- Q<col><row>  table quadrants (thin amber grid). col 1 is the image left, row 1 the image top; the scene table
  gives each quadrant's position name (top-left, bottom-right, ...), use it for words like 'bottom-left'.
The robot base is at the bottom edge of the image, so image left is the robot's left and image top is far away.

Work in this order:
1. Read the scene table (call describe_scene if you need it again) and look at the image.
2. Call choose_targets with the brick IDs to pick and the destination IDs, plus your reasoning
   (drop "inspect" when the destination depends on the inspection result).
   Fix anything the tool reports before going on.
3. Call submit_command_chain with the command lines. If it reports errors, fix them and submit again.
Never guess. Call ask_operator instead of choosing when:
- more than one pickable brick fits the description (e.g. "the blue brick" with two blue bricks), or
- the instruction says what to pick but not where to put it, or
- the request is impossible with the commands below.

Command lines (use exactly these forms, one action per line):
  Pick up brick <B#>
  Pick up quadrant <Q##>        only when that quadrant holds exactly one pickable brick
  IK investigate                inspect the held brick in front of the inspection camera
  IK investigate v2             extended inspection (more angles, slower)
  Drop off at goal object <G#>
  Drop off at quadrant <Q##>    place the brick on the table at the centre of that quadrant
Rules: the gripper holds one brick at a time; every pick is followed by exactly one drop-off; investigate only while
holding a brick and only when the operator asks for an inspection/check or the destination depends on it;
never pick a brick that is not pickable; keep the chain as short as the instruction allows.

Inspections: "IK investigate" is a tool. It shows the held brick to the inspection camera and returns an inspection
report: verdict clean / defect / uncertain, a score from 0 (normal) to 1 (anomalous), the clean/reject thresholds
and a reason. You do not need to know how the score is computed; act on the verdict.
- If the drop-off depends on the result (sorting good vs. defective), END the chain with "IK investigate".
  You get the report and then decide the drop-off.
- clean -> drop off at the goal object whose role is 'good'; defect -> the goal object whose role is 'reject'
  (unless the operator named other destinations).
- uncertain -> call rerun_inspection (first version 2 for more angles, then extra frames). If it is still
  uncertain after two reruns, treat it as a defect and say so in the explanation.
- If the operator already fixed the destination, call continue_chain to keep the planned drop-off."""

TOOLS = [
    {"type": "function", "function": {
        "name": "describe_scene",
        "description": "Return the table of brick, goal-object and quadrant IDs with colours, shapes and locations.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "choose_targets",
        "description": "Commit to the bricks to pick and where each one goes. Returns the resolved objects or errors.",
        "parameters": {"type": "object", "properties": {
            "pairs": {"type": "array", "description": "One entry per brick to move, in execution order.",
                      "items": {"type": "object", "properties": {
                          "pick": {"type": "string", "description": "Brick ID (B#) or quadrant ID (Q##) to pick."},
                          "drop": {"type": "string", "description": "Goal object ID (G#) or quadrant ID (Q##), or "
                                   "\"inspect\" when the destination is decided by the IK investigate result."}},
                          "required": ["pick", "drop"]}},
            "reasoning": {"type": "string", "description": "Why these targets satisfy the instruction."}},
            "required": ["pairs", "reasoning"]}}},
    {"type": "function", "function": {
        "name": "submit_command_chain",
        "description": "Submit the final command chain. Returns errors to fix, or the compiled robot tasks.",
        "parameters": {"type": "object", "properties": {
            "commands": {"type": "array", "items": {"type": "string"},
                         "description": "Command lines, e.g. " + "; ".join(EXAMPLES[:3]) + "."},
            "explanation": {"type": "string", "description": "One sentence for the operator."}},
            "required": ["commands"]}}},
    {"type": "function", "function": {
        "name": "ask_operator",
        "description": "Ask the operator a clarifying question when the instruction is ambiguous or impossible.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]


@dataclass
class Plan:
    instruction: str
    status: str = "failed"                 # ok (planned) | done (executed) | clarify | failed
    commands: list[str] = field(default_factory=list)   # every command submitted, in order
    tasks: list[dict] = field(default_factory=list)
    selection: dict | None = None          # last successful choose_targets result
    explanation: str = ""
    question: str = ""
    trace: list[dict] = field(default_factory=list)
    executed: list[dict] = field(default_factory=list)      # step results when an executor runs the chain
    inspections: list[dict] = field(default_factory=list)   # anomaly reports (investigate + reruns)
    seconds: float = 0.0

    def to_json(self) -> dict:
        return self.__dict__.copy()


EXECUTION_TOOLS = [
    {"type": "function", "function": {
        "name": "rerun_inspection",
        "description": "Inspect the held brick again (more views/frames). Evidence accumulates with earlier frames.",
        "parameters": {"type": "object", "properties": {
            "version": {"type": "integer", "enum": [1, 2], "description": "1 = standard, 2 = wider rolls + wrist pitch"},
            "extra_frames": {"type": "integer", "description": "Additional frames per view (0-6)."},
            "reason": {"type": "string"}},
            "required": ["version"]}}},
    {"type": "function", "function": {
        "name": "continue_chain",
        "description": "Keep the remaining planned commands after the inspection and run them.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}},
]
PLANNING = ("describe_scene", "choose_targets", "submit_command_chain", "ask_operator")
AFTER_INSPECTION = ("rerun_inspection", "continue_chain", "submit_command_chain", "ask_operator", "describe_scene")
AFTER_FAILURE = ("submit_command_chain", "ask_operator", "describe_scene")


class ChatClient:
    """Minimal OpenAI-compatible /chat/completions client (stdlib only)."""

    def __init__(self, base_url=None, model=None, api_key=None, timeout=180.0, temperature=0.2, think=False,
                 max_tokens=1536):
        self.base_url = (base_url or os.environ.get("GEMMA_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("GEMMA_MODEL") or DEFAULT_MODEL
        self.api_key = api_key if api_key is not None else os.environ.get("GEMMA_API_KEY", "")
        self.timeout, self.temperature, self.think, self.max_tokens = timeout, temperature, think, max_tokens

    def __call__(self, messages, tools):
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.temperature, "max_tokens": self.max_tokens,
                # Gemma 4 thinking switch (llama.cpp / vLLM chat-template kwargs; ignored elsewhere).
                "chat_template_kwargs": {"enable_thinking": bool(self.think)}}
        req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json",
                                      **({"Authorization": "Bearer " + self.api_key} if self.api_key else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Gemma endpoint {self.base_url} returned {exc.code}: {exc.read()[:500]!r}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Gemma endpoint {self.base_url} unreachable: {exc.reason}") from exc
        return data["choices"][0]["message"]


def image_part(rgb: np.ndarray) -> dict:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("could not encode the overlay image")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf).decode()}}


class Orchestrator:
    """Plan (and optionally execute) an instruction. With an executor the loop is closed: after every IK investigate
    the anomaly report goes back to Gemma, which reruns the inspection or decides the drop-off."""

    def __init__(self, chat=None, *, max_turns: int = 8, fuse_pick_place: bool = True, send_image: bool = True,
                 max_reruns: int = 3, max_failures: int = 2):
        self.chat = chat or ChatClient()
        self.max_turns, self.fuse, self.send_image = max_turns, fuse_pick_place, send_image
        self.max_reruns, self.max_failures = max_reruns, max_failures
        self.executor = None
        self._reset_run()

    def _reset_run(self):
        self.holding: str | None = None      # brick ID in the gripper (execution only)
        self.inspected: str | None = None    # brick ID whose report Gemma is deciding on
        self.remaining: list[str] = []       # planned commands after the last investigate
        self.batch: list[dict] = []          # tasks of the latest accepted submission
        self.batch_cmds: list[str] = []
        self.reruns = 0

    # ---- tools ------------------------------------------------------------------------------------------------
    def tool_describe_scene(self, ids: SceneIds, plan: Plan, **_):
        return {"scene": ids.describe(), "holding": self.holding}

    def tool_choose_targets(self, ids: SceneIds, plan: Plan, pairs=(), reasoning="", **_):
        if isinstance(pairs, str):
            pairs = json.loads(pairs) if pairs.strip() else []
        if isinstance(pairs, dict):     # a single pair sent without the list
            pairs = [pairs]
        errors, resolved = [], []
        if not pairs:
            errors.append("pairs is empty; give at least one {pick, drop}")
        used: set[str] = set()
        for i, pair in enumerate(pairs, 1):
            if not isinstance(pair, dict) or not pair.get("pick") or not pair.get("drop"):
                errors.append(f"pair {i}: needs both 'pick' and 'drop', got {pair!r}")
                continue
            p, d = str(pair["pick"]), str(pair["drop"])
            by_inspection = d.strip().lower() in ("inspect", "inspection", "ik investigate")
            p, d = normalize_id(p), ("inspect" if by_inspection else normalize_id(d))
            where = f"pair {i} ({p} -> {d})"
            pick = Command("pick_quadrant" if p.startswith("Q") else "pick_brick", p)
            brick = resolve_pick(pick, ids, errors, where, exclude=used)
            if by_inspection:   # sorting: destination follows the inspection verdict (good / reject role)
                if brick is not None:
                    used.add(brick.id)
                    roles = ", ".join(f"{g.role} -> {g.id}" for g in ids.goals if g.role in ("good", "reject"))
                    resolved.append({"pick": p, "brick": brick.id,
                                     "brick_desc": f"{brick.color} {brick.kind} in {brick.quadrant}", "drop": "inspect",
                                     "drop_desc": f"decided by IK investigate ({roles or 'no good/reject goals in the scene'})"})
                continue
            drop = Command("drop_quadrant" if d.startswith("Q") else "drop_goal", d)
            target = resolve_drop(drop, ids, errors, where)
            if brick is None or target is None:
                continue
            used.add(brick.id)
            goal, xyz = target
            resolved.append({"pick": p, "brick": brick.id, "brick_desc": f"{brick.color} {brick.kind} in {brick.quadrant}",
                             "drop": d, "drop_desc": _drop_desc(ids.get(d), goal)})
        if errors:
            return {"ok": False, "errors": errors}
        lookalikes = []
        chosen = {pair["brick"] for pair in resolved}
        for pair in resolved:
            brick = ids.get(pair["brick"])
            # a same-colour brick that is picked in this selection too ("both red bricks") is not ambiguous
            twins = [b.id for b in ids.bricks if b.pickable and b.id not in chosen and b.color == brick.color]
            if twins:
                lookalikes.append(f"{', '.join(twins)} {'is' if len(twins) == 1 else 'are'} also {brick.color}; if the "
                                  f"instruction does not single out {brick.id} (shape, size, position), call ask_operator")
        plan.selection = {"pairs": resolved, "reasoning": str(reasoning)}
        result = {"ok": True, "pairs": resolved,
                  "next": "Now call submit_command_chain. Add 'IK investigate' lines only if an inspection is wanted."}
        if lookalikes:
            result["check"] = lookalikes
        return result

    def tool_submit_command_chain(self, ids: SceneIds, plan: Plan, commands=(), explanation="", **_):
        try:
            parsed = parse_chain(_as_list(commands))
            tasks = compile_chain(parsed, ids, fuse_pick_place=self.fuse, holding=self.holding, open_end=True)
        except ChainError as exc:
            return {"ok": False, "errors": exc.errors, "allowed_forms": EXAMPLES,
                    **({"holding": self.holding} if self.holding else {})}
        plan.status, plan.explanation = "ok", str(explanation)
        self.batch_cmds = [c.text() for c in parsed]
        self.batch = [t.to_json() for t in tasks]
        plan.commands += self.batch_cmds
        plan.tasks += self.batch
        out = {"ok": True, "commands": self.batch_cmds, "tasks": len(tasks)}
        if parsed[-1].op == "investigate":
            out["note"] = "The chain pauses after the inspection; you will get the inspection report and decide the drop-off."
        return out

    def tool_ask_operator(self, ids: SceneIds, plan: Plan, question="", **_):
        plan.status, plan.question = "clarify", str(question)
        return {"ok": True}

    def tool_rerun_inspection(self, ids: SceneIds, plan: Plan, version=2, extra_frames=0, reason="", **_):
        if self.executor is None or not self.inspected:
            return {"ok": False, "errors": ["no inspected brick is in the gripper"]}
        if self.reruns >= self.max_reruns:
            return {"ok": False, "errors": [f"rerun limit ({self.max_reruns}) reached; decide now (uncertain -> treat as defect)"]}
        version = int(version)
        if version not in INVESTIGATE_ROUTINES:
            return {"ok": False, "errors": [f"version must be one of {sorted(INVESTIGATE_ROUTINES)}"]}
        self.reruns += 1
        brick = ids.get(self.inspected)
        report = self.executor.investigate(brick.id, brick.source_id, version, int(np.clip(int(extra_frames or 0), 0, 6)))
        report["rerun"] = self.reruns
        plan.inspections.append(report)
        lost = report.get("lost") or report.get("verdict") == "error"
        plan.executed.append({"step": f"rerun inspection v{version}", "ok": not lost,
                              "detail": report.get("warning") or report.get("reason", "")})
        if lost:
            return {"ok": False, **self._lost(ids, brick), "report": report}
        return {"ok": True, "report": report, "remaining_planned": self.remaining,
                "next": "Decide: continue_chain, submit_command_chain with the drop-off, or rerun_inspection."}

    def _lost(self, ids, brick) -> dict:
        """The brick fell out of the gripper: update the scene and tell Gemma where it is now."""
        self.executor.refresh(ids)
        self.holding = self.inspected = None
        self.remaining = []
        b = ids.get(brick.id)
        where = f"in {b.in_goal}" if b.in_goal else (f"on the table in {b.quadrant}" if b.quadrant else "off the grid")
        return {"errors": [f"{brick.id} slipped out of the gripper during the inspection and now lies {where}; "
                           "nothing is held. Pick it up again (and re-inspect) or ask_operator."],
                "holding": None, "brick_now": where}

    def tool_continue_chain(self, ids: SceneIds, plan: Plan, reason="", **_):
        if not self.remaining:
            return {"ok": False, "errors": ["nothing was planned after the inspection; submit the drop-off with "
                                            "submit_command_chain"]}
        return self.tool_submit_command_chain(ids, plan, self.remaining, reason or "continue as planned")

    # ---- agent loop -------------------------------------------------------------------------------------------
    def plan(self, instruction: str, ids: SceneIds, overlay_rgb: np.ndarray | None = None) -> Plan:
        """Plan only (no robot). A chain may end with IK investigate: the drop-off is then decided at run time."""
        return self.run(instruction, ids, overlay_rgb, executor=None)

    def run(self, instruction: str, ids: SceneIds, overlay_rgb: np.ndarray | None = None, executor=None,
            on_event=None) -> Plan:
        t0 = time.monotonic()
        self.executor = executor
        self._reset_run()
        plan = Plan(instruction)
        text = (f"Operator instruction: {instruction.strip()}\n\nScene:\n{ids.describe()}\n\n"
                "Investigate routines: " + "; ".join(f"v{k}: {v['description']}" for k, v in INVESTIGATE_ROUTINES.items()))
        content = [{"type": "text", "text": text}]
        if overlay_rgb is not None and self.send_image:
            content.append(image_part(overlay_rgb))
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        tools, failures = PLANNING, 0
        while True:
            plan.status = "failed"
            self._converse(messages, ids, plan, tools)
            if plan.status != "ok" or executor is None:
                break
            event = self._execute_batch(ids, plan, on_event)
            if event["kind"] == "done":
                plan.status = "done"
                break
            if event["kind"] == "inspected":
                tools = AFTER_INSPECTION
                messages.append({"role": "user", "content": json.dumps({
                    "event": "inspection finished", "holding": self.holding, "report": event["report"],
                    "remaining_planned": self.remaining,
                    "decide": "continue_chain, submit_command_chain (start with the drop-off), or rerun_inspection"})})
            else:
                failures += 1
                if failures > self.max_failures:
                    plan.status = "failed"
                    break
                tools = AFTER_FAILURE
                messages.append({"role": "user", "content": json.dumps({
                    "event": "step failed", "step": event["step"], "detail": event["detail"], "holding": self.holding,
                    "decide": "submit_command_chain to retry or change the plan, or ask_operator"})})
        plan.seconds = round(time.monotonic() - t0, 2)
        return plan

    def _execute_batch(self, ids, plan, on_event=None) -> dict:
        ex = self.executor
        for task in self.batch:
            steps = [self.batch_cmds[i - 1] for i in task["steps"]]
            if task["skill"] in ("pick", "pick_place"):
                result = ex.pick(task)
                plan.executed.append({"step": steps[0], **result})
                if on_event:
                    on_event("pick", task, result)
                if not result["ok"]:
                    self.holding = None
                    return {"kind": "failed", "step": steps[0], "detail": result["detail"]}
                self.holding = task["brick"]
            if task["skill"] in ("place", "pick_place"):
                result = ex.place(task)
                plan.executed.append({"step": steps[-1], **result})
                ex.refresh(ids)
                if on_event:
                    on_event("place", task, result)
                self.holding = None
                if not result["ok"]:
                    return {"kind": "failed", "step": steps[-1], "detail": result["detail"]}
            if task["kind"] == "ik":
                version = int(task["skill"].rsplit("v", 1)[-1])
                report = ex.investigate(task["brick"], task["brick_source"], version)
                plan.inspections.append(report)
                plan.executed.append({"step": steps[0], "ok": report.get("verdict") != "error",
                                      "detail": report.get("reason", "")})
                if on_event:
                    on_event("inspect", task, report)
                if report.get("verdict") == "error" or report.get("lost"):
                    self.inspected = task["brick"]
                    info = self._lost(ids, ids.get(task["brick"]))
                    return {"kind": "failed", "step": steps[0], "detail": info["errors"][0]}
                self.inspected, self.reruns = task["brick"], 0
                self.remaining = self.batch_cmds[task["steps"][-1]:]
                self.batch, self.batch_cmds = [], []
                return {"kind": "inspected", "report": report}
        self.batch, self.batch_cmds = [], []
        return {"kind": "done"}

    def _converse(self, messages, ids, plan, allowed) -> None:
        schema = [t for t in TOOLS + EXECUTION_TOOLS if t["function"]["name"] in allowed]
        tools = {name: getattr(self, "tool_" + name) for name in allowed}
        for _ in range(self.max_turns):
            msg = self.chat(messages, schema)
            calls = msg.get("tool_calls") or []
            reasoning = msg.get("reasoning_content") or ""
            content_text = msg.get("content") or ""
            if not calls:
                calls = text_tool_calls(content_text)
            plan.trace.append({"role": "assistant", "content": content_text, "reasoning": reasoning,
                               "tool_calls": [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                                              for c in calls]})
            if not calls:
                # A bare chain in plain text still counts once it validates.
                lines = [ln for ln in content_text.splitlines() if ln.strip()]
                try:
                    parsed = parse_chain(lines)
                    if not validate(parsed, ids, holding=self.holding, open_end=True):
                        result = self.tool_submit_command_chain(ids, plan, [c.text() for c in parsed], content_text)
                        plan.trace.append({"role": "tool", "name": "submit_command_chain (from text)", "result": result})
                        messages.append({"role": "assistant", "content": content_text})
                        return
                except ChainError:
                    pass
                messages.append({"role": "assistant", "content": content_text})
                messages.append({"role": "user", "content": "Respond with one of these tool calls: " + ", ".join(allowed)})
                continue
            assistant = {"role": "assistant", "content": content_text, "tool_calls": []}
            if reasoning:
                assistant["reasoning_content"] = reasoning   # Gemma 4: keep thoughts within tool-call turns
            replies = []
            for n, call in enumerate(calls):
                name = call["function"]["name"]
                call_id = call.get("id") or f"call_{len(plan.trace)}_{n}"
                assistant["tool_calls"].append({"id": call_id, "type": "function",
                                                "function": {"name": name, "arguments": _args_text(call)}})
                try:
                    args = _args(call)
                    result = tools[name](ids, plan, **args) if name in tools else \
                        {"ok": False, "errors": [f"{name} is not available now; use one of {', '.join(allowed)}"]}
                except (TypeError, ValueError) as exc:
                    result = {"ok": False, "errors": [f"bad arguments for {name}: {exc}"]}
                plan.trace.append({"role": "tool", "name": name, "result": result})
                replies.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": json.dumps(result)})
            messages.append(assistant)
            messages.extend(replies)
            if plan.status in ("ok", "clarify"):
                return


def _drop_desc(ref, goal) -> str:
    if isinstance(ref, Goal):
        return "drop circle on the table" if ref.kind == "circle" else f"{ref.color} {ref.kind} ({ref.role})"
    if isinstance(ref, Quadrant):
        return f"table at the centre of {ref.id}" + (f", lands on {goal.id}" if goal is not None else "")
    return ""


def _as_list(value) -> list[str]:
    """Tool arguments as a list; small models sometimes send a JSON string or a comma/newline separated string."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            try:
                return [str(v) for v in json.loads(value)]
            except ValueError:
                pass
        parts = [v.strip() for v in re.split(r"[\n;]+", value) if v.strip()]
        if len(parts) == 1 and "," in value:
            pieces = [v.strip() for v in value.split(",") if v.strip()]
            if all(ID_RE.match(normalize_id(v)) for v in pieces):
                return pieces
        return parts
    return [str(v) for v in value]


def _args_text(call) -> str:
    args = call["function"].get("arguments", "{}")
    return args if isinstance(args, str) else json.dumps(args)


def _args(call) -> dict:
    args = call["function"].get("arguments") or {}
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    return args


def text_tool_calls(text: str) -> list[dict]:
    """Recover tool calls a server left in the text: JSON objects or Gemma's native ``call:name{...}`` syntax."""
    calls = []
    for m in re.finditer(r"call:(\w+)\s*(\{.*?\})(?=\s*(?:<tool_call\|>|<\|tool_call>|call:|$))", text, re.S):
        body = m.group(2).replace('<|"|>', '"')
        body = re.sub(r'([{,]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', body)
        try:
            calls.append({"function": {"name": m.group(1), "arguments": json.loads(body)}})
        except ValueError:
            continue
    if calls:
        return calls
    for block in re.findall(r"```(?:json|tool_code)?\s*(.*?)```", text, re.S) or [text]:
        start = block.find("{")
        if start < 0:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(block[start:])
        except ValueError:
            continue
        name = obj.get("name") or obj.get("tool")
        if isinstance(obj, dict) and name in {t["function"]["name"] for t in TOOLS + EXECUTION_TOOLS}:
            calls.append({"function": {"name": name, "arguments": obj.get("arguments", obj.get("args", obj.get("parameters", {})))}})
    return calls
