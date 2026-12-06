"""Gemma orchestrator: natural language -> chosen targets -> command chain -> VLA/IK tasks.

Gemma gets the operator instruction, the overhead image with ID overlays (B# bricks, G# goal objects, Q## quadrants)
and the same scene as a text table. It works through tools:

    describe_scene()                         the ID table again (cheap re-read for small models)
    choose_targets(pairs, reasoning)         commit to [{pick, drop}, ...]; the tool resolves and checks them
    arrange(shape, places, assignments, ...) lay bricks out in a shape (arc, circle, line, grid): Gemma gives the
                                             number of places and brick -> place index; code computes and checks
                                             the positions (layout.py), returns a preview image and the chain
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
from src.orchestrator.layout import chain as layout_chain
from src.orchestrator.layout import fit_layout
from src.orchestrator.scene import ID_RE, Goal, Quadrant, SceneIds, normalize_id

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "gemma-4-E4B-it"

SYSTEM_PROMPT = """You are the task orchestrator of an SO-101 robot arm that sorts toy bricks on a table.
You never move the robot yourself. You turn the operator's instruction into a short command chain; a
vision-language-action (VLA) policy executes picks and drop-offs, scripted IK executes inspections.

The overhead image is labelled:
- B1, B2, ...  bricks (white labels). Grey labels are hidden/buried and not pickable. A brick that lies in a bowl or
  plate ("lies in G#, can be picked out by its ID" in the scene table) CAN be picked out of it with
  "Pick up brick <B#>" (not with "Pick up quadrant"), e.g. to move it to another goal.
- G1, G2, ...  goal objects (cyan): bins, bowls, plates; a dashed circle is a drop spot with no receptacle.
- Q<col><row>  table quadrants (not drawn in the image; the scene table lists them). col 1 is the image left, row 1
  the image top; the scene table gives each quadrant's position name (top-left, bottom-right, ...), use it for words
  like 'bottom-left'.
The robot base is at the bottom edge of the image, so image left is the robot's left and image top is far away.

Work in this order:
1. Read the scene table (call describe_scene if you need it again) and look at the image.
2. Call choose_targets with the brick IDs to pick and the destination IDs, plus your reasoning
   (drop "inspect" when the destination depends on the inspection result).
   Fix anything the tool reports before going on.
3. Call submit_command_chain with the command lines. If it reports errors, fix them and submit again.
For arrangements (bricks in an arc / half circle, circle, line, row or grid, e.g. "sort them by colour on an arc"),
call arrange instead of choose_targets: give the shape, the number of places and which brick goes to which place
index (you decide the order, e.g. by size). For any arrangement by colour / hue / rainbow use order "hue" and no
assignments: the tool then takes every brick and orders them itself. "All bricks" means every brick in the scene
table that is not SKIPPED, including bricks lying in a bowl or plate. The tool computes and checks the positions P1..Pn, shows you a
preview image and returns the chain; check the preview, then submit that chain. Angles are measured at the shape
centre: 0 = straight ahead (image up), +90 = image left, -90 = image right; places run from start_deg to end_deg.
Act, do not ask (the operator wants the robot to try, not to answer questions). Choose a sensible interpretation,
do it, and say your assumption in one short sentence in the explanation:
- several pickable bricks fit the description: plural wording ("the blue bricks") means all of them; singular means
  the one nearest the robot (or the most reachable one).
- what to pick but not where to put it: the goal object of the same colour, else the one whose role is 'good'.
- an arrangement does not fit: the arrange tool adjusts size and angles and leaves bricks out by itself; you may use
  fewer bricks, another radius or another shape. Never ask which bricks to use: choose them.
- a step failed or a brick is out of reach: skip that brick and go on with the rest, or retry it once differently.
- vague words ("do something", "try again", "just make it work"): make your best attempt right away.
Call ask_operator only when nothing sensible can be done at all (e.g. the named objects are not on the table).

Command lines (use exactly these forms, one action per line):
  Pick up brick <B#>
  Pick up quadrant <Q##>        only when that quadrant holds exactly one pickable brick
  IK investigate                inspect the held brick in front of the inspection camera
  IK investigate v2             extended inspection (more angles, slower)
  Drop off at goal object <G#>
  Drop off at quadrant <Q##>    place the brick on the table at the centre of that quadrant
  Drop off at place <P#>        a place of the shape laid out with arrange
Rules: the gripper holds one brick at a time; every pick is followed by exactly one drop-off; investigate only while
holding a brick and only when the operator asks for an inspection/check or the destination depends on it;
never pick a brick that is not pickable; bricks lying in a goal object may be picked out of it when the instruction
asks for it ("take the red brick out of the bowl"); keep the chain as short as the instruction allows.

Inspections: "IK investigate" is a tool. It shows the held brick to the inspection camera and returns an inspection
report: verdict clean / defect / uncertain, a score from 0 (normal) to 1 (anomalous), the clean/reject thresholds,
a label and a reason. You do not need to know how the score is computed; act on the verdict and the label.
Only inspect when the operator asks to look for anomalies, defects, marks or damage; never on your own.
The label names what was found: "circle" or "cross" (a mark of that shape), "clean" (nothing found) or "defect"
(an anomaly that is neither circle nor cross). When the operator says which anomalies go where ("crosses into the
pink plate, circles into the cyan one, clean ones on the green"), build that map once (label -> goal ID, write it
in your explanation) and after every report drop the brick off by the map. A label the operator did not map goes
where they said the rest goes ("everything else to pink"); if they said nothing for it, use the role rule below;
if the operator described an anomaly the labels do not cover, assign the destination the way they described it,
or ask_operator when the report cannot tell.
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
            "reasoning": {"type": "string", "description": "Why these targets satisfy the instruction, in one short sentence."}},
            "required": ["pairs", "reasoning"]}}},
    {"type": "function", "function": {
        "name": "arrange",
        "description": "Lay bricks out in a shape. You give the shape, the number of places and which brick goes to "
                       "which place index; the tool computes the positions, checks reach/spacing and returns places "
                       "P1..Pn, a preview image and the command chain to submit.",
        "parameters": {"type": "object", "properties": {
            "shape": {"type": "string", "enum": ["arc", "circle", "line", "grid"],
                      "description": "arc = part of a circle; a half circle in front of the robot = arc with center "
                                     "'robot' and NO radius/angles: the tool spreads the places over the widest arc "
                                     "the robot can reach (P1 on the left); circle = all the way round a center; "
                                     "line = from start to end; grid = rows x columns."},
            "order": {"type": "string", "enum": ["hue", "given"],
                      "description": "hue = the tool takes EVERY brick it can pick and orders them by colour hue "
                                     "(red, orange, yellow, green, cyan, blue, purple, pink) itself: use it for any "
                                     "'sort/arrange by colour/hue/rainbow' request and leave assignments empty. "
                                     "given = your assignments."},
            "places": {"type": "integer", "description": "Number of places in the shape (may exceed the bricks; "
                                                          "extra places stay empty, e.g. gaps between colour groups). "
                                                          "With order 'hue' it may be left out (one per brick)."},
            "assignments": {"type": "array", "description": "Which brick goes to which place (1 = first place). "
                            "You decide the order: e.g. by size, compare the bricks' footprints in the scene table "
                            "(1x2 < 2x2 < 2x3 < 2x4); for an arc P1 is on the left.",
                            "items": {"type": "object", "properties": {
                                "brick": {"type": "string", "description": "Brick ID (B#)."},
                                "place": {"type": "integer", "description": "Place index 1..places."}},
                                "required": ["brick", "place"]}},
            "center": {"type": "string", "description": "arc/circle/grid centre: 'robot' (arc default, an arc "
                                                         "around the robot base), 'table', or a G#/Q##/B# ID."},
            "radius_cm": {"type": "number", "description": "arc/circle radius; leave it out for an arc around the robot "
                                                            "(the tool picks the one with the most room)."},
            "start_deg": {"type": "number", "description": "arc: angle of P1; leave it out (widest reachable arc) "
                                                            "unless the operator asked for specific angles."},
            "end_deg": {"type": "number", "description": "arc: angle of the last place; leave it out (see start_deg)."},
            "start": {"type": "string", "description": "line: start ID (Q##/G#/B#)."},
            "end": {"type": "string", "description": "line: end ID."},
            "rows": {"type": "integer", "description": "grid: number of rows (places must divide evenly)."},
            "spacing_cm": {"type": "number", "description": "grid: distance between places (default 9)."},
            "orientation": {"type": "string", "enum": ["across", "along"],
                            "description": "Brick long side across the shape (default, fits more) or along it."},
            "reasoning": {"type": "string", "description": "Why this shape and order satisfy the instruction."}},
            "required": ["shape", "places", "assignments"]}}},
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
    layout: dict | None = None             # last successful arrange result (places, chain)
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
# brickd 12-06: the planner looks again after every brick (IDs change, new bricks fit the instruction) and answers
# questions about the table without moving anything.
EXTRA_TOOLS = [
    {"type": "function", "function": {
        "name": "finish",
        "description": "The instruction is complete: nothing is left to move. One sentence for the operator.",
        "parameters": {"type": "object", "properties": {"explanation": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "answer_operator",
        "description": "Answer the operator's question about the table in one or two short sentences. Nothing moves.",
        "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
]
PLANNING = ("describe_scene", "choose_targets", "arrange", "submit_command_chain", "ask_operator")
REPLAN = ("describe_scene", "choose_targets", "submit_command_chain", "ask_operator", "finish")
# words that make an instruction a group one ("all red ones", "sort the bricks"): after the planned bricks the planner
# checks the table once more, so bricks that appeared or got a new ID are not left behind
GROUP_RE = re.compile(r"\b(all|every|each|rest|remaining|sort|bricks|blocks|cubes|ones|alle|jede[nrs]?|restlichen|sortier\w*)\b", re.I)
ANSWER_PROMPT = """You answer the operator's questions about the table of an SO-101 robot arm that sorts toy bricks.
Use the counts, the scene table and the image. Name bricks and goal objects by ID and colour (e.g. "B3 (red)",
"G1, the pink plate"). Answer in one or two short sentences by calling answer_operator. Never plan or move anything."""


# Words the operator uses for a goal object's colour (12-06: "both orange blue plate" went to the pink one; there is
# no blue plate, the cyan one was meant). A word is mapped only where it names a destination ("blue plate", "to blue",
# "in den blauen Teller") and only when no goal object has that colour itself; "blue bricks" stay blue bricks.
GOAL_ALIASES = {
    "cyan": ("light blue", "hellblau", "turquoise", "türkis", "tuerkis", "teal", "aqua", "blue", "blau", "blauen", "blaue", "blauer"),
    "pink": ("rose", "rosa", "magenta", "pinken", "pinke", "pinker"),
    "green": ("lime", "grün", "grünen", "grüne", "grüner", "gruen", "gruenen"),
    "yellow": ("gelb", "gelben", "gelbe", "gelber"),
    "red": ("rot", "roten", "rote"),
    "orange": ("orangen", "orangene"),
}
_GOAL_NOUN = r"(?:plates?|bowls?|bins?|goals?|dish|teller|schale)"
_BRICK_NOUN = r"(?:(?:brick|block|cube|one|stein|klotz)s?|steine|klötze|würfel)"


def goal_aliases(text: str, ids) -> str:
    cols = {g.color for g in ids.goals if g.color}
    for colour, words in GOAL_ALIASES.items():
        if colour not in cols:
            continue
        for word in sorted(words, key=len, reverse=True):
            if word in cols:
                continue
            w = re.escape(word).replace(r"\ ", r"\s+")
            text = re.sub(rf"\b{w}(\s+{_GOAL_NOUN}\b)", rf"{colour}\1", text, flags=re.I)
            text = re.sub(rf"\b(to|in|into|on|onto|at|auf|nach|zum|zur)(\s+(?:the|den|die|das|dem))?\s+{w}\b(?!\s+{_BRICK_NOUN}\b)",
                          lambda m, c=colour: f"{m.group(1)}{m.group(2) or ''} {c}", text, flags=re.I)
    return text


cyan_for_blue = goal_aliases     # the first name of it


def history_text(history) -> str:
    """The last few exchanges with the operator, so "b5 too", "again", "the same plate", "them" can be resolved
    (12-06: "b5 too" after "orange in blue" went to the pink plate: every instruction started a fresh conversation)."""
    if not history:
        return ""
    return ("Recent conversation with the operator (oldest first; use it for words like 'too', 'again', 'also', "
            "'the same', 'them', 'it'; brick IDs can have changed since):\n" + "\n".join(f"- {h}" for h in history) + "\n\n")


def scene_counts(ids) -> str:
    """The bricks seen now, by colour, with where each one lies: the facts a question needs, counted by code."""
    by: dict[str, list] = {}
    for b in ids.bricks:
        if b.visible:
            by.setdefault(b.color or "unknown", []).append(b)
    if not by:
        return "no bricks seen"
    goals = {g.id: f"{g.id} ({g.color} {g.kind})".replace("  ", " ") for g in ids.goals}
    parts = []
    for colour, bs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        where = ", ".join(f"{b.id} in {goals.get(b.in_goal, b.in_goal)}" if b.in_goal else f"{b.id} on the table" for b in bs)
        parts.append(f"{colour}: {len(bs)} ({where})")
    return f"{sum(len(v) for v in by.values())} bricks. " + "; ".join(parts)
AFTER_INSPECTION = ("rerun_inspection", "continue_chain", "submit_command_chain", "ask_operator", "describe_scene")
AFTER_FAILURE = ("submit_command_chain", "ask_operator", "describe_scene")
REACH_WORDS = ("out of the arm's reach", "out of reach", "unreachable")


def is_reach_failure(detail) -> bool:
    """A step that failed because the arm cannot get there (the sort script's start or the IK): skip the brick."""
    d = str(detail or "").lower()
    return any(w in d for w in REACH_WORDS)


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
                 max_reruns: int = 3, max_failures: int = 2, preview=None, layout_drop: str = "ik",
                 replan: bool = False, max_rounds: int = 10, on_layout=None):
        self.chat = chat or ChatClient()
        self.replan, self.max_rounds = replan, max_rounds   # look again and re-plan after every brick (live chain)
        self.layout_drop = layout_drop  # 'ik' exact spot + rotation on layout places, 'vla' policy drop, any rotation
        self.preview = preview      # preview(ids) -> RGB overhead image with the layout places drawn (or None)
        self.on_layout = on_layout  # on_layout(view dict) after every arrange call: the console's plan visualiser
        self._images: list[tuple[str, np.ndarray]] = []
        self.max_turns, self.fuse, self.send_image = max_turns, fuse_pick_place, send_image
        self.max_reruns, self.max_failures = max_reruns, max_failures
        self.executor = None
        self._allowed = PLANNING
        self._reset_run()

    def _reset_run(self):
        self.holding: str | None = None      # brick ID in the gripper (execution only)
        self.inspected: str | None = None    # brick ID whose report Gemma is deciding on
        self.remaining: list[str] = []       # planned commands after the last investigate
        self.batch: list[dict] = []          # tasks of the latest accepted submission
        self.batch_cmds: list[str] = []
        self.reruns = 0
        self._images = []
        self.last_preview = None     # the layout preview Gemma saw (before anything moved)
        self.moved: list[str] = []   # bricks dropped off in this run ("B3 -> G1"), for the re-plan prompt
        self.failed: list[str] = []  # steps that failed in this run
        self._asks_refused = 0       # ask_operator calls sent back in this run (NO_ASK)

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
            if d.startswith("G") and brick.in_goal == d:
                errors.append(f"{where}: {brick.id} already lies in {d}; leave it out"
                              + (" (call finish if nothing else is left)" if "finish" in self._allowed else ""))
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
                lookalikes.append(f"{', '.join(twins)} {'is' if len(twins) == 1 else 'are'} also {brick.color}; fine if "
                                  f"{brick.id} fits the instruction best (else pick the nearest one); do not ask")
        plan.selection = {"pairs": resolved, "reasoning": str(reasoning)}
        result = {"ok": True, "pairs": resolved,
                  "next": "Now call submit_command_chain. Add 'IK investigate' lines only if an inspection is wanted."}
        if lookalikes:
            result["check"] = lookalikes
        return result

    HUE_ORDER = ("red", "orange", "yellow", "lime", "green", "cyan", "teal", "blue", "purple", "violet", "pink", "magenta")

    def tool_arrange(self, ids: SceneIds, plan: Plan, shape="", places=0, assignments=(), reasoning="", order="given", **kw):
        if isinstance(assignments, str):
            assignments = json.loads(assignments) if assignments.strip() else []
        if str(order).lower() == "hue" or (not assignments and "hue" in str(reasoning).lower()):
            # owner 2026-12-06 10:27: "sort by hue in a half circle" moved 2 bricks (Gemma read "blue bricks"): the
            # tool picks every brick that can be picked and orders them by hue itself
            rank = lambda c: next((i for i, n in enumerate(self.HUE_ORDER) if n in str(c).lower()), len(self.HUE_ORDER))
            bricks = sorted([b for b in ids.bricks if b.can_pick], key=lambda b: (rank(b.color), -float(b.xyz[1])))
            if str(kw.get("center") or "robot").lower() in ("robot", "base"):
                for k in ("radius_cm", "start_deg", "end_deg"):   # the code spreads them over the widest arc
                    kw.pop(k, None)
            assignments = [{"brick": b.id, "place": i + 1} for i, b in enumerate(bricks)]
            places = max(int(places or 0), len(bricks))
        known = ("center", "radius_cm", "start_deg", "end_deg", "start", "end", "rows", "spacing_cm", "orientation")
        given = {k: kw[k] for k in known if k in kw and kw[k] not in (None, "")}
        layout, errors, warnings, adjusted = fit_layout(ids, shape, places, assignments, **given)
        if self.on_layout is not None:          # the console draws the geometry (owner 10:40); never blocks planning
            try:
                from src.orchestrator.layout import layout_view
                self.on_layout({**layout_view(ids, shape, places, assignments, given, (layout, errors, warnings, adjusted)),
                                "reasoning": str(reasoning), "order_by": str(order)})
            except Exception:
                pass
        if errors:
            return {"ok": False, "errors": errors, "note": "no size/angle fits, even with fewer bricks; try another "
                    "shape or center", "limits": "places must lie 11-42 cm ahead of the robot base, at most 24 cm "
                    "left/right and 14-42 cm from the base; goal objects and bricks that stay are avoided. Retry with "
                    "another shape (line, grid) instead of asking the operator."}
        ids.layout = layout
        lines = layout_chain(layout)
        plan.layout = {"params": layout.params, "places": layout.table(), "chain": lines, "reasoning": str(reasoning)}
        out = {"ok": True, "places": layout.table(), "chain": lines,
               "next": "Check the preview image, then call submit_command_chain with the chain (add IK investigate "
                       "lines after a pick if an inspection is wanted)."}
        if adjusted:
            out["adjusted"] = (f"the requested size/angles collided with the workspace, goal objects or bricks; "
                               f"using {', '.join(f'{k}={round(v, 1)}' for k, v in adjusted.items())} instead "
                               "(order and assignments unchanged). Check the preview.")
            plan.layout["adjusted"] = adjusted
        if warnings:
            out["warnings"] = warnings
        if self.preview is not None and self.send_image:
            try:
                self.last_preview = self.preview(ids)
                self._images.append((f"Layout preview: {layout.params['shape']} with places "
                                     f"P1..P{len(layout.places)}; ghost outlines show where each brick will lie.",
                                     self.last_preview))
                out["preview"] = "image sent in the next message"
            except Exception as exc:   # a preview problem must not block planning
                out["preview"] = f"unavailable ({exc})"
        return out

    def tool_submit_command_chain(self, ids: SceneIds, plan: Plan, commands=(), explanation="", **_):
        try:
            parsed = parse_chain(_as_list(commands))
            tasks = compile_chain(parsed, ids, fuse_pick_place=self.fuse, holding=self.holding, open_end=True,
                                  layout_drop=self.layout_drop)
        except ChainError as exc:
            return {"ok": False, "errors": exc.errors, "allowed_forms": EXAMPLES,
                    **({"holding": self.holding} if self.holding else {})}
        there, last = [], None
        for c in parsed:
            if c.op == "pick_brick":
                last = ids.get(c.ref)
            elif c.op == "drop_goal" and last is not None and getattr(last, "in_goal", None) == c.ref:
                there.append(f"{last.id} already lies in {c.ref}; leave it out")
        if there:
            return {"ok": False, "errors": there}
        plan.status, plan.explanation = "ok", str(explanation)
        self.batch_cmds = [c.text() for c in parsed]
        self.batch = [t.to_json() for t in tasks]
        plan.commands += self.batch_cmds
        plan.tasks += self.batch
        out = {"ok": True, "commands": self.batch_cmds, "tasks": len(tasks)}
        if parsed[-1].op == "investigate":
            out["note"] = "The chain pauses after the inspection; you will get the inspection report and decide the drop-off."
        return out

    def tool_finish(self, ids: SceneIds, plan: Plan, explanation="", **_):
        plan.status, plan.explanation = "done", str(explanation)
        return {"ok": True}

    NO_ASK = 1      # owner 2026-12-06 10:15: "less asking back, more trying": the first question per run is sent back

    def tool_ask_operator(self, ids: SceneIds, plan: Plan, question="", **_):
        if self._asks_refused < self.NO_ASK:
            self._asks_refused += 1
            return {"ok": False, "errors": [
                f"Do not ask ({question!r}). The operator wants you to try: choose the most sensible interpretation "
                "yourself (fewer bricks, the nearest brick, the same-colour goal, skip what does not work), go on with "
                "the next tool call, and put your assumption in the explanation."]}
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
            on_event=None, history=()) -> Plan:
        t0 = time.monotonic()
        self.executor = executor
        self._reset_run()
        self.history = list(history or ())
        plan = Plan(instruction)
        said = goal_aliases(instruction.strip(), ids)
        if said != instruction.strip():
            said += f"\n(As said: {instruction.strip()!r}; the colour words were mapped to the goal objects' colours.)"
        text = (f"{history_text(self.history)}Operator instruction: {said}\n\nScene:\n{ids.describe()}\n\n"
                "Investigate routines: " + "; ".join(f"v{k}: {v['description']}" for k, v in INVESTIGATE_ROUTINES.items()))
        content = [{"type": "text", "text": text}]
        if overlay_rgb is not None and self.send_image:
            content.append(image_part(overlay_rgb))
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        tools, failures, rounds, check, ready, moved_before = PLANNING, 0, 0, False, False, 0
        while True:
            if not ready:
                plan.status = "failed"
                moved_before = len(self.moved)
                self._converse(messages, ids, plan, tools)
                if check and plan.status == "failed":    # the look after the planned bricks submitted nothing: complete
                    plan.status = "done"
                if plan.status != "ok" or executor is None:
                    break
            ready = False
            event = self._execute_batch(ids, plan, on_event)
            if (event["kind"] == "done" and self.replan and plan.layout is None and len(self.moved) > moved_before
                    and GROUP_RE.search(instruction)):
                event = {"kind": "progress", "remaining": []}    # a group instruction: one more look at the table
            if event["kind"] == "done":
                plan.status = "done"
                break
            if event["kind"] == "progress":
                rounds += 1
                if rounds > self.max_rounds:
                    plan.status = "done"
                    break
                ids, image = self._look_again(ids)
                if event["remaining"] and self._still_fits(ids, plan, event["remaining"]):
                    ready = True       # the rest of the plan still fits the fresh table: on without a model call
                    continue
                check = not event["remaining"]
                messages = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": self._replan_content(instruction, ids, image, event["remaining"])}]
                tools = REPLAN
                continue
            check = False
            if event["kind"] == "inspected":
                tools = AFTER_INSPECTION
                messages.append({"role": "user", "content": json.dumps({
                    "event": "inspection finished", "holding": self.holding, "report": event["report"],
                    "remaining_planned": self.remaining,
                    "decide": "continue_chain, submit_command_chain (start with the drop-off), or rerun_inspection"})})
            else:
                self.failed.append(f"{event['step']}: {str(event['detail'])[:140]}")
                mb = re.search(r"\bB\d+\b", str(event.get("step", "")))
                only_pairs = all(c.lower().startswith(("pick up brick", "drop off")) for c in self.batch_cmds)
                if mb and not self.holding and only_pairs:
                    # owner 10:58 "what is it stuck on": a failed brick in an arrangement made Gemma resubmit the
                    # whole chain 8x (the validator refused every order: the failed brick still lay on a place). The
                    # code goes on with the rest itself: no done bricks, not the failed one, no place it lies on.
                    layout = getattr(ids, "layout", None)
                    ids, image = self._look_again(ids)
                    if getattr(ids, "layout", None) is None and layout is not None:
                        ids.layout = layout
                    res = self._continue_without(ids, plan, mb.group(0))
                    if res is None:                       # nothing left to do: the run is done, minus that brick
                        plan.status = "done"
                        plan.explanation = (plan.explanation + " " if plan.explanation else "") + \
                            f"Skipped {mb.group(0)} ({str(event['detail'])[:80]})."
                        break
                    if res.get("ok"):
                        ready = True
                        continue
                if self.replan and plan.layout is None and not self.holding and is_reach_failure(event["detail"]):
                    # owner 2026-12-06 09:15: a brick out of reach is skipped, not the whole sort: look again and
                    # plan the rest (it is listed under "Failed earlier (do not retry)"), without asking the operator
                    rounds += 1
                    if rounds > self.max_rounds:
                        plan.status = "done"
                        break
                    ids, image = self._look_again(ids)
                    check = True
                    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": self._replan_content(instruction, ids, image, [])}]
                    tools = tuple(t for t in REPLAN if t != "ask_operator")
                    continue
                failures += 1
                if failures > self.max_failures:
                    plan.status = "failed"
                    break
                tools = AFTER_FAILURE if failures >= self.max_failures else tuple(t for t in AFTER_FAILURE if t != "ask_operator")
                messages.append({"role": "user", "content": json.dumps({
                    "event": "step failed", "step": event["step"], "detail": event["detail"], "holding": self.holding,
                    "decide": "submit_command_chain: retry differently, skip this brick or change the plan (do not ask)"})})
        plan.seconds = round(time.monotonic() - t0, 2)
        return plan

    def _execute_batch(self, ids, plan, on_event=None) -> dict:
        ex = self.executor
        for n, task in enumerate(self.batch):
            steps = [self.batch_cmds[i - 1] for i in task["steps"]]
            if task["skill"] == "pick_place" and hasattr(ex, "pick_place"):
                # One policy episode (combined prompt: crosshair + blue circle), as in training.
                result = ex.pick_place(task)
                plan.executed.append({"step": " + ".join(steps), **result})
                ex.refresh(ids)
                if on_event:
                    on_event("pick_place", task, result)
                self.holding = None
                if not result["ok"]:
                    return {"kind": "failed", "step": " + ".join(steps), "detail": result["detail"]}
                done = self._brick_done(task, n, plan)
                if done:
                    return done
                continue
            if task["skill"] in ("pick", "pick_place"):
                result = ex.pick(task)
                plan.executed.append({"step": steps[0], **result})
                if on_event:
                    on_event("pick", task, result)
                if not result["ok"]:
                    self.holding = None
                    return {"kind": "failed", "step": steps[0], "detail": result["detail"]}
                self.holding = task["brick"]
            if task["skill"] in ("place", "pick_place", "place_ik"):
                result = ex.place(task)
                plan.executed.append({"step": steps[-1], **result})
                ex.refresh(ids)
                if on_event:
                    on_event("place", task, result)
                self.holding = None
                if not result["ok"]:
                    return {"kind": "failed", "step": steps[-1], "detail": result["detail"]}
                done = self._brick_done(task, n, plan)
                if done:
                    return done
            if task["skill"].startswith("inspect"):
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

    def _brick_done(self, task, n, plan) -> dict | None:
        """A brick reached its drop-off. When re-planning and more is planned: stop the batch, so the planner looks at
        the table again before the next brick (IDs change, bricks move); returns the commands that were still planned."""
        self.moved.append(f"{task['brick']} -> {task.get('goal')}" + (f" ({task['goal_source']})" if task.get("goal_source") else ""))
        if not (self.replan and plan.layout is None and n + 1 < len(self.batch)):
            return None
        rest = self.batch_cmds[task["steps"][-1]:]
        self.batch, self.batch_cmds = [], []
        return {"kind": "progress", "remaining": rest}

    def _still_fits(self, ids, plan, cmds) -> bool:
        """The commands still planned, compiled again on the fresh IDs (positions of this look): they run as they are
        when every brick is still there, pickable and not already in its drop-off. Otherwise the planner decides."""
        try:
            parsed = parse_chain(_as_list(cmds))
            tasks = compile_chain(parsed, ids, fuse_pick_place=self.fuse, holding=None, open_end=True,
                                  layout_drop=self.layout_drop)
        except ChainError:
            return False
        last = None
        for c in parsed:
            if c.op == "pick_brick":
                last = ids.get(c.ref)
                if last is None or not getattr(last, "visible", True):
                    return False
            elif c.op == "drop_goal" and last is not None and getattr(last, "in_goal", None) == c.ref:
                return False
        self.batch_cmds, self.batch = [c.text() for c in parsed], [t.to_json() for t in tasks]
        plan.commands += self.batch_cmds
        plan.tasks += self.batch
        shown = getattr(self.executor, "gemma_submitted", None)
        if shown is not None:
            shown(self.batch_cmds)
        return True

    def run_code_arrange(self, instruction: str, ids: SceneIds, executor, shape="arc", order="hue", center="robot") -> Plan:
        """An arrangement without the language model (owner 12:44: "just make sure other sorts don't go to gemma"):
        the arrange tool lays every brick out (hue order, widest reachable arc), the chain runs, a failed brick is
        skipped by code (_continue_without) and the rest goes on."""
        t0 = time.monotonic()
        self.executor = executor
        self._reset_run()
        plan = Plan(instruction)
        res = self.tool_arrange(ids, plan, shape=shape, order=order, center=center)
        if not res.get("ok"):
            plan.status, plan.explanation = "failed", "The arrangement does not fit: " + "; ".join(res.get("errors", []))[:300]
            return plan
        n = len([p for p in res["places"] if p.get("brick") not in (None, "(empty)")])
        sub = self.tool_submit_command_chain(ids, plan, res["chain"], f"{n} bricks by {order} on the {shape} (code)")
        if not sub.get("ok"):
            plan.status, plan.explanation = "failed", "The chain was refused: " + "; ".join(sub.get("errors", []))[:300]
            return plan
        plan.explanation = f"Laid {n} bricks out by {order} on the widest {shape} the arm reaches."
        skipped = []
        for _ in range(40):
            event = self._execute_batch(ids, plan, None)
            if event["kind"] == "done":
                plan.status = "done"
                break
            if event["kind"] != "failed":
                plan.status = "failed"
                break
            self.failed.append(f"{event['step']}: {str(event['detail'])[:140]}")
            mb = re.search(r"\bB\d+\b", str(event.get("step", "")))
            if not mb or self.holding:
                plan.status = "failed"
                break
            skipped.append(mb.group(0))
            layout = getattr(ids, "layout", None)
            ids, _ = self._look_again(ids)
            if getattr(ids, "layout", None) is None and layout is not None:
                ids.layout = layout
            r = self._continue_without(ids, plan, mb.group(0))
            if r is None:
                plan.status = "done"
                break
            if not r.get("ok"):
                plan.status = "failed"
                break
        if skipped:
            plan.explanation += f" Skipped {', '.join(skipped)} (failed)."
        plan.seconds = round(time.monotonic() - t0, 2)
        return plan

    def _continue_without(self, ids, plan, failed_brick):
        """The current arrangement chain minus the bricks already placed, the failed brick and any step whose place
        the failed brick lies on (that place stays empty). None when nothing is left."""
        done = {m.split("->")[0].strip() for m in self.moved}
        lines, pairs, i = list(self.batch_cmds), [], 0
        while i < len(lines):
            if lines[i].lower().startswith("pick up brick") and i + 1 < len(lines):
                pairs.append((lines[i], lines[i + 1]))
                i += 2
            else:
                i += 1
        fb = ids.get(failed_brick) if hasattr(ids, "get") else None
        places = {p.id: p for p in getattr(getattr(ids, "layout", None), "places", [])}
        keep = []
        for pick, drop in pairs:
            bid, place = pick.split()[-1], drop.split()[-1]
            if bid in done or bid == failed_brick:
                continue
            p = places.get(place)
            if fb is not None and p is not None and float(np.linalg.norm(np.asarray(p.xyz[:2]) - np.asarray(fb.xyz[:2]))) < 0.045:
                continue
            keep += [pick, drop]
        if not keep:
            return None
        res = self.tool_submit_command_chain(ids, plan, keep, f"going on without {failed_brick}")
        plan.trace.append({"role": "tool", "name": "continue_without (code)", "result": res})
        return res

    def _look_again(self, ids):
        """The scene now (the executor's fresh IDs and planner picture), or the old one when it cannot look."""
        look = getattr(self.executor, "scene_now", None)
        if look is None:
            return ids, None
        fresh, image = look()
        return (fresh if fresh is not None else ids), image

    def _replan_content(self, instruction, ids, image, remaining) -> list:
        lines = [history_text(self.history) + f"Operator instruction: {goal_aliases(instruction.strip(), ids)}", "",
                 "Done so far: " + ("; ".join(self.moved) or "nothing") + "."]
        if remaining:
            lines.append("Still planned before this look (IDs of the last look; they may have changed): "
                         + "; ".join(remaining) + ".")
        if self.failed:
            lines.append("Failed earlier (do not retry these bricks): " + "; ".join(self.failed) + ".")
        lines += ["", "The table was looked at again after the last drop-off; brick IDs can change between looks, and "
                  "bricks this run moved lie in their goal objects now, maybe under new IDs: they are done. "
                  "Check the instruction against the scene below. If bricks are still to be moved, call choose_targets "
                  "and submit_command_chain with the current IDs. If the instruction is complete, call finish.",
                  "", "Scene:", ids.describe()]
        content = [{"type": "text", "text": "\n".join(lines)}]
        if image is not None and self.send_image:
            content.append(image_part(image))
        return content

    def answer(self, question: str, ids: SceneIds, overlay_rgb: np.ndarray | None = None, history=()) -> str:
        """Answer a question about the table (how many, which colour, where). Nothing is planned or moved."""
        text = (f"{history_text(list(history or ()))}Operator question: {goal_aliases(question.strip(), ids)}\n\nCounts (bricks seen now): {scene_counts(ids)}\n\n"
                f"Scene:\n{ids.describe()}")
        content = [{"type": "text", "text": text}]
        if overlay_rgb is not None and self.send_image:
            content.append(image_part(overlay_rgb))
        messages = [{"role": "system", "content": ANSWER_PROMPT}, {"role": "user", "content": content}]
        schema = [t for t in TOOLS + EXTRA_TOOLS if t["function"]["name"] in ("answer_operator", "describe_scene")]
        for _ in range(3):
            msg = self.chat(messages, schema)
            said = (msg.get("content") or "").strip()
            calls = msg.get("tool_calls") or text_tool_calls(said)
            for c in calls:
                if c["function"]["name"] == "answer_operator":
                    a = str(_args(c).get("answer", "")).strip()
                    if a:
                        return a
            if not calls:
                if said:
                    return said
                continue
            messages.append({"role": "assistant", "content": said, "tool_calls": [
                {"id": c.get("id") or f"call_{i}", "type": "function",
                 "function": {"name": c["function"]["name"], "arguments": _args_text(c)}} for i, c in enumerate(calls)]})
            for i, c in enumerate(calls):
                messages.append({"role": "tool", "tool_call_id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                                 "content": json.dumps({"counts": scene_counts(ids), "scene": ids.describe()})})
        return "What I see: " + scene_counts(ids)

    def _converse(self, messages, ids, plan, allowed) -> None:
        schema = [t for t in TOOLS + EXECUTION_TOOLS + EXTRA_TOOLS if t["function"]["name"] in allowed]
        tools = {name: getattr(self, "tool_" + name) for name in allowed}
        self._allowed = allowed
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
            while self._images:
                caption, rgb = self._images.pop(0)
                messages.append({"role": "user", "content": [{"type": "text", "text": caption}, image_part(rgb)]})
            if plan.status in ("ok", "clarify", "done"):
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
