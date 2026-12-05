"""Planner backends of the chain. Both end in the orchestrator's command chain.

``rules``  keyword parser, instant, no model: for debugging the rest of the chain and as a fallback when Gemma is
           down. It never guesses: an ambiguous brick or a missing destination becomes a question.
``gemma``  the real planner (src/orchestrator/gemma.py, an OpenAI-compatible endpoint, e.g. llama.cpp).

``plan_rules(text, ids)`` returns jobs (brick, inspect?, destination); each job's command lines go through the same
parser and validator as Gemma's chains. ``is_stop(text)`` is checked before any planner.
"""
from __future__ import annotations

import re

from src.orchestrator.commands import ChainError, compile_chain, parse_chain

COLOURS = ("red", "green", "blue", "yellow", "orange", "cyan", "purple", "teal", "black", "white", "gray", "grey",
           "pink", "brown")
STOP_WORDS = re.compile(r"^\W*(stop|halt|freeze|abort|emergency|e-?stop|stopp|anhalten)\b", re.I)
INSPECT_WORDS = re.compile(r"\b(inspect|check|investigat\w*|examine|sort)\b", re.I)
FROM_GOAL = re.compile(r"\b(from|out of|off)\b.*\b(bowl|plate|box|bin|tray|goal|g\s*\d)", re.I)
ALL_WORDS = re.compile(r"\b(all|every|each|everything|both)\b", re.I)
DEST_SPLIT = re.compile(r"\b(?:into|onto|to)\b", re.I)
DEST_SPLIT_WEAK = re.compile(r"\b(?:in|on|at)\s+(?=(?:the\s+)?(?:\w+\s+){0,2}?"
                             r"(?:bowl|plate|box|bin|tray|circle|goal|quadrant|g\s*\d|q\s*\d|reject|good))", re.I)
POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right", "top", "bottom", "left", "right", "middle",
             "centre", "center")


def is_stop(text: str) -> bool:
    """Spoken or typed stop words bypass every planner."""
    return bool(STOP_WORDS.match(text or ""))


def _ids_in(text: str, prefix: str) -> list[str]:
    return [m.replace(" ", "").upper() for m in re.findall(rf"\b{prefix}\s?\d{{1,2}}\b", text, re.I)]


def _position(text: str) -> str | None:
    t = re.sub(r"\b(top|bottom)\s+(left|right)\b", r"\1-\2", text.lower())
    return next((p for p in POSITIONS if re.search(rf"\b{p}\b", t)), None)


def _shape_ok(kind: str, text: str) -> bool:
    t, kind = text.lower(), kind.lower()
    size = re.search(r"\b(\d)\s*(?:x|by)\s*(\d)\b", t)
    if size and f"{size.group(1)}x{size.group(2)}" not in kind:
        return False
    for word, key in (("plate", "plate"), ("slope", "slope"), ("sloped", "slope"), ("curved", "curved"),
                      ("round", "curved"), ("rounded", "curved")):
        if re.search(rf"\b{word}\b", t) and key not in kind and not (key == "curved" and "round" in kind):
            return False
    return True


def _bricks(text: str, ids, exclude, clause: str = "") -> list:
    explicit = _ids_in(clause or text, "B")      # an ID anywhere in the clause wins over the description
    if explicit:
        return [b for b in ids.bricks if b.id in explicit and b.can_pick and b.id not in exclude]
    colours = [c for c in COLOURS if re.search(rf"\b{c}\b", text, re.I)]
    colours = ["gray" if c == "grey" else c for c in colours]
    pos = _position(text)
    cell = next((q.id for q in ids.quadrants if q.name == pos), None) if pos else None
    out = []
    for b in ids.bricks:
        if b.id in exclude or not b.can_pick or (bool(b.in_goal) != bool(FROM_GOAL.search(text))):
            continue                 # "from/out of the bowl" -> bricks in a goal only; otherwise free bricks only
        if colours and b.color not in colours:
            continue
        if not _shape_ok(b.kind, text):
            continue
        if cell and b.quadrant != cell:
            continue
        out.append(b)
    return out


def _goal(text: str, ids):
    """-> ("goal", G#) | ("quadrant", Q##) | ("inspect", None) | None | ("ambiguous", [ids])."""
    g, q = _ids_in(text, "G"), _ids_in(text, "Q")
    if g:
        return "goal", g[0]
    if q:
        return "quadrant", q[0]
    t = text.lower()
    role = "reject" if re.search(r"\b(reject\w*|bad|defect\w*|broken|trash)\b", t) else \
        "good" if re.search(r"\b(good|clean|ok|fine|intact)\b", t) else None
    if role:
        hit = [x for x in ids.goals if x.role == role]
        return ("goal", hit[0].id) if len(hit) == 1 else None
    pos = _position(t)
    if "quadrant" in t or (pos and not re.search(r"\b(bowl|plate|box|bin|tray|goal)\b", t)):
        cell = next((c.id for c in ids.quadrants if c.name == pos), None)
        return ("quadrant", cell) if cell else None
    cands = list(ids.goals)
    colours = ["gray" if c == "grey" else c for c in COLOURS if re.search(rf"\b{c}\b", t)]
    if colours:
        cands = [x for x in cands if x.color in colours]
    for word in ("bowl", "plate", "box", "circle"):
        if re.search(rf"\b{word}\b", t):
            cands = [x for x in cands if x.kind == word] or cands
    if pos:
        cell = next((c.id for c in ids.quadrants if c.name == pos), None)
        cands = [x for x in cands if x.quadrant == cell] or cands
    if len(cands) == 1:
        return "goal", cands[0].id
    return ("ambiguous", [x.id for x in cands]) if cands else None


def _describe(b) -> str:
    return f"{b.id} ({b.color} {b.kind.replace('brick_', '').replace('_', ' ')}, {b.quadrant or 'off grid'})"


def job_commands(job: dict, verdict_goal: str | None = None) -> list[str]:
    """One job ({brick, inspect, drop}) as command lines. A job without a drop ends open after the inspection."""
    lines = [f"Pick up brick {job['brick']}"] + (["IK investigate"] if job["inspect"] else [])
    drop = job["drop"] or ({"type": "goal", "id": verdict_goal} if verdict_goal else None)
    if drop:
        lines.append(f"Drop off at goal object {drop['id']}" if drop["type"] == "goal" else f"Drop off at quadrant {drop['id']}")
    return lines


def plan_rules(text: str, ids) -> dict:
    """-> {"status", "jobs": [{"brick": B#, "inspect": bool, "drop": {"type", "id"} | None}], "commands" (preview),
    "question", "explanation"}. A job with drop None is sorted by its inspection verdict."""
    out = {"status": "failed", "jobs": [], "commands": [], "question": "", "explanation": ""}
    clauses = [c.strip() for c in re.split(r"\b(?:and\s+then|then|after\s+that)\b|[;.\n]+", text, flags=re.I)
               if c and c.strip()]
    used = set()
    for clause in clauses:
        m = DEST_SPLIT.search(clause) or DEST_SPLIT_WEAK.search(clause)
        what, where = (clause[:m.start()], clause[m.end():]) if m else (clause, "")
        inspect = bool(INSPECT_WORDS.search(clause))
        bricks = _bricks(what, ids, used, clause)
        if not bricks:
            out.update(status="clarify", question=f"I found no pickable brick matching \"{what.strip()}\". "
                       f"Pickable: {', '.join(_describe(b) for b in ids.bricks if b.can_pick and b.id not in used) or 'none'}.")
            return out
        if len(bricks) > 1 and not ALL_WORDS.search(what):
            out.update(status="clarify", question="Which brick do you mean: "
                       + " or ".join(_describe(b) for b in bricks) + "?")
            return out
        goal = _goal(where, ids) if where.strip() else None
        if goal and goal[0] == "ambiguous":
            out.update(status="clarify", question=f"Which destination: {' or '.join(goal[1])}?")
            return out
        if goal is None and not inspect:
            out.update(status="clarify", question="Where should it go? Goals: "
                       + ", ".join(f"{g.id} ({g.color} {g.kind}, role {g.role})" for g in ids.goals)
                       + ", or a quadrant such as " + ", ".join(q.id for q in ids.quadrants[:3]) + ".")
            return out
        for b in bricks:
            used.add(b.id)
            out["jobs"].append({"brick": b.id, "inspect": inspect,
                                "drop": {"type": goal[0], "id": goal[1]} if goal else None})
    if not out["jobs"]:
        out["explanation"] = "nothing to do in that instruction"
        return out
    for job in out["jobs"]:
        lines = job_commands(job)
        try:      # same parser and validator as Gemma's chains
            compile_chain(parse_chain(lines), ids, open_end=True)
        except ChainError as exc:
            out.update(status="failed", explanation="; ".join(exc.errors))
            return out
        out["commands"] += lines + ([] if job["drop"] else ["Drop off by the inspection verdict"])
    out.update(status="ok", explanation="rule planner (keywords, no model)")
    return out


def verdict_drop(report: dict, ids) -> str | None:
    """Goal ID for an inspected brick: clean -> role 'good', anything else -> role 'reject' (the safe side)."""
    role = "good" if report.get("verdict") == "clean" else "reject"
    return next((g.id for g in ids.goals if g.role == role), None)
