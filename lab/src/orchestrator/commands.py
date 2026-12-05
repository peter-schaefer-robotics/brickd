"""The command chain Gemma writes, its validation, and the compilation into VLA / IK tasks.

Canonical command lines (the parser also accepts close variants such as "Ik Investigate version 2"):

    Pick up brick B2
    Pick up quadrant Q12          (the single pickable brick in that quadrant)
    IK investigate                (scripted IK: bring the held brick to the inspect camera, roll the wrist both ways)
    IK investigate v2             (extended scripted inspection, see INVESTIGATE_ROUTINES)
    Drop off at goal object G1
    Drop off at quadrant Q22      (drop circle on the table at the quadrant centre)
    Drop off at place P3          (a place of the shape Gemma laid out with the arrange tool, see layout.py)

A chain is checked like a tiny state machine: one brick in the gripper at a time, investigate only while holding,
every pick is followed by a drop-off. ``compile_chain`` turns a valid chain into the tasks the executor runs: VLA
skills keep the three trained prompts (src.common) and get their target through the overlay markers
(green crosshair = brick, blue circle = destination), exactly as in training.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np

from src.common import PROMPT_COMBINED, PROMPT_PICK, PROMPT_PLACE
from src.orchestrator.scene import Brick, Goal, Quadrant, SceneIds, normalize_id

# Scripted inspection routines (classical IK, never the VLA). v1 = what SimExecutor._execute_phased already does.
INVESTIGATE_ROUTINES = {
    # Rolls of +/-0.5 rad (SimExecutor's held inspection) never showed a side mark to the inspect camera in sim
    # (0 mark pixels, 2026-12-05); +/-1.1 rad shows both long sides.
    1: dict(name="inspect_v1", description="IK move to the inspect camera, roll the wrist +/-1.1 rad to show both "
            "long sides, 3 frames per pose, return to the inspection pose.", roll_rad=[1.1, -1.1], tilt_rad=[]),
    2: dict(name="inspect_v2", description="Extended inspection: new angles on top of v1 (wrist rolls +/-0.6 and "
            "+/-1.5 rad, wrist pitch +/-0.35 rad toward the top/bottom faces); slower, more views.",
            roll_rad=[0.6, -0.6, 1.5, -1.5], tilt_rad=[0.35, -0.35]),
}

ID = r"([BGQ]\s*\d(?:\s*\d)?)"
PATTERNS = [
    ("pick_quadrant", re.compile(r"^pick(?:\s+up)?\s+(?:the\s+)?(?:brick\s+(?:in|at|from)\s+)?quadrant\s+(Q?\s*\d\s*,?\s*\d)$", re.I)),
    ("pick_brick", re.compile(r"^pick(?:\s+up)?\s+(?:the\s+)?(?:brick\s+)?(B\s*\d+)$", re.I)),
    ("investigate", re.compile(r"^ik\s*investigat(?:e|ion)(?:\s+(?:version|ver\.?|v)\s*(\d+))?$", re.I)),
    ("drop_goal", re.compile(r"^(?:drop(?:\s+(?:it\s+)?off)?|place|put)(?:\s+it)?\s+(?:at|in|on|into|onto)\s+(?:the\s+)?(?:goal(?:\s+object)?\s+)?(G\s*\d+)$", re.I)),
    ("drop_place", re.compile(r"^(?:drop(?:\s+(?:it\s+)?off)?|place|put)(?:\s+it)?\s+(?:at|in|on|into|onto)\s+(?:the\s+)?(?:place|slot|spot|position)?\s*(P\s*\d+|\d+)$", re.I)),
    ("drop_quadrant", re.compile(r"^(?:drop(?:\s+(?:it\s+)?off)?|place|put)(?:\s+it)?\s+(?:at|in|on|into|onto)\s+(?:the\s+)?quadrant\s+(Q?\s*\d\s*,?\s*\d)$", re.I)),
]


@dataclass
class Command:
    op: str                 # pick_brick | pick_quadrant | investigate | drop_goal | drop_quadrant | drop_place
    ref: str | None = None  # B2 / Q12 / G1 / P3
    version: int = 1        # investigate only

    def text(self) -> str:
        return {"pick_brick": f"Pick up brick {self.ref}", "pick_quadrant": f"Pick up quadrant {self.ref}",
                "investigate": "IK investigate" + ("" if self.version == 1 else f" v{self.version}"),
                "drop_goal": f"Drop off at goal object {self.ref}",
                "drop_quadrant": f"Drop off at quadrant {self.ref}",
                "drop_place": f"Drop off at place {self.ref}"}[self.op]


class ChainError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def parse_line(line: str) -> Command:
    s = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", str(line)).strip().strip("\"'`").rstrip(".").strip()
    s = re.sub(r"\s+", " ", s)
    for op, pattern in PATTERNS:
        m = pattern.match(s)
        if not m:
            continue
        if op == "investigate":
            return Command(op, None, int(m.group(1) or 1))
        ref = normalize_id(m.group(1))
        if op.endswith("quadrant") and not ref.startswith("Q"):
            ref = "Q" + ref
        if op == "drop_place" and not ref.startswith("P"):
            ref = "P" + ref
        return Command(op, ref)
    raise ValueError(f"not a command: {line!r}. Use one of: " + "; ".join(EXAMPLES))


EXAMPLES = ["Pick up brick B2", "Pick up quadrant Q12", "IK investigate", "IK investigate v2",
            "Drop off at goal object G1", "Drop off at quadrant Q22", "Drop off at place P3"]


def parse_chain(lines) -> list[Command]:
    if isinstance(lines, str):
        lines = [ln for ln in re.split(r"[\n;]+", lines) if ln.strip()]
    commands, errors = [], []
    for i, line in enumerate(lines, 1):
        try:
            commands.append(parse_line(line))
        except ValueError as exc:
            errors.append(f"line {i}: {exc}")
    if errors:
        raise ChainError(errors)
    return commands


def validate(commands: list[Command], ids: SceneIds, *, holding: str | None = None,
             open_end: bool = False) -> list[str]:
    """Return a list of problems (empty = executable). Messages are written for Gemma to fix the chain.

    ``holding``: brick ID already in the gripper when the chain starts (continuing after an inspection).
    ``open_end``: the chain may stop right after an IK investigate with the brick held; the drop-off is decided
    once the anomaly score is back.
    """
    errors: list[str] = []
    moved: set[str] = set()             # bricks already dropped off in this chain
    filled: set[str] = set()            # layout places already used in this chain
    if not commands:
        return ["the chain is empty"]
    for i, cmd in enumerate(commands, 1):
        where = f"step {i} ({cmd.text()})"
        if cmd.op in ("pick_brick", "pick_quadrant"):
            if holding:
                errors.append(f"{where}: the gripper still holds {holding}; drop it off first")
                continue
            brick = resolve_pick(cmd, ids, errors, where, exclude=moved)
            if brick is not None:
                holding = brick.id
        elif cmd.op == "investigate":
            if cmd.version not in INVESTIGATE_ROUTINES:
                errors.append(f"{where}: unknown version {cmd.version}; use IK investigate or IK investigate v2")
            if not holding:
                errors.append(f"{where}: nothing is held; investigate only after a pick")
        else:
            if not holding:
                errors.append(f"{where}: nothing is held; pick a brick before dropping off")
            if resolve_drop(cmd, ids, errors, where) is not None and cmd.op == "drop_place":
                place = ids.get(cmd.ref)
                if cmd.ref in filled:
                    errors.append(f"{where}: {cmd.ref} is already filled earlier in this chain")
                elif blockers := [b.id for b in ids.bricks if b.id not in moved and b.id != holding and not b.in_goal
                                  and np.linalg.norm(b.xyz[:2] - place.xyz[:2]) < 0.045]:
                    errors.append(f"{where}: {cmd.ref} is still occupied by {', '.join(blockers)}; move "
                                  f"{'it' if len(blockers) == 1 else 'them'} first (the chain from arrange has a safe order)")
                elif holding and place.brick not in (None, holding):
                    mine = next((p.id for p in ids.layout.places if p.brick == holding), None)
                    errors.append(f"{where}: {cmd.ref} is planned for {place.brick}"
                                  + (f"; {holding} goes to {mine}" if mine else f"; {holding} has no place in the layout"))
                filled.add(cmd.ref)
            if holding:
                moved.add(holding)
            holding = None
    if holding and not (open_end and commands[-1].op == "investigate"):
        errors.append(f"the chain ends with {holding} still in the gripper; add a drop-off"
                      + (" (or end with IK investigate to decide after the score)" if open_end else ""))
    return errors


def resolve_pick(cmd: Command, ids: SceneIds, errors: list[str], where: str, exclude=()) -> Brick | None:
    if cmd.op == "pick_brick":
        brick = ids.get(cmd.ref)
        if not isinstance(brick, Brick):
            errors.append(f"{where}: {cmd.ref} is not a brick ID; bricks are {', '.join(b.id for b in ids.bricks) or 'none'}")
            return None
    else:
        q = ids.get(cmd.ref)
        if not isinstance(q, Quadrant):
            errors.append(f"{where}: {cmd.ref} is not a quadrant ID")
            return None
        inside = [b for b in ids.bricks_in(q.id) if b.id not in exclude]
        if len(inside) != 1:
            names = ", ".join(b.id for b in inside)
            errors.append(f"{where}: {q.id} holds {len(inside)} pickable bricks{' (' + names + ')' if names else ''}; "
                          "pick quadrant only works with exactly one, otherwise name the brick ID")
            return None
        brick = inside[0]
    if brick.id in exclude:
        errors.append(f"{where}: {brick.id} was already dropped off earlier in this chain")
        return None
    if not brick.can_pick:
        errors.append(f"{where}: {brick.id} is not pickable (hidden/buried)")
        return None
    return brick


def resolve_drop(cmd: Command, ids: SceneIds, errors: list[str], where: str):
    """Return (goal or None, xyz) of the drop point, or None after recording an error."""
    if cmd.op == "drop_goal":
        goal = ids.get(cmd.ref)
        if not isinstance(goal, Goal):
            errors.append(f"{where}: {cmd.ref} is not a goal object; goals are {', '.join(g.id for g in ids.goals) or 'none'}")
            return None
        return goal, goal.xyz
    if cmd.op == "drop_place":
        from src.orchestrator.layout import Place
        place = ids.get(cmd.ref)
        if not isinstance(place, Place):
            errors.append(f"{where}: {cmd.ref} is not a place" + (
                f"; the layout has P1..P{len(ids.layout.places)}" if ids.layout is not None
                else "; call arrange first to lay out the places"))
            return None
        return None, place.xyz
    q = ids.get(cmd.ref)
    if not isinstance(q, Quadrant):
        errors.append(f"{where}: {cmd.ref} is not a quadrant ID")
        return None
    if not q.reachable:
        errors.append(f"{where}: {q.id} is out of reach for a drop-off")
        return None
    blockers = [b.id for b in ids.bricks_in(q.id) if np.linalg.norm(b.xyz[:2] - q.center[:2]) < 0.03]
    if blockers:
        errors.append(f"{where}: the centre of {q.id} is occupied by {', '.join(blockers)}; choose another quadrant")
        return None
    return ids.goal_covering(q.center), q.center


# ---- compilation into executor tasks ------------------------------------------------------------------------------

@dataclass
class VlaTask:
    kind: str                          # vla | ik
    skill: str                         # pick | place | pick_place | inspect_v1 | inspect_v2 | place_ik
    prompt: str | None                 # VLA prompt (one of the trained wordings) or None for IK
    brick: str | None = None           # brick ID (B#) and its simulator / scene-graph name
    brick_source: str | None = None
    brick_xyz: list | None = None      # green crosshair
    goal: str | None = None            # G# or Q## the brick goes to
    goal_source: str | None = None     # bin name for goal objects (None for quadrant circles)
    goal_xyz: list | None = None       # blue circle
    params: dict = field(default_factory=dict)
    steps: list[int] = field(default_factory=list)   # 1-based chain steps this task implements

    def to_json(self) -> dict:
        return asdict(self)


LAYOUT_DROPS = ("ik", "vla")


def compile_chain(commands: list[Command], ids: SceneIds, *, fuse_pick_place: bool = True,
                  holding: str | None = None, open_end: bool = False, layout_drop: str = "ik") -> list[VlaTask]:
    """``layout_drop`` decides how bricks go onto layout places (P#):
    'ik'  = the VLA picks, scripted IK puts the brick down at the exact spot and yaw (shapes look right);
    'vla' = the VLA does pick + drop (blue circle at the place), any rotation (what the policy was trained on)."""
    if layout_drop not in LAYOUT_DROPS:
        raise ValueError(f"layout_drop must be one of {LAYOUT_DROPS}")
    errors = validate(commands, ids, holding=holding, open_end=open_end)
    if errors:
        raise ChainError(errors)
    tasks: list[VlaTask] = []
    held: Brick | None = ids.get(holding) if holding else None
    for i, cmd in enumerate(commands, 1):
        if cmd.op in ("pick_brick", "pick_quadrant"):
            held = resolve_pick(cmd, ids, [], "")
            tasks.append(VlaTask("vla", "pick", PROMPT_PICK, held.id, held.source_id, _r(held.xyz), steps=[i],
                                 params={"from": cmd.ref, "success": "bilateral jaw contact and lift >= 45 mm"}))
        elif cmd.op == "investigate":
            routine = INVESTIGATE_ROUTINES[cmd.version]
            tasks.append(VlaTask("ik", routine["name"], None, held.id, held.source_id, steps=[i],
                                 params={k: v for k, v in routine.items() if k != "name"}))
        else:
            goal, xyz = resolve_drop(cmd, ids, [], "")
            source = goal.source_id if cmd.op == "drop_goal" else None
            params = {"to": cmd.ref, "success": "brick released and resting at the destination"}
            if cmd.op == "drop_place":
                place = ids.get(cmd.ref)
                params["virtual_goal"] = f"place {place.id} of the {ids.layout.shape} layout (drop circle on the table)"
                if layout_drop == "ik":   # never fused: the drop is a scripted IK skill with the place's yaw
                    params.update(yaw_rad=round(place.yaw, 4), rotation="exact",
                                  success="brick resting at the place, long side at yaw_rad")
                    tasks.append(VlaTask("ik", "place_ik", None, held.id, held.source_id, None, cmd.ref, None,
                                         _r(xyz), params, [i]))
                    held = None
                    continue
                params.update(rotation="any", success="brick resting at the place (any rotation)")
            if cmd.op == "drop_quadrant":
                params["virtual_goal"] = "drop circle on the table (like the invisible-bin episodes in training)"
                if goal is not None:
                    params["lands_on"] = goal.id
            prev = tasks[-1] if tasks else None
            if fuse_pick_place and prev is not None and prev.skill == "pick" and prev.brick == held.id:
                # Pick immediately followed by a drop-off: the combined skill the policy was trained on.
                tasks[-1] = VlaTask("vla", "pick_place", PROMPT_COMBINED, held.id, held.source_id, prev.brick_xyz,
                                    cmd.ref, source, _r(xyz), {**prev.params, **params}, prev.steps + [i])
            else:
                tasks.append(VlaTask("vla", "place", PROMPT_PLACE, held.id, held.source_id, None, cmd.ref, source,
                                     _r(xyz), params, [i]))
            held = None
    return tasks


def _r(xyz) -> list:
    return [round(float(v), 4) for v in np.asarray(xyz, float)[:3]]
