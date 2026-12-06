"""Shapes Gemma can arrange bricks in: a number of places (P1..Pn) on an arc, circle, line or grid.

Gemma decides the shape, how many places it has and which brick goes to which place index (e.g. sorted by colour);
this module computes where the places are, checks them (robot safety workspace + reach ring, spacing incl. jaw room,
collisions with bricks that stay and with goal objects, order) and returns the chain to run. Gemma never supplies
coordinates.

Angles (Gemma-facing): measured at the shape centre, 0 = straight ahead (image up, away from the robot),
+90 = image left (robot's left, +y), -90 = image right. Places are numbered from ``start_deg`` to ``end_deg``
(arc), clockwise in the image from ``start_deg`` (circle), from ``start`` to ``end`` (line), row by row from
the far-left corner (grid).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Robot safety workspace for the TCP (configs/sim_env.yaml `workspace` x .10-.43, |y| <= .22, also the real safety
# watchdog) and the measured IK reach ring (docs/orchestrator_example/reach.py, 2026-12-05: r 0.16-0.44 m).
# Places keep 2 cm inside the box: a place on the edge (x = 0.10) tripped the sim safety watchdog on the way down.
# Owner 2026-12-06 10:07: "arrangement tasks fail all the time, make it less scared": wider box (the sort rig tilts
# the tool near the edge of the reach now), less jaw room, closer to plates and other bricks; fit_layout drops bricks
# before it gives up.
WORKSPACE_X = (0.11, 0.42)
WORKSPACE_Y = (-0.24, 0.24)
REACH_R = (0.14, 0.42)

# Duplo footprints (m): length x width. Jaws close across the width, so they need room on the width sides.
FOOTPRINT = {"brick_2x2": (0.032, 0.032), "brick_2x4": (0.064, 0.032)}
DEFAULT_FOOTPRINT = (0.064, 0.032)
JAW_ROOM = 0.012        # free table on each width side for the open jaws to come down and lift off (was 0.020)
GAP = 0.004             # free table on each length side (was 0.008)
GOAL_CLEAR = 0.010      # from a goal object's rim (was 0.02)
BRICK_CLEAR = 0.038     # from a brick that stays (centre to centre, was 0.045)
SHAPES = ("arc", "circle", "line", "grid")


@dataclass
class Place:
    id: str                 # P1
    index: int
    xyz: np.ndarray
    yaw: float              # brick long-axis yaw (rad, world z) the brick should end up with
    quadrant: str | None = None
    brick: str | None = None


@dataclass
class Layout:
    shape: str
    places: list[Place]
    params: dict = field(default_factory=dict)
    order: list[str] = field(default_factory=list)   # brick IDs in execution order

    def get(self, ref) -> Place | None:
        return next((p for p in self.places if p.id == ref), None)

    def table(self) -> list[dict]:
        return [{"place": p.id, "brick": p.brick or "(empty)", "quadrant": p.quadrant or "off the grid",
                 "x_cm": round(100 * float(p.xyz[0]), 1), "y_cm": round(100 * float(p.xyz[1]), 1)} for p in self.places]


def _unit(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([np.cos(a), np.sin(a)])      # 0 deg = +x (away from the robot), +90 = +y (image left)


def _rect(center, yaw, length, width):
    c, s = np.cos(yaw), np.sin(yaw)
    ax, ay = np.array([c, s]), np.array([-s, c])
    return np.array([center + sx * length / 2 * ax + sy * width / 2 * ay for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def _overlap(a, b) -> bool:
    """Separating-axis test for two convex quads."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def _keepout(center, yaw, kind):
    """Footprint inflated by the room the gripper needs around a brick it puts down."""
    length, width = FOOTPRINT.get(kind, DEFAULT_FOOTPRINT)
    return _rect(np.asarray(center, float)[:2], yaw, length + 2 * GAP, width + 2 * JAW_ROOM)


def _anchor(ids, ref, errors, what) -> np.ndarray | None:
    if ref in (None, "", "robot", "base"):
        return np.zeros(2)
    if str(ref).lower() in ("table", "middle", "workspace"):
        return np.array([sum(WORKSPACE_X) / 2, 0.0])
    item = ids.get(str(ref))
    if item is None:
        errors.append(f"{what} {ref!r} is not an ID; use 'robot', 'table' or a B#/G#/Q## ID")
        return None
    xyz = item.center if hasattr(item, "center") else item.xyz
    return np.asarray(xyz, float)[:2]


def _num(value, default, name, errors):
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number, got {value!r}")
        return default


ARC_MARGIN = 0.02          # m: places stay this far inside the workspace box (brick footprint)


def widest_arc(r: float) -> float:
    """Half-angle (deg) of the widest arc around the robot base at radius r that stays inside the workspace box."""
    x0, y1 = WORKSPACE_X[0] + ARC_MARGIN, WORKSPACE_Y[1] - ARC_MARGIN
    a = np.arccos(np.clip(x0 / r, -1, 1)) if r > x0 else 0.0
    b = np.arcsin(np.clip(y1 / r, -1, 1))
    return float(np.degrees(min(a, b)))


def best_arc_radius() -> float:
    """The radius (m) whose widest arc is the longest (the most room between places): ~0.26 m, +-58 deg."""
    rs = np.arange(max(REACH_R[0], 0.16), min(REACH_R[1], 0.36) + 1e-9, 0.005)
    return float(max(rs, key=lambda r: r * np.radians(widest_arc(r))))


def generate(ids, shape, places, *, center=None, radius_cm=None, start_deg=None, end_deg=None, start=None,
             end=None, rows=None, spacing_cm=None, orientation="across", errors=None):
    """Positions (xy) and brick yaws of ``places`` places on the shape. Returns (points, yaws, params)."""
    errors = [] if errors is None else errors
    shape = str(shape or "").strip().lower().replace("half circle", "arc").replace("semicircle", "arc")
    if shape in ("half_circle", "halfcircle", "semi_circle", "curve"):
        shape = "arc"
    if shape in ("row", "column", "straight"):
        shape = "line"
    if shape in ("block", "rows", "matrix"):
        shape = "grid"
    if shape not in SHAPES:
        errors.append(f"shape must be one of {', '.join(SHAPES)} (half circle = arc), got {shape!r}")
        return None
    try:
        n = int(places)
    except (TypeError, ValueError):
        errors.append(f"places must be a whole number, got {places!r}")
        return None
    if not 1 <= n <= 24:
        errors.append(f"places must be between 1 and 24, got {n}")
        return None
    orientation = str(orientation or "across").lower()
    if orientation not in ("across", "along"):
        errors.append("orientation must be 'across' (long side across the shape) or 'along' (long side follows it)")
        orientation = "across"
    params = {"shape": shape, "places": n, "orientation": orientation}
    if shape in ("arc", "circle"):
        c = _anchor(ids, center if center is not None else ("robot" if shape == "arc" else None), errors, "center")
        if shape == "circle" and center in (None, "", "robot", "base"):
            errors.append("a circle needs a center ID (e.g. a goal G#, a quadrant Q## or 'table')")
            return None
        if c is None:
            return None
        around_robot = shape == "arc" and not c.any()
        r = _num(radius_cm, 100 * best_arc_radius() if around_robot else 10.0, "radius_cm", errors) / 100
        if shape == "arc":
            # owner 2026-12-06 12:15 "the half circle doesn't spread over the half circle it has access to": an arc
            # around the robot without given angles spans the widest arc the workspace allows at its radius (was +-50)
            half = widest_arc(r) if around_robot and start_deg in (None, "") and end_deg in (None, "") else 50.0
            a0, a1 = _num(start_deg, half, "start_deg", errors), _num(end_deg, -half, "end_deg", errors)
            angles = np.array([(a0 + a1) / 2]) if n == 1 else np.linspace(a0, a1, n)
        else:
            a0 = _num(start_deg, 0.0, "start_deg", errors)
            angles = a0 - np.arange(n) * 360.0 / n            # clockwise in the image
        pts = np.array([c + r * _unit(a) for a in angles])
        tangent = np.radians(angles) + np.pi / 2
        yaws = tangent if orientation == "along" else tangent - np.pi / 2
        params.update(center=center or ("robot" if shape == "arc" else None), radius_cm=round(r * 100, 1),
                      **({"start_deg": a0, "end_deg": a1} if shape == "arc" else {"start_deg": a0}))
    elif shape == "line":
        p0, p1 = _anchor(ids, start, errors, "start"), _anchor(ids, end, errors, "end")
        if start in (None, "") or end in (None, ""):
            errors.append("a line needs start and end (IDs such as Q11 and Q31, or G1 and G2)")
            return None
        if p0 is None or p1 is None:
            return None
        pts = np.array([(p0 + p1) / 2]) if n == 1 else np.linspace(p0, p1, n)
        direction = np.arctan2(*(p1 - p0)[::-1]) if np.linalg.norm(p1 - p0) > 1e-6 else 0.0
        yaws = np.full(n, direction if orientation == "along" else direction + np.pi / 2)
        params.update(start=start, end=end)
    else:   # grid: rows x cols centred on `center`, rows run left -> right, the first row is the far one
        c = _anchor(ids, center if center not in (None, "", "robot", "base") else "table", errors, "center")
        if c is None:
            return None
        nr = int(_num(rows, 1 if n <= 4 else 2, "rows", errors))
        if nr < 1 or n % nr:
            errors.append(f"places ({n}) must be divisible by rows ({nr}) for a grid")
            return None
        nc, step = n // nr, _num(spacing_cm, 9.0, "spacing_cm", errors) / 100
        pts = np.array([c + [((nr - 1) / 2 - i) * step, ((nc - 1) / 2 - j) * step] for i in range(nr) for j in range(nc)])
        yaws = np.full(n, 0.0 if orientation == "along" else np.pi / 2)   # 'across' = long side left-right
        params.update(center=center or "table", rows=nr, cols=nc, spacing_cm=round(step * 100, 1))
    return pts, np.asarray(yaws, float), params


def plan_layout(ids, shape, places, assignments, **kw):
    """Build and check a layout. Returns (layout, errors, warnings)."""
    from src.orchestrator.scene import Brick, normalize_id

    errors: list[str] = []
    warnings: list[str] = []
    made = generate(ids, shape, places, errors=errors, **kw)
    if made is None or errors:
        return None, errors, warnings
    pts, yaws, params = made
    n = len(pts)
    layout = Layout(params["shape"], [Place(f"P{i + 1}", i + 1, np.array([*pts[i], 0.0]), float(yaws[i]),
                                            ids.grid.locate(pts[i])) for i in range(n)], params)
    # ---- assignments: which brick goes to which place index ---------------------------------------------------
    if isinstance(assignments, dict):
        assignments = [{"brick": k, "place": v} for k, v in assignments.items()]
    seen_b, seen_p, pairs = set(), set(), []
    for i, a in enumerate(assignments or [], 1):
        if not isinstance(a, dict) or "brick" not in a or "place" not in a:
            errors.append(f"assignment {i}: needs 'brick' and 'place', got {a!r}")
            continue
        b = ids.get(str(a["brick"]))
        ref = str(a["place"]).strip().upper().removeprefix("PLACE").strip().removeprefix("P")
        if not isinstance(b, Brick):
            errors.append(f"assignment {i}: {a['brick']} is not a brick ID")
            continue
        if not ref.isdigit() or not 1 <= int(ref) <= n:
            errors.append(f"assignment {i}: place {a['place']!r} is not 1..{n}")
            continue
        if not b.can_pick:                     # left out, not an error (owner 10:07: "less scared"): the rest goes;
            # a brick lying in a plate CAN be arranged (picked out of it): 10:23 B1 was left out "already in G3"
            warnings.append(f"{b.id} left out: {b.skipped or 'hidden'}")
            continue
        if b.id in seen_b:
            errors.append(f"assignment {i}: {b.id} is assigned twice")
        if int(ref) in seen_p:
            errors.append(f"assignment {i}: place P{ref} already has a brick")
        seen_b.add(b.id)
        seen_p.add(int(ref))
        pairs.append((b, layout.places[int(ref) - 1]))
    if not pairs and not errors:
        errors.append("assignments is empty; give [{brick, place}] for every brick to arrange")
    if errors:
        return None, errors, warnings
    for b, p in pairs:
        p.brick = b.id
    kinds = {p.id: ids.get(p.brick).kind if p.brick else max(
        (b.kind for b, _ in pairs), key=lambda k: FOOTPRINT.get(k, DEFAULT_FOOTPRINT)[0]) for p in layout.places}
    # ---- reach + safety workspace -----------------------------------------------------------------------------
    for p in layout.places:
        x, y = p.xyz[:2]
        r = float(np.hypot(x, y))
        problems = []
        if not WORKSPACE_X[0] <= x <= WORKSPACE_X[1]:
            problems.append(f"{100 * x:.0f} cm ahead (allowed {100 * WORKSPACE_X[0]:.0f}-{100 * WORKSPACE_X[1]:.0f})")
        if not WORKSPACE_Y[0] <= y <= WORKSPACE_Y[1]:
            problems.append(f"{100 * abs(y):.0f} cm to the {'left' if y > 0 else 'right'} (max {100 * WORKSPACE_Y[1]:.0f})")
        if not REACH_R[0] <= r <= REACH_R[1]:
            problems.append(f"{100 * r:.0f} cm from the robot base (reach {100 * REACH_R[0]:.0f}-{100 * REACH_R[1]:.0f})")
        if problems:
            errors.append(f"{p.id} is outside the robot's safe workspace: " + ", ".join(problems))
    # ---- spacing between places (footprint + jaw room) ---------------------------------------------------------
    keep = {p.id: _keepout(p.xyz, p.yaw, kinds[p.id]) for p in layout.places}
    foot = {p.id: _rect(p.xyz[:2], p.yaw, *FOOTPRINT.get(kinds[p.id], DEFAULT_FOOTPRINT)) for p in layout.places}
    tight = [(a.id, b.id) for i, a in enumerate(layout.places) for b in layout.places[i + 1:]
             if _overlap(keep[a.id], foot[b.id]) or _overlap(keep[b.id], foot[a.id])]
    if tight:
        hint = "fewer places, a bigger radius/spacing" + (", or orientation 'across'" if params["orientation"] == "along" else "")
        errors.append(f"places too close for the gripper ({', '.join(f'{a}-{b}' for a, b in tight[:4])}"
                      f"{' ...' if len(tight) > 4 else ''}); use {hint}")
    # ---- goal objects and bricks that stay on the table --------------------------------------------------------
    moving = {b.id for b, _ in pairs}
    for p in layout.places:
        for g in ids.goals:
            if np.linalg.norm(p.xyz[:2] - g.xyz[:2]) < g.radius + GOAL_CLEAR:
                errors.append(f"{p.id} lands on {g.id}; move the shape (center/radius/angles)")
        for b in ids.bricks:
            if b.id in moving or b.in_goal:
                continue
            if np.linalg.norm(p.xyz[:2] - b.xyz[:2]) < BRICK_CLEAR:
                errors.append(f"{p.id} is occupied by {b.id}, which is not part of the arrangement")
    if errors:
        return None, errors, warnings
    # ---- execution order: never put a brick where another one still lies ---------------------------------------
    todo, order = list(pairs), []
    while todo:
        free = next(((b, p) for b, p in todo if not any(
            o.id != b.id and np.linalg.norm(p.xyz[:2] - o.xyz[:2]) < 0.045 for o, _ in todo)), None)
        if free is None:
            errors.append("the bricks block each other's places (" + ", ".join(f"{b.id}->{p.id}" for b, p in todo)
                          + "); shift the shape")
            return None, errors, warnings
        order.append(free[0].id)
        todo.remove(free)
    if order != [b.id for b, _ in pairs]:
        warnings.append("execution order changed so no brick is put where another one still lies: " + ", ".join(order))
    layout.order = order
    empty = [p.id for p in layout.places if not p.brick]
    if empty:
        warnings.append(f"{', '.join(empty)} stay empty")
    return layout, errors, warnings


def chain(layout: Layout) -> list[str]:
    by_brick = {p.brick: p.id for p in layout.places if p.brick}
    return [line for b in layout.order for line in (f"Pick up brick {b}", f"Drop off at place {by_brick[b]}")]


GEOMETRY_ERRORS = ("outside the robot's safe workspace", "lands on", "occupied by", "too close", "block each other")


def fit_layout(ids, shape, places, assignments, **given):
    """``plan_layout`` with the geometry search done here instead of by the language model.

    Gemma decides the shape, the number of places and brick -> place index. If the requested (or default) size and
    angles collide with the workspace, goal objects or bricks, try nearby radii / angle ranges / spacings (values
    Gemma gave explicitly are kept as long as possible) and take the closest one that passes. Returns
    (layout, errors, warnings, adjusted) where ``adjusted`` lists the parameters that were changed."""
    layout, errors, warnings = plan_layout(ids, shape, places, assignments, **given)
    if layout is not None or not errors or not all(any(k in e for k in GEOMETRY_ERRORS) for e in errors):
        return layout, errors, warnings, {}
    kind = str(shape or "").lower()
    kind = "arc" if "arc" in kind or "half" in kind or "semi" in kind or kind == "curve" else kind
    candidates = []
    if kind == "arc":
        robot = given.get("center") in (None, "", "robot", "base")
        free_angles = robot and "start_deg" not in given and "end_deg" not in given
        r0 = float(given.get("radius_cm") or (100 * best_arc_radius() if robot else 10))
        a0, a1 = float(given.get("start_deg", 50 if robot else 90)), float(given.get("end_deg", -50 if robot else -90))
        mid, span = (a0 + a1) / 2, a0 - a1
        radii = sorted(range(15, 41) if robot else range(5, 19), key=lambda r: abs(r - r0))
        for r in radii:
            # no angles given: aim for the widest arc at this radius (owner 12:15: spread over all it can reach)
            want = 2 * widest_arc(r / 100) if free_angles else span
            for s in sorted(range(30, 181, 5), key=lambda s: abs(s - want)):
                for shift in (0, 10, -10, 20, -20, 30, -30):
                    candidates.append((abs(r - r0) / 2 + abs(s - want) / 10 + abs(shift) / 10,
                                       {"radius_cm": r, "start_deg": mid + shift + s / 2, "end_deg": mid + shift - s / 2}))
    elif kind == "circle":
        r0 = float(given.get("radius_cm") or 10)
        for r in range(5, 16):
            for start in (0, 15, 30, 45):
                candidates.append((abs(r - r0) + start / 30, {"radius_cm": r, "start_deg": float(given.get("start_deg", 0)) + start}))
    elif kind in ("grid", "block", "rows", "matrix"):
        s0 = float(given.get("spacing_cm") or 9)
        for s in range(6, 14):
            candidates.append((abs(s - s0), {"spacing_cm": s}))
    for _, change in sorted(candidates, key=lambda c: c[0]):
        lay, err, warn = plan_layout(ids, shape, places, assignments, **{**given, **change})
        if lay is not None:
            adjusted = {k: v for k, v in change.items() if given.get(k) != v}
            return lay, [], warn, adjusted
    # still nothing fits: fewer bricks (owner 10:06 "use fewer bricks, just do something") -- drop the last places
    # (and their bricks) one by one, down to half, before giving up
    try:
        n = int(places)
    except (TypeError, ValueError):
        n = 0
    pairs = assignments if isinstance(assignments, list) else [{"brick": k, "place": v} for k, v in (assignments or {}).items()]
    def idx(a):
        ref = str(a.get("place", "")).strip().upper().removeprefix("PLACE").strip().removeprefix("P")
        return int(ref) if ref.isdigit() else 10 ** 6
    for k in range(n - 1, max(2, (n + 1) // 2) - 1, -1):
        keep = [a for a in pairs if isinstance(a, dict) and idx(a) <= k]
        dropped = [str(a.get("brick")) for a in pairs if isinstance(a, dict) and idx(a) > k]
        for _, change in [(0, {})] + sorted(candidates, key=lambda c: c[0]):
            lay, err, warn = plan_layout(ids, shape, k, keep, **{**given, **change})
            if lay is not None:
                adjusted = {kk: v for kk, v in change.items() if given.get(kk) != v}
                adjusted.update(places=k, left_out=dropped)
                return lay, [], warn + [f"only {k} of {n} places fit: {', '.join(dropped)} stay where they are"], adjusted
    return None, errors, warnings, {}


def layout_view(ids, shape, places, assignments, given, result) -> dict:
    """Everything the console needs to draw one arrange call (owner 2026-12-06 10:40: "a proper visualiser for our
    geometric planning"): the limits the planner checks (workspace box, reach ring, clearances), goal objects and
    bricks with their keep-out circles, the fitted places (footprint + jaw-room keep-out, brick, order) and, when the
    request was adjusted or failed, the places as requested with the errors. Plain JSON, metres, base frame."""
    import re
    layout, errors, warnings, adjusted = result
    r2 = lambda v: [round(float(v[0]), 4), round(float(v[1]), 4)]
    poly = lambda q: [r2(p) for p in q]

    def kind_of(bid):
        b = ids.get(bid) if bid else None
        return getattr(b, "kind", None) or "brick_2x4"

    def guide(params):
        g = {"shape": params.get("shape")}
        c = params.get("center")
        try:
            anchor = _anchor(ids, c if c is not None else ("robot" if params.get("shape") == "arc" else None), [], "center")
        except Exception:
            anchor = None
        if anchor is not None:
            g["center"] = r2(anchor)
        for k in ("radius_cm", "start_deg", "end_deg", "spacing_cm", "rows", "cols", "start", "end", "orientation"):
            if k in params:
                g[k] = params[k]
        return g

    view = {"shape": str(shape), "ok": layout is not None, "errors": list(errors or []), "warnings": list(warnings or []),
            "adjusted": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in (adjusted or {}).items()},
            "given": {k: v for k, v in (given or {}).items()},
            "limits": {"workspace_x": WORKSPACE_X, "workspace_y": WORKSPACE_Y, "reach_r": REACH_R, "jaw_room": JAW_ROOM,
                       "gap": GAP, "goal_clear": GOAL_CLEAR, "brick_clear": BRICK_CLEAR},
            "goals": [{"id": g.id, "xy": r2(g.xyz), "radius": round(float(g.radius), 4), "color": g.color, "kind": g.kind}
                      for g in ids.goals],
            "bricks": [], "places": [], "requested": [], "order": []}
    moving = {}
    if layout is not None:
        view["params"] = {k: v for k, v in layout.params.items()}
        view["guide"] = guide(layout.params)
        view["order"] = list(layout.order)
        for p in layout.places:
            k = kind_of(p.brick)
            moving[p.brick] = p.id
            view["places"].append({"id": p.id, "xy": r2(p.xyz), "yaw": round(float(p.yaw), 4), "brick": p.brick,
                                   "kind": k, "foot": poly(_rect(p.xyz[:2], p.yaw, *FOOTPRINT.get(k, DEFAULT_FOOTPRINT))),
                                   "keepout": poly(_keepout(p.xyz, p.yaw, k)),
                                   "step": layout.order.index(p.brick) + 1 if p.brick in layout.order else None})
    if layout is None or adjusted:                     # what was asked for, before the search moved it
        try:
            errs: list = []
            made = generate(ids, shape, places, errors=errs, **(given or {}))
        except Exception:
            made = None
        if made is not None:
            pts, yaws, params = made
            bad = {int(n) for e in (errors or []) for n in re.findall(r"\bP(\d+)\b", e)}
            view["requested_guide"] = guide(params)
            view["requested"] = [{"id": f"P{i + 1}", "xy": r2(pts[i]), "yaw": round(float(yaws[i]), 4),
                                  "foot": poly(_rect(pts[i], yaws[i], *DEFAULT_FOOTPRINT)), "bad": (i + 1) in bad}
                                 for i in range(len(pts))]
    if isinstance(assignments, dict):
        assignments = [{"brick": k, "place": v} for k, v in assignments.items()]
    asked = {str(a.get("brick")): str(a.get("place")) for a in (assignments or []) if isinstance(a, dict)}
    for b in ids.bricks:
        view["bricks"].append({"id": b.id, "xy": r2(b.xyz), "color": b.color, "kind": b.kind, "in_goal": b.in_goal,
                               "can_pick": bool(getattr(b, "can_pick", True)), "place": moving.get(b.id),
                               "asked": b.id in asked, "stays": b.id not in moving and not b.in_goal})
    return view
