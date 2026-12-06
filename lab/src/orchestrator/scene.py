"""Operator-facing IDs for everything the orchestrator can refer to.

Gemma never sees simulator names (brick_3, bin_good). It sees short, stable IDs that are also drawn on the
overhead image:

- ``B1, B2, ...``  bricks, numbered in image reading order (top row first, then left to right)
- ``G1, G2, ...``  goal objects: bins, bowls, plates and the "invisible" drop circles
- ``Q<col><row>``  table quadrants (cells of a grid over the table); col counts left to right, row top to bottom

Image convention (the overhead view in ``overlay.py``): the robot base is at the bottom edge, image up is world +x
(away from the robot) and image right is world -y. "Left" in the image is therefore the robot's left.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np

ID_RE = re.compile(r"^(?:B\d+|G\d+|Q\d\d|P\d+)$")


@dataclass
class Brick:
    id: str                 # B1
    source_id: str          # simulator / scene-graph name (brick_3)
    xyz: np.ndarray         # world metres (centre)
    kind: str               # brick_2x4, plate_2x4, duplo (double), ...
    color: str              # plain colour name
    quadrant: str | None    # Q21 or None (off the grid)
    in_goal: str | None = None     # G# when the brick already rests in a goal object
    visible: bool = True           # visible from the overhead view (not buried under another brick)
    skipped: str | None = None     # why the chain skips it for now (out of reach, not seen, the operator said ignore)

    @property
    def pickable(self) -> bool:
        """Free on the table (quadrant picks, layouts and look-alike checks use only these)."""
        return self.visible and self.in_goal is None and not self.skipped

    @property
    def can_pick(self) -> bool:
        """Can be picked by its ID: also out of a bowl or plate (owner 2026-12-05: "Gemma should be able to tell the
        VLA to pick from bowls")."""
        return self.visible and not self.skipped


@dataclass
class Goal:
    id: str                 # G1
    source_id: str          # bin_good / bin_reject / bin_structural
    xyz: np.ndarray
    kind: str               # box | bowl | plate | circle (invisible: only the drop marker exists)
    color: str
    radius: float           # footprint radius (m), approximate for boxes
    role: str               # good | reject | structural (controller semantics, shown to Gemma as a hint only)
    quadrant: str | None = None


@dataclass
class Quadrant:
    id: str                 # Q12
    col: int                # 1..cols, left to right in the image
    row: int                # 1..rows, top to bottom in the image
    x_range: tuple[float, float]   # world x bounds (m)
    y_range: tuple[float, float]   # world y bounds (m)
    reachable: bool         # the cell centre is inside the arm's comfortable reach
    name: str = ""          # position words, e.g. "top-left" (image view)

    @property
    def center(self) -> np.ndarray:
        return np.array([sum(self.x_range) / 2, sum(self.y_range) / 2, 0.0])


@dataclass
class QuadrantGrid:
    """A cols x rows grid over the table. Defaults cover the brick area and the bin ring (sim_env.yaml)."""
    x_range: tuple[float, float] = (0.10, 0.36)    # world x: near (robot) .. far
    y_range: tuple[float, float] = (-0.21, 0.21)   # world y
    cols: int = 3                                  # owner 2026-12-05: big cells (3 x 2), uncluttered image
    rows: int = 2
    reach_m: float = 0.36                          # bins.edge.r_max: farther drop-offs are refused

    def __post_init__(self):
        if not (1 <= self.cols <= 9 and 1 <= self.rows <= 9):
            raise ValueError("quadrant grid supports 1..9 columns and rows (IDs are Q<col><row>)")

    def cells(self) -> list[Quadrant]:
        xs = np.linspace(*self.x_range, self.rows + 1)   # rows run along x: row 1 (top of the image) is the far edge
        ys = np.linspace(*self.y_range, self.cols + 1)   # cols run along y: col 1 (image left) is +y
        out = []
        for row in range(1, self.rows + 1):
            x_hi, x_lo = xs[self.rows - row + 1], xs[self.rows - row]
            for col in range(1, self.cols + 1):
                y_hi, y_lo = ys[self.cols - col + 1], ys[self.cols - col]
                center = np.array([(x_lo + x_hi) / 2, (y_lo + y_hi) / 2])
                out.append(Quadrant(f"Q{col}{row}", col, row, (float(x_lo), float(x_hi)), (float(y_lo), float(y_hi)),
                                    bool(np.linalg.norm(center) <= self.reach_m), self.position_name(col, row)))
        return out

    def position_name(self, col: int, row: int) -> str:
        vertical = {1: ["middle"], 2: ["top", "bottom"], 3: ["top", "middle", "bottom"]}.get(self.rows)
        horizontal = {1: ["center"], 2: ["left", "right"], 3: ["left", "center", "right"]}.get(self.cols)
        if vertical is None or horizontal is None:
            return f"column {col} of {self.cols}, row {row} of {self.rows}"
        v, h = vertical[row - 1], horizontal[col - 1]
        return "center" if (v, h) == ("middle", "center") else f"{v}-{h}".replace("middle-", "").replace("-center", "")

    def locate(self, xy) -> str | None:
        x, y = float(xy[0]), float(xy[1])
        for q in self.cells():
            if q.x_range[0] <= x <= q.x_range[1] and q.y_range[0] <= y <= q.y_range[1]:
                return q.id
        return None


@dataclass
class SceneIds:
    bricks: list[Brick]
    goals: list[Goal]
    quadrants: list[Quadrant]
    grid: QuadrantGrid = field(default_factory=QuadrantGrid)
    layout: object = None       # layout.Layout from Gemma's arrange tool: places P1..Pn

    # ---- lookup ---------------------------------------------------------------------------------------------
    def get(self, ref: str):
        ref = normalize_id(ref)
        for group in (self.bricks, self.goals, self.quadrants):
            for item in group:
                if item.id == ref:
                    return item
        if self.layout is not None and ref.startswith("P"):
            return self.layout.get(ref)
        return None

    def bricks_in(self, quadrant: str, pickable_only: bool = True) -> list[Brick]:
        quadrant = normalize_id(quadrant)
        return [b for b in self.bricks if b.quadrant == quadrant and (b.pickable or not pickable_only)]

    def goals_in(self, quadrant: str) -> list[Goal]:
        """Goal objects whose centre lies in the quadrant."""
        quadrant = normalize_id(quadrant)
        return [g for g in self.goals if g.quadrant == quadrant]

    def goal_covering(self, xy) -> Goal | None:
        """The goal object whose footprint contains the point (drop-offs there land in/on that goal)."""
        return next((g for g in self.goals if np.linalg.norm(np.asarray(xy, float)[:2] - g.xyz[:2]) <= g.radius), None)

    # ---- text for the language model ------------------------------------------------------------------------
    def describe(self) -> str:
        """Compact table Gemma reads next to the overlay image."""
        lines = ["BRICKS (pick targets):"]
        for b in self.bricks:
            status = f"SKIPPED ({b.skipped}): leave it out" if b.skipped else \
                ("lies in " + b.in_goal + ", can be picked out by its ID") if b.in_goal and b.visible else \
                "pickable" if b.pickable else "hidden/buried"
            m = re.search(r"(\d)x(\d)", b.kind or "")
            size = f", footprint {int(m.group(1)) * int(m.group(2))} studs" if m else ""
            lines.append(f"  {b.id}: {b.color} {pretty_kind(b.kind)}{size}, in {b.quadrant or 'no quadrant'}, {status}")
        if not self.bricks:
            lines.append("  (none)")
        lines.append("GOAL OBJECTS (drop-off targets):")
        for g in self.goals:
            what = "drop circle on the table (no receptacle)" if g.kind == "circle" else f"{g.color} {g.kind}".strip()
            lines.append(f"  {g.id}: {what}, in {g.quadrant or 'no quadrant'}, controller role '{g.role}'")
        if not self.goals:
            lines.append("  (none)")
        lines.append(f"QUADRANTS: grid of {self.grid.cols} columns x {self.grid.rows} rows, IDs Q<col><row>, "
                     "col 1 = image left, row 1 = image top (far from the robot).")
        for q in self.quadrants:
            names = [b.id for b in self.bricks_in(q.id, pickable_only=False)] + [g.id for g in self.goals_in(q.id)]
            notes = "" if q.reachable else ", OUT OF REACH for drop-off"
            covering = self.goal_covering(q.center)
            if covering is not None:
                notes += f", centre lies on {covering.id}"
            lines.append(f"  {q.id} ({q.name}): contains {', '.join(names) if names else 'nothing'}{notes}")
        return "\n".join(lines)

    def to_json(self) -> dict:
        def clean(d):
            return {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        return {"bricks": [clean(asdict(b)) | {"pickable": b.pickable} for b in self.bricks],
                "goals": [clean(asdict(g)) for g in self.goals],
                "quadrants": [asdict(q) | {"center": np.round(q.center, 4).tolist()} for q in self.quadrants],
                "grid": asdict(self.grid)}


def normalize_id(ref: str) -> str:
    """'b2' -> 'B2', 'q 1 2' / 'Q1,2' / 'quadrant 12' -> 'Q12', 'goal 3' -> 'G3'."""
    s = str(ref).strip().upper()
    s = re.sub(r"^(BRICK|GOAL(?:\s+OBJECT)?|QUADRANT|PLACE|SLOT)\s*",
               lambda m: {"B": "B", "G": "G", "Q": "Q", "P": "P", "S": "P"}[m.group(1)[0]], s)
    s = re.sub(r"[\s,_\-]", "", s)
    return s


def pretty_kind(kind: str) -> str:
    if kind == "duplo":
        return "double brick (two clicked together)"
    name, _, size = kind.partition("_")
    return f"{size} {name}" if size else name


def reading_order(items, key_xy):
    """Sort by image rows (far x first, 25 mm bands), then image left to right (+y first)."""
    return sorted(items, key=lambda it: (-round(float(key_xy(it)[0]) / 0.025), -float(key_xy(it)[1])))


# ---- builders ---------------------------------------------------------------------------------------------------

def color_name(model, body) -> str:
    """Plain colour of a sim body, ignoring defect-mark geoms (``<body>_mark*``): they are near-black, outvote the shell
    on a marked brick ("black") and would leak the defect to Gemma. Training prompts keep ``brick_colors.color_name``."""
    from src.sim.brick_colors import COLORS

    bid = model.body(body).id
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and "_mark" not in (model.geom(g).name or "")]
    rgbs = [model.geom_rgba[g][:3] for g in geoms if model.geom_rgba[g][3] > 0.5]
    rgbs += [model.mat_rgba[model.geom_matid[g]][:3] for g in geoms if model.geom_matid[g] >= 0]
    if not rgbs:
        return ""
    rgb = np.mean(rgbs, 0)
    return min(COLORS, key=lambda k: float(np.sum((np.array(COLORS[k]) - rgb) ** 2)))


def from_env(env, grid: QuadrantGrid | None = None, visible: set[str] | None = None) -> SceneIds:
    """Ground-truth IDs from a live ``SO101Env`` (sim). ``visible``: brick names seen from the overhead camera."""
    grid = grid or QuadrantGrid()
    goals = []
    bin_names = list(env.rnd.bins)
    for name in reading_order(bin_names, lambda n: env.bin_position(n)):
        spec = env.rnd.bin_specs.get(name, {})
        kind = "circle" if spec.get("invisible") else ("plate" if spec.get("plate") else spec.get("kind", "box"))
        radius = float(spec.get("radius") or np.linalg.norm(env.cfg["bins"]["inner_half"]))
        if spec.get("kind") == "box":
            radius = float(np.linalg.norm(env.cfg["bins"]["inner_half"]))
        xyz = env.bin_position(name)
        goals.append(Goal(f"G{len(goals) + 1}", name, xyz, kind, "" if kind == "circle" else color_name(env.model, name),
                          radius, name.removeprefix("bin_"), grid.locate(xyz)))
    by_source = {g.source_id: g.id for g in goals}
    bricks = []
    for b in reading_order(env.rnd.bricks, lambda br: env.brick_position(br.name)):
        xyz = env.brick_position(b.name)
        in_goal = next((by_source[d] for d in bin_names if env.in_bin(b.name, d)), None)
        bricks.append(Brick(f"B{len(bricks) + 1}", b.name, xyz, b.kind, color_name(env.model, b.name),
                            grid.locate(xyz), in_goal, True if visible is None else b.name in visible))
    return SceneIds(bricks, goals, grid.cells(), grid)


def from_graph(graph: dict, grid: QuadrantGrid | None = None, colors: dict[str, str] | None = None) -> SceneIds:
    """IDs from a perception scene graph (``SimExecutor.scan()`` / real robot): nodes = bricks, bins = goals."""
    grid = grid or QuadrantGrid()
    colors = colors or {}
    goals = []
    for name in reading_order(list(graph.get("bins", {})), lambda n: graph["bins"][n]["pos_3d"]):
        node = graph["bins"][name]
        xyz = np.asarray(node["pos_3d"], float)
        goals.append(Goal(f"G{len(goals) + 1}", name, xyz, node.get("kind", "box"), colors.get(name, ""),
                          float(node.get("radius", 0.06)), name.removeprefix("bin_"), grid.locate(xyz)))
    buried = {b for a, rel, b in graph.get("edges", []) if rel == "ON_TOP_OF"}
    bricks = []
    nodes = graph.get("nodes", {})
    for key in reading_order(list(nodes), lambda k: nodes[k]["pos_3d"]):
        node = nodes[key]
        xyz = np.asarray(node["pos_3d"], float)
        in_goal = next((g.id for g in goals if node.get("in_bin") and np.linalg.norm(xyz[:2] - g.xyz[:2]) < g.radius + .02), None)
        bricks.append(Brick(f"B{len(bricks) + 1}", node.get("source_id", key), xyz, node.get("label", "brick"),
                            colors.get(key, node.get("color", "")), grid.locate(xyz), in_goal,
                            not node.get("missed") and key not in buried))
    return SceneIds(bricks, goals, grid.cells(), grid)
