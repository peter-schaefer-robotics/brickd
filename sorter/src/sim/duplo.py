"""Duplo shape catalogue for the randomizer: bricks, flat plates, slopes and curved bricks.

Dimensions follow the Duplo system (2x LEGO): 16 mm stud pitch, parts 0.2-0.3 mm under grid
(2x2 = 31.7 mm wide), 19.2 mm brick body, 9.6 mm plate body, ~4.7 mm studs. Masses are BrickLink
weights where known (98223 11.1 g, 98224 13.2 g) and volume estimates otherwise.

Slopes and curved bricks are profiles in the body x-z plane extruded across y; every profile is
convex, so one mesh hull is an exact collider. Body origin = bounding-box centre (same convention
as the box bricks), so ``size`` stays the bounding box used by footprints, clearance and bins.
Body x is the long / slope direction; the jaws always close along body y (vertical side faces).
"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np

PITCH = 0.0159          # stud pitch minus clearance
WIDTH = 0.0318          # 2-stud width
BRICK_H = 0.0192
PLATE_H = 0.0096
STUD_H = 0.0047
STUD_R = 0.0047


@dataclass(frozen=True)
class Shape:
    name: str               # catalogue key
    part: str               # LEGO / BrickLink design id (reference only)
    length: float           # body x extent (m)
    body_h: float           # body height without studs (m)
    mass: float             # nominal kg
    studs: tuple            # (x, y) stud centres relative to the footprint centre
    profile: tuple | None = None   # convex (x, z) polygon, z from 0 (bottom) to body_h; None = box
    grasp_dz: float = 0.005        # TCP height above the bounding-box centre for the grasp
    oriented: bool = False         # square footprint but only one grasp axis (slopes / curves)
    width: float = WIDTH           # body y extent (m); 2 studs except the slim 1xN bricks

    @property
    def size(self) -> np.ndarray:
        return np.array([self.length, self.width, self.body_h + (STUD_H if self.studs else 0.0)])


def _grid(nx: int, ny: int = 2, x0: float = 0.0) -> tuple:
    return tuple((x0 + (i - (nx - 1) / 2) * PITCH, (j - (ny - 1) / 2) * PITCH) for i in range(nx) for j in range(ny))


def _curve(x_start: float, x_end: float, z_top: float, z_end: float, n: int = 7) -> list:
    """Convex quarter-ellipse from (x_start, z_top) falling to (x_end, z_end)."""
    t = np.linspace(0, np.pi / 2, n)
    return [(x_start + (x_end - x_start) * np.sin(a), z_end + (z_top - z_end) * np.cos(a)) for a in t]


def _shapes() -> dict:
    L2, L3, L4 = 0.0318, 0.0477, 0.0636
    slope_h = 0.0288                       # 1.5 bricks
    shapes = [
        Shape('brick_2x2', '3437', L2, BRICK_H, 0.0068, _grid(2)),
        Shape('brick_2x4', '3011', L4, BRICK_H, 0.0120, _grid(4)),
        Shape('plate_2x4', '40666', L4, PLATE_H, 0.0080, _grid(4), grasp_dz=0.0),
        Shape('slope_2x2', '6474', L2, slope_h, 0.0075, _grid(1, x0=-PITCH / 2),
              profile=((-L2 / 2, 0), (L2 / 2, 0), (L2 / 2, slope_h - L2 / 2), (0, slope_h), (-L2 / 2, slope_h)),
              grasp_dz=0.0, oriented=True),
        Shape('curved_2x2', '11170', L2, slope_h, 0.0075, _grid(1, x0=-PITCH / 2),
              profile=((-L2 / 2, 0), (L2 / 2, 0), *_curve(0, L2 / 2, slope_h, 0.006), (-L2 / 2, slope_h)),
              grasp_dz=0.0, oriented=True),
        Shape('curved_2x3', '2302', L3, BRICK_H, 0.0090, _grid(1, x0=-L3 / 2 + PITCH / 2),
              profile=((-L3 / 2, 0), (L3 / 2, 0), *_curve(-L3 / 2 + PITCH, L3 / 2, BRICK_H, 0.004), (-L3 / 2, BRICK_H)),
              grasp_dz=0.002),
        Shape('curved_2x4', '98223', L4, BRICK_H, 0.0111, _grid(2),
              profile=((-L4 / 2, 0), (L4 / 2, 0), *_curve(PITCH, L4 / 2, BRICK_H, 0.004),
                       *reversed([(-x, z) for x, z in _curve(PITCH, L4 / 2, BRICK_H, 0.004)]), (-L4 / 2, 0)),
              grasp_dz=0.002),
        # Owner 2026-12-05: the blue 2x1 on the real table, for the twin-render.
        # Same definition as so101-twin twin/objects.py (one stud long in x, two wide in y; mass estimated from the
        # 2x2) so tracked twin poses map 1:1. NOT in any training data: sim_env.yaml brick.kinds does not list it.
        Shape('brick_1x2', '', PITCH, BRICK_H, 0.0035, _grid(1)),
        # Owner 2026-12-06: "slim ones" for the grasp retrain (src/data/gen_skill_segments.py). 1x4: four studs in x,
        # one stud wide (y); 2x2 plate: half-height 2x2. Masses scaled from the 2x4 brick / 2x4 plate by volume.
        Shape('brick_1x4', '', L4, BRICK_H, 0.0062, _grid(4, 1), width=PITCH),
        Shape('plate_2x2', '', L2, PLATE_H, 0.0042, _grid(2), grasp_dz=0.0),
        # Owner 2026-12-06: the double-high 2x1 on the real table (1x2x2 Duplo).
        Shape('brick_1x2_tall', '', PITCH, 2 * BRICK_H, 0.0065, _grid(1), grasp_dz=0.008),
    ]
    return {s.name: s for s in shapes}


SHAPES = _shapes()
ORIENTED = {name for name, s in SHAPES.items() if s.oriented}


def shape_of(kind: str) -> Shape | None:
    """Catalogue entry; the legacy kind 'duplo' (box brick sized by the randomizer) returns None."""
    return SHAPES.get(kind)


def grasp_dz(kind: str) -> float:
    s = SHAPES.get(kind)
    return s.grasp_dz if s else 0.005


def _fmt(v) -> str:
    return ' '.join(f'{float(x):.6g}' for x in np.asarray(v).ravel())


def add_shape(root: ET.Element, body: ET.Element, name: str, shape: Shape, mass: float, color, contact: dict) -> None:
    """Add collider + visual geoms for `shape` to `body` (and its hull mesh to <asset>)."""
    size = shape.size
    bottom = -size[2] / 2
    rgba = _fmt([*color, 1])
    stud_mass = mass * 0.04 / max(1, len(shape.studs))
    body_mass = mass - stud_mass * len(shape.studs)
    if shape.profile is None:
        ET.SubElement(body, 'geom', {'name': name + '_shell', 'type': 'box', 'mass': f'{body_mass:.6g}', 'rgba': rgba,
                                     'size': _fmt([shape.length / 2, shape.width / 2, shape.body_h / 2]),
                                     'pos': _fmt([0, 0, bottom + shape.body_h / 2]), **contact})
    else:
        asset = root.find('asset')
        if asset is None:
            asset = ET.SubElement(root, 'asset')
        verts = [(x, y, bottom + z) for x, z in shape.profile for y in (-shape.width / 2, shape.width / 2)]
        ET.SubElement(asset, 'mesh', {'name': name + '_hull', 'vertex': _fmt(verts)})
        ET.SubElement(body, 'geom', {'name': name + '_shell', 'type': 'mesh', 'mesh': name + '_hull',
                                     'mass': f'{body_mass:.6g}', 'rgba': rgba, **contact})
    top = bottom + shape.body_h
    if shape.profile is not None:
        # Studs sit on the flat (highest) part of the profile.
        top = bottom + max(z for _, z in shape.profile)
    for j, (x, y) in enumerate(shape.studs):
        ET.SubElement(body, 'geom', {'name': f'{name}_stud{j}', 'type': 'cylinder', 'size': _fmt([STUD_R, STUD_H / 2]),
                                     'pos': _fmt([x, y, top + STUD_H / 2]), 'mass': f'{stud_mass:.6g}', 'rgba': rgba,
                                     **contact})
