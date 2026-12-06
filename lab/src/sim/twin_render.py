"""Twin render: draw a tracked world state with the renderer the policy was trained on.

The twin (so101-twin) tracks reality into a World: six joint angles, bricks (kind, colour, pose) and plates.
This module rebuilds that state in the training scene (SO101Env + build_aligned_cfg + paint_real_appearance)
and returns what render_aligned_cameras gave the policy in training: top (480x480 canonical warp, cutout,
green crosshair, blue circle), side and hand. Nothing is stepped: joint angles and object poses are written
into MjData, then mj_forward, then the unchanged render_aligned_cameras.

    renderer = TrainRenderer()                         # nominal cameras, zero jitter, one training seed for the look
    images = renderer.render(world, src_xy, dst_xy)    # {"top", "side", "hand"}, uint8 RGB
    state = renderer.state(world)                      # observation.state in RANGE_M100_100 (training calibration)

World is read by attribute only (twin/world.py; this module does not import the twin):
    world.q                  six joint angles in Menagerie radians, order shoulder_pan .. gripper
    world.bricks[i]          .id, .kind, .color (RGB 0..1 or a colour name), .pos (bounding-box centre), .quat (w, x, y, z)
    world.bins[i]            .id, .kind, .color, .pos (centre of the bottom), .quat, .radius (outer), .height (rim top)
    world.unknowns           ignored: unknown objects are not drawn

Mapping to the training scene:
- brick colour: the training RGB (REAL_BRICK_COLORS) of that colour name, never the measured colour;
- brick kind: a key of the training catalogue (src/sim/duplo.py), after `kind_map` (rounded_2x3 -> curved_2x3:
  same bounding box, rounded end on the same side). A kind outside the catalogue is drawn only if `shapes`
  holds its duplo.Shape (the twin's own kinds); otherwise building raises ValueError;
- receptacle: 'plate_round' (also 'plate', 'bowl') is the training plate geometry (flat base, 16-facet rim) at
  the given size, 'box' the training walled box, 'spot' / 'invisible' / 'none' nothing (only the blue circle);
  so is any receptacle flatter than 4 mm (a mark on the table).
  The twin gives the outer radius and the rim height above the table; the training geometry has a 4 mm base
  and wall, so inner radius = radius - 0.004 and wall = height - 0.004;
- a held brick is drawn at the pose the World gives it; the compliant pad joints stay at rest.

The model is compiled once per inventory (kinds, colours, receptacle sizes); poses are written every frame.

Notes:
- World.table_z is not used: the training table top is the plane z = 0 of the base frame (where the canonical
  top view is exact). Objects are drawn at the heights the World gives them.
- The model keeps the spare brick bodies of a training scene (parked below the table), so its extent, and with
  it the cameras' near plane (1% of the extent: 14 mm) and the depth precision, are those of a training scene.
  With 8 or more bricks no spare is left and the near plane comes in to about 8 mm.
- so101-twin/tests/test_twin_render.py: with the World taken from a training environment's ground truth the
  three images equal the environment's own, pixel for pixel (catalogue bricks, kinematics current).
"""
from __future__ import annotations

import colorsys
import io
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")  # src.sim.env would pick osmesa, which macOS lacks

import mujoco as mj
import numpy as np

from src.sim.real_align import (
    REAL_BRICK_COLORS,
    REAL_SIDE_POS,
    REAL_SIDE_TGT,
    REAL_SIDE_UP,
    REAL_TOP_POS,
    REAL_TOP_TGT,
    REAL_TOP_UP,
    build_aligned_cfg,
    look_at_xyaxes,
    m100_from_rad,
    paint_real_appearance,
    render_aligned_cameras,
)

# Names of REAL_BRICK_COLORS, in its order
TRAIN_COLOR_NAMES = ("cyan", "orange", "green", "blue", "red", "yellow")
TRAIN_COLORS = dict(zip(TRAIN_COLOR_NAMES, REAL_BRICK_COLORS))

# Twin kinds without a training shape -> the closest training kind with the same bounding box
KIND_PROXY = {"rounded_2x3": "curved_2x3"}

# Receptacle base and wall thickness in the randomizer (t = .004)
BIN_THICKNESS = 0.004
# Real plate (IKEA KALAS), used when a Bin has no measured size (radius or height <= 0)
PLATE_RADIUS = 0.095
PLATE_HEIGHT = 0.028
NOT_DRAWN = ("spot", "invisible", "none")

# How the training frames were stored: meta/info.json of IntelHack/so101-sim-cutout-wide-400
# (video.codec av1, pix_fmt yuv420p, g 2, crf 30, preset 12, backend pyav = LeRobot's libsvtav1 encoder).
VIDEO = {"vcodec": "libsvtav1", "pix_fmt": "yuv420p", "g": 2, "crf": 30, "preset": 12, "fps": 30}

# Model is rebuilt when a receptacle's size or colour moves further than this from the built one
REBUILD_SIZE_M = 0.002
REBUILD_COLOR = 0.03

# The look (materials, table, marker sheets, lights) is the training scene of one seed. 332 has no marker sheets
# (they are not tracked) and sits near the middle of every range: lights 0.90 / 1.04 of 0.65..1.3, table grey
# 0.81 of 0.72..0.88, arm white (0.87, 0.89, 0.89). Any seed is a draw from the training distribution.
DEFAULT_SEED = 332


def twin_cfg(seed: int, *, cam_mode: str = "nominal", hand_blur: float = 0.0, table_tilt: bool = False) -> dict:
    """Training config (build_aligned_cfg, cutout) for the twin render.

    cam_mode "nominal": the measured real camera poses with zero pose jitter, zero tilt and the nominal field
    of view (the centre of the training distribution). "wide" / "tight": the seed's training jitter, unchanged.
    table_tilt False puts the table flat at z = 0 like the real one; True keeps the seed's training tilt.
    Neither switch changes the number of random draws, so lights and materials stay those of the seed.
    """
    cfg = build_aligned_cfg(bg_mode="cutout", cam_mode="wide" if cam_mode == "nominal" else cam_mode, seed=seed)
    if cam_mode == "nominal":
        cfg["cameras"]["top"] = {
            "pos": REAL_TOP_POS.tolist(),
            "xyaxes": look_at_xyaxes(REAL_TOP_POS, REAL_TOP_TGT, REAL_TOP_UP),
            "fovy": 43.4,
        }
        cfg["cameras"]["inspect"] = {
            "pos": REAL_SIDE_POS.tolist(),
            "xyaxes": look_at_xyaxes(REAL_SIDE_POS, REAL_SIDE_TGT, REAL_SIDE_UP),
            "fovy": 43.4,
        }
        cfg["cameras"]["wrist"] = {"fovy": 70.1}
        cfg["cameras"]["jitter_m"] = 0.0
        cfg["cameras"]["top_tilt_deg"] = 0.0
    if not table_tilt:
        cfg["randomization"]["table_tilt_deg"] = 0.0
    cfg["hand_blur_sigma"] = float(hand_blur)
    return cfg


def train_color(color) -> tuple[str, list[float]]:
    """(name, training RGB) for a colour name or an RGB triple (0..1).

    An RGB triple maps to the training colour nearest in hue: display and measured colours differ from the
    training RGB in brightness and saturation far more than in hue (a display blue is as close to the training
    cyan as to the training blue in RGB). A grey has no hue and maps to the nearest RGB.
    """
    if isinstance(color, str):
        if color not in TRAIN_COLORS:
            raise ValueError(f"no training brick colour named {color!r}; known: {TRAIN_COLOR_NAMES}")
        return color, list(TRAIN_COLORS[color])
    rgb = np.clip(np.asarray(color, dtype=np.float64)[:3], 0.0, 1.0)
    hue, sat, _ = colorsys.rgb_to_hsv(*rgb)
    if sat < 0.15:
        name = min(TRAIN_COLORS, key=lambda n: float(np.linalg.norm(rgb - TRAIN_COLORS[n])))
    else:
        def hue_gap(n: str) -> float:
            d = abs(hue - colorsys.rgb_to_hsv(*TRAIN_COLORS[n])[0])
            return min(d, 1.0 - d)
        name = min(TRAIN_COLORS, key=hue_gap)
    return name, list(TRAIN_COLORS[name])


def video_roundtrip(rgb: np.ndarray, **overrides) -> np.ndarray:
    """One frame through the training video storage: LeRobot's encoder settings (VIDEO), then decode to RGB.

    The frame is encoded alone, so it is a key frame; in the training videos (g = 2) every second frame is one,
    the others are predicted from the frame before.
    """
    os.environ.setdefault("SVT_LOG", "1")  # errors only: SVT-AV1 prints its configuration for every encoder otherwise
    import av

    opts = {**VIDEO, **overrides}
    h, w = rgb.shape[:2]
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        stream = out.add_stream(
            opts["vcodec"],
            opts["fps"],
            options={k: str(opts[k]) for k in ("g", "crf", "preset") if opts.get(k) is not None},
        )
        stream.pix_fmt = opts["pix_fmt"]
        stream.width = w
        stream.height = h
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")):
            out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    buf.seek(0)
    with av.open(buf, "r") as inp:
        frame = next(inp.decode(video=0))
        return frame.to_ndarray(format="rgb24")


def _unit_quat(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])


def _yaw(quat) -> float:
    w, x, y, z = _unit_quat(quat)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class TrainRenderer:
    """The training scene for a given inventory, drawn kinematically from a World.

    seed        the training seed that fixes materials, table, marker sheets and lights
    cam_mode    "nominal" (zero jitter) or a build_aligned_cfg mode ("wide", "tight": the seed's jitter)
    hand_blur   Gaussian sigma on the hand view (training drew 0, 0, 0.6, 1.0 or 1.4 per episode)
    video       pass every view through the training video encode and decode (video_roundtrip)
    table_tilt  keep the seed's training table tilt (up to 2 deg); False = flat table, like the real one
    kind_map    twin kind -> training kind (default KIND_PROXY); {} draws every kind as itself
    shapes      extra duplo.Shape entries by kind, for kinds outside the training catalogue
    """

    def __init__(
        self,
        seed: int = DEFAULT_SEED,
        cam_mode: str = "nominal",
        hand_blur: float = 0.0,
        *,
        video: bool = True,
        table_tilt: bool = False,
        kind_map: dict | None = None,
        shapes: dict | None = None,
    ):
        self.seed = int(seed)
        self.cam_mode = cam_mode
        self.hand_blur = float(hand_blur)
        self.video = bool(video)
        self.table_tilt = bool(table_tilt)
        self.kind_map = dict(KIND_PROXY if kind_map is None else kind_map)
        self.shapes = dict(shapes or {})
        self.env = None
        self.builds = 0
        self._key = None

    # --- World -> training scene ------------------------------------------------------------------------

    def _inventory(self, world) -> tuple[list, list]:
        """What the compiled model depends on, and the poses to write: one entry per drawn brick / receptacle."""
        from src.sim.duplo import SHAPES

        bricks = []
        for b in sorted(world.bricks, key=lambda b: b.id):
            kind = self.kind_map.get(b.kind, b.kind)
            shape = None if kind in SHAPES else self.shapes.get(kind)
            if kind not in SHAPES and shape is None:
                raise ValueError(
                    f"brick {b.id}: kind {b.kind!r} is not in the training catalogue {sorted(SHAPES)}; "
                    "map it with kind_map or pass its duplo.Shape in shapes"
                )
            name, rgb = train_color(b.color)
            bricks.append({"id": b.id, "kind": kind, "shape": shape, "color_name": name, "color": rgb,
                           "pos": np.asarray(b.pos, dtype=np.float64), "quat": _unit_quat(b.quat)})
        bins = []
        for b in sorted(world.bins, key=lambda b: b.id):
            pose = {"pos": np.asarray(b.pos, dtype=np.float64), "quat": _unit_quat(b.quat)}
            if b.kind in NOT_DRAWN or 0.0 < b.height < BIN_THICKNESS:
                # As in training: the spot is a body without geometry. Flatter than the training receptacle's base
                # means a mark on the table, not a thing (twin/sim_bridge.py gives a drop spot as a 1 mm disc).
                bins.append({"id": b.id, "kind": "invisible", "radius": 0.0, "rim": 0.0, "color": [0.0, 0.0, 0.0], **pose})
                continue
            if b.kind not in ("plate_round", "plate", "bowl", "box"):
                raise ValueError(f"receptacle {b.id}: unknown kind {b.kind!r}")
            radius = float(b.radius) if b.radius > 0 else PLATE_RADIUS
            height = float(b.height) if b.height > 0 else PLATE_HEIGHT
            bins.append({"id": b.id, "kind": "box" if b.kind == "box" else "plate",
                         "radius": max(radius - BIN_THICKNESS, 0.005), "rim": max(height - BIN_THICKNESS, 0.0005),
                         "color": [float(v) for v in np.asarray(b.color, dtype=np.float64)[:3]], **pose})
        return bricks, bins

    @staticmethod
    def _key_of(bricks: list, bins: list) -> tuple:
        return (tuple((b["id"], b["kind"], b["color_name"]) for b in bricks),
                tuple((b["id"], b["kind"], b["radius"], b["rim"], *b["color"]) for b in bins))

    def _fits(self, key: tuple) -> bool:
        """True if the built model can show this inventory (receptacle size and colour within tolerance)."""
        if self.env is None or self._key is None or key[0] != self._key[0] or len(key[1]) != len(self._key[1]):
            return False
        for new, old in zip(key[1], self._key[1]):
            if new[:2] != old[:2]:
                return False
            if max(abs(new[2] - old[2]), abs(new[3] - old[3])) > REBUILD_SIZE_M:
                return False
            if max(abs(a - b) for a, b in zip(new[4:], old[4:])) > REBUILD_COLOR:
                return False
        return True

    def _build(self, bricks: list, bins: list) -> None:
        from src.sim.env import SO101Env

        self.close()
        cfg = twin_cfg(self.seed, cam_mode=self.cam_mode, hand_blur=self.hand_blur, table_tilt=self.table_tilt)
        cfg["scene_spec"] = {
            "bricks": [{"kind": b["kind"], "shape": b["shape"], "color": b["color"],
                        "xy": b["pos"][:2].tolist(), "yaw": _yaw(b["quat"])} for b in bricks],
            "bins": [{"kind": b["kind"], "xy": b["pos"][:2].tolist(), "radius": b["radius"], "rim": b["rim"],
                      "color": b["color"]} for b in bins],
        }
        env = SO101Env(
            cfg=cfg,
            dr_profile="full_dr",
            held_out=False,
            wrist_color_mode="rgb",
            cameras=("top", "inspect", "wrist"),
            gripper_model="flex",
        )
        env.reset(seed=self.seed, options={"task": 2})
        paint_real_appearance(env, self.seed)
        m = env.model
        self._brick_adr = [int(m.jnt_qposadr[m.joint(f"brick_{i}_free").id]) for i in range(len(bricks))]
        self._bin_mocap = [int(m.body_mocapid[m.body(f"bin_{i}").id]) for i in range(len(bins))]
        self.env = env
        self._key = self._key_of(bricks, bins)
        self.builds += 1

    def update(self, world) -> bool:
        """Put the World into the scene. True if the model had to be rebuilt (the inventory changed)."""
        bricks, bins = self._inventory(world)
        rebuilt = not self._fits(self._key_of(bricks, bins))
        if rebuilt:
            self._build(bricks, bins)
        m, d = self.env.model, self.env.data
        # Everything not written below (the four pad joints) is at rest; no velocities, nothing is stepped
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0.0
        d.qpos[self.env.qidx] = np.asarray(world.q, dtype=np.float64)
        for adr, b in zip(self._brick_adr, bricks):
            d.qpos[adr:adr + 3] = b["pos"]
            d.qpos[adr + 3:adr + 7] = b["quat"]
        for mid, b in zip(self._bin_mocap, bins):
            d.mocap_pos[mid] = b["pos"]
            d.mocap_quat[mid] = b["quat"]
        mj.mj_forward(m, d)
        return rebuilt

    # --- the policy's inputs ----------------------------------------------------------------------------

    def render(self, world, src_xy=None, dst_xy=None, *, video: bool | None = None) -> dict[str, np.ndarray]:
        """{"top", "side", "hand"} for this World, with the crosshair at src_xy and the circle at dst_xy."""
        self.update(world)
        out = render_aligned_cameras(self.env, bg_mode="cutout", src_xy=src_xy, dst_xy=dst_xy)
        if self.video if video is None else video:
            out = {k: video_roundtrip(v) for k, v in out.items()}
        return out

    def state(self, world) -> np.ndarray:
        """observation.state (6,) float32: the joint angles in RANGE_M100_100 of the training calibration."""
        return m100_from_rad(np.asarray(world.q, dtype=np.float64))

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
        self._key = None
