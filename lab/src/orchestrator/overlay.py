"""Straight-down overhead view of the table with the orchestrator IDs drawn on it.

The view is a separate MuJoCo free camera (like the click-to-pick demo): policy cameras stay calibrated and
untouched. World -> pixel uses the camera MuJoCo actually rendered (``renderer.scene.camera``), so the labels sit on
the objects for any lookat/distance.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.orchestrator.scene import SceneIds, from_env

BRICK_COLOR = (255, 255, 255)
GOAL_COLOR = (40, 220, 255)       # RGB cyan
GRID_COLOR = (255, 210, 60)       # RGB amber


class OverheadView:
    def __init__(self, lookat=(0.235, 0.0, 0.0), distance=0.56, azimuth=0.0):
        import mujoco as mj

        self.camera = mj.MjvCamera()
        self.camera.lookat[:] = lookat
        self.camera.distance = distance
        self.camera.azimuth = azimuth      # 0: image up = world +x (away from the robot), image right = world -y
        self.camera.elevation = -90.0
        self._proj = None

    # ---- rendering ------------------------------------------------------------------------------------------
    def render(self, env) -> np.ndarray:
        r = env.renderer
        r.update_scene(env.data, camera=self.camera)
        cams = r.scene.camera
        self._proj = dict(pos=(np.array(cams[0].pos) + np.array(cams[1].pos)) / 2, forward=np.array(cams[0].forward),
                          up=np.array(cams[0].up), near=float(cams[0].frustum_near), bottom=float(cams[0].frustum_bottom),
                          top=float(cams[0].frustum_top), center=float(cams[0].frustum_center),
                          ortho=bool(cams[0].orthographic), w=r.width, h=r.height)
        return r.render().copy()

    def segmentation(self, env) -> np.ndarray:
        r = env.renderer
        r.update_scene(env.data, camera=self.camera)
        r.enable_segmentation_rendering()
        try:
            return r.render().copy()
        finally:
            r.disable_segmentation_rendering()

    def visible_bodies(self, env, names, min_pixels: int = 20) -> set[str]:
        """Names of bodies with at least ``min_pixels`` pixels in the overhead view."""
        from src.perception.detector import GTDetector

        seg = self.segmentation(env)
        wanted = set(names)
        return {d.source_id for d in GTDetector(env.model).detect(seg)
                if d.source_id in wanted and int(np.count_nonzero(d.mask)) >= min_pixels}

    def project(self, xyz) -> tuple[float, float]:
        """World point -> pixel (u right, v down). Call ``render`` first."""
        p = self._proj
        if p is None:
            raise RuntimeError("render() the overhead view before projecting")
        right = np.cross(p["forward"], p["up"])
        d = np.asarray(xyz, float) - p["pos"]
        z = float(d @ p["forward"])
        scale = 1.0 if p["ortho"] else p["near"] / max(z, 1e-6)
        x, y = float(d @ right) * scale, float(d @ p["up"]) * scale
        half_h = (p["top"] - p["bottom"]) / 2
        half_w = half_h * p["w"] / p["h"]
        u = (x - p["center"] + half_w) / (2 * half_w) * p["w"]
        v = (p["top"] - y) / (p["top"] - p["bottom"]) * p["h"]
        return u, v

    def meters_to_px(self, xyz, meters: float) -> float:
        a = np.array(self.project(xyz))
        b = np.array(self.project(np.asarray(xyz, float) + [meters, 0, 0]))
        return float(np.linalg.norm(b - a))

    # ---- annotated frame for Gemma / the operator -----------------------------------------------------------
    def annotate(self, rgb: np.ndarray, ids: SceneIds, *, grid=True, highlight: dict[str, tuple] | None = None) -> np.ndarray:
        """Draw quadrants, goal IDs and brick IDs. ``highlight`` maps IDs to an RGB colour (e.g. chosen targets)."""
        img = rgb.copy()
        highlight = highlight or {}
        if grid:
            # Light touch (owner: keep the image uncluttered): thin translucent cell borders, one small ID per cell.
            lines = img.copy()
            for q in ids.quadrants:
                corners = [self.project([x, y, 0.0]) for x, y in ((q.x_range[0], q.y_range[0]), (q.x_range[0], q.y_range[1]),
                                                                   (q.x_range[1], q.y_range[1]), (q.x_range[1], q.y_range[0]))]
                pts = np.round(corners).astype(np.int32)
                if q.id in highlight:
                    fill = img.copy()
                    cv2.fillPoly(fill, [pts], highlight[q.id])
                    img = cv2.addWeighted(fill, 0.3, img, 0.7, 0)
                    lines = cv2.addWeighted(fill, 0.3, lines, 0.7, 0)
                cv2.polylines(lines, [pts], True, highlight.get(q.id, GRID_COLOR), 1, cv2.LINE_AA)
                u = min(c[0] for c in corners) + 4
                v = min(c[1] for c in corners) + 14
                _label(lines, q.id, (int(u), int(v)), highlight.get(q.id, GRID_COLOR), scale=0.45, box=False)
            img = cv2.addWeighted(lines, 0.7, img, 0.3, 0)
        for g in ids.goals:
            c = np.round(self.project(g.xyz)).astype(int)
            radius = max(8, int(self.meters_to_px(g.xyz, g.radius)))
            color = highlight.get(g.id, GOAL_COLOR)
            if g.kind == "circle":
                for a in range(0, 360, 30):   # dashed: no receptacle, only the drop marker
                    cv2.ellipse(img, tuple(c), (radius, radius), 0, a, a + 15, color, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, tuple(c), radius, color, 2, cv2.LINE_AA)
            _label(img, g.id, (c[0] - 9, c[1] - radius - 4), color, scale=0.45)
        for b in ids.bricks:
            c = np.round(self.project(b.xyz)).astype(int)
            color = highlight.get(b.id, BRICK_COLOR if b.pickable else (150, 150, 150))
            # Beside the brick, not on it: Gemma has to see the brick's colour and shape.
            _label(img, b.id, (c[0] + 13, c[1] - 9), color, scale=0.42)
        return img

    def annotate_layout(self, rgb: np.ndarray, ids: SceneIds) -> np.ndarray:
        """Preview of ``ids.layout``: brick/goal labels (no grid), a ghost outline in the assigned brick's colour at
        every place with its P# label, empty places as small grey rings, faint lines from each brick to its place."""
        from src.orchestrator.layout import DEFAULT_FOOTPRINT, FOOTPRINT, _rect
        from src.sim.brick_colors import COLORS

        img = self.annotate(rgb, ids, grid=False)
        layout = ids.layout
        if layout is None:
            return img
        faint = img.copy()
        for p in layout.places:
            if p.brick:
                cv2.line(faint, tuple(np.round(self.project(ids.get(p.brick).xyz)).astype(int)),
                         tuple(np.round(self.project(p.xyz)).astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
        img = cv2.addWeighted(faint, 0.4, img, 0.6, 0)
        for p in layout.places:
            c = np.round(self.project(p.xyz)).astype(int)
            brick = ids.get(p.brick) if p.brick else None
            if brick is None:
                cv2.circle(img, tuple(c), 6, (170, 170, 170), 1, cv2.LINE_AA)
                _label(img, p.id, (c[0] + 8, c[1] + 4), (170, 170, 170), scale=0.38)
                continue
            color = tuple(int(255 * v) for v in COLORS.get(brick.color, (0.9, 0.9, 0.9)))
            corners = _rect(p.xyz[:2], p.yaw, *FOOTPRINT.get(brick.kind, DEFAULT_FOOTPRINT))
            pts = np.round([self.project([x, y, 0.0]) for x, y in corners]).astype(np.int32)
            cv2.polylines(img, [pts], True, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
            r = int(np.abs(pts - c).max())
            _label(img, p.id, (c[0] + r + 3, c[1] + 4), color, scale=0.38)
        return img

    def snapshot(self, env, grid_cfg=None, *, highlight=None):
        """Render, build IDs (visibility from the overhead view) and annotate: (ids, raw_rgb, annotated_rgb)."""
        rgb = self.render(env)
        visible = self.visible_bodies(env, [b.name for b in env.rnd.bricks])
        ids = from_env(env, grid_cfg, visible=visible)
        return ids, rgb, self.annotate(rgb, ids, highlight=highlight)


def _label(img, text, org, color, *, scale=0.5, box=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, scale, 1)
    x = int(np.clip(org[0], 0, img.shape[1] - w - 2))
    y = int(np.clip(org[1], h + 2, img.shape[0] - base - 1))
    if box:
        cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)
