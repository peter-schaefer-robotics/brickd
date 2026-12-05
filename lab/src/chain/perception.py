"""The chain's live world: bricks and plates from the top camera, in robot-base metres, with stable ids.

    geom  = TopGeometry.from_rig()                    # or .from_prep("configs/real_v3/calib.json") = the training geometry
    world = TopPerception(geom, BrickDetector()).update(raw_top_rgb, t)      # the twin's message v1 + "ext"
    ids   = scene_from_world(world)                    # B#/G#/Q## for the planner
    image = perception.planner_image(raw_top_rgb, ids) # what Gemma sees: height-aware orthophoto with the IDs

Detector: the YOLO11n-seg fine-tuned on real top frames (HF IntelHack/so101-brick-seg-real; classes
brick:{green,red,orange,blue,cyan}, plate:{green,pink,blue,yellow}). Measured on this laptop's CPU on a 1280x720
frame of NoDepth_1705: 38 ms. Positions follow docs/TOPDOWN_CONVENTION.md: a brick's blob centroid is deprojected at
half its body height (`BLOB_PLANE_Z`), which is also where the training crosshair sits (`marker_from_raw_blob`).

Tracking is deliberately simple: same class and colour, nearest within 6 cm; a brick that is not seen (arm in the way,
or in the gripper) keeps its id and last position for `keep_s` seconds. `hold(track_id, xy)` pins the held brick to
the gripper.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.sim.real_align import (BLOB_PLANE_Z, TOP_CAMERA_PATH, TOPDOWN_SIZE, camera_from_blob_homography,
                                load_top_camera, topdown_H_raw, world_to_topdown_pixel)

PYLIB = Path.home() / ".cache/so101-yoloe/pylib"
WEIGHTS = Path(os.environ.get("SO101_BRICK_SEG") or Path.home() / ".cache/so101-yoloe/brick-seg-real/best.pt")
PITCH = 0.0159                          # DUPLO stud pitch
PLATE_Z = 0.006                         # plate floor above the table
PLATE_RIM_Z = 0.028                     # KALAS rim: a plate's outline in the image is its rim
PLATE_ROLES = {"green": "good", "pink": "reject", "blue": "structural", "yellow": "extra"}   # owner can change
KINDS = {"brick_1x2": (2, 1), "brick_2x2": (2, 2), "brick_2x3": (3, 2), "brick_2x4": (4, 2)}


class TopGeometry:
    """Raw top image <-> table. Holds the camera and the raw -> canonical 480x480 top-down homography (z=0)."""

    def __init__(self, cam, H_raw_to_topdown, source: str):
        self.cam, self.H, self.source = cam, np.asarray(H_raw_to_topdown, float), source

    @classmethod
    def from_rig(cls, path: Path = TOP_CAMERA_PATH) -> "TopGeometry":
        cam = load_top_camera(path)
        return cls(cam, topdown_H_raw(cam, 0.0), f"rig camera {Path(path).name}")

    @classmethod
    def from_prep(cls, calib_json: Path) -> "TopGeometry":
        """The geometry a training set was built with (scripts/prep_real_session.py -> calib.json)."""
        c = json.loads(Path(calib_json).read_text())
        if "H_world_to_raw_blobplane" not in c:
            raise ValueError(f"{calib_json} predates the z=0 convention (no H_world_to_raw_blobplane); rerun the prep")
        cam = camera_from_blob_homography(np.asarray(c["H_world_to_raw_blobplane"], float), tuple(c["raw_size"]))
        return cls(cam, c["H_raw_to_topdown"], f"training prep {Path(calib_json).parent.name}/calib.json")

    def warp(self, raw_rgb: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(raw_rgb, self.H, (TOPDOWN_SIZE, TOPDOWN_SIZE))

    def world(self, uv_raw, z: float = BLOB_PLANE_Z) -> np.ndarray:
        return self.cam.deproject(np.asarray(uv_raw, float)[None], z)[0]

    @staticmethod
    def pixel(xy) -> tuple[int, int]:
        return world_to_topdown_pixel(np.asarray(xy, float)[:2])


class BrickDetector:
    def __init__(self, weights: Path = WEIGHTS, device: str = "cpu", conf: float = 0.3):
        if PYLIB.is_dir() and str(PYLIB) not in sys.path:
            sys.path.append(str(PYLIB))
        from ultralytics import YOLO

        ov = Path(weights).with_name("best_openvino_model")
        self.model = YOLO(str(ov if device.lower() in ("npu", "ov-cpu", "gpu") and ov.is_dir() else weights), task="segment")
        self.device = {"npu": "intel:npu", "gpu": "intel:gpu", "ov-cpu": "intel:cpu"}.get(device.lower(), device)
        self.conf, self.last_ms = conf, None

    def __call__(self, rgb: np.ndarray) -> list[dict]:
        t0 = time.perf_counter()
        r = self.model.predict(rgb[:, :, ::-1], conf=self.conf, imgsz=640, agnostic_nms=True, device=self.device,
                               verbose=False, retina_masks=True)[0]
        self.last_ms = round((time.perf_counter() - t0) * 1000, 1)
        out = []
        if r.masks is None:
            return out
        for c, cf, mk in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.masks.data.cpu().numpy() > 0.5):
            if mk.sum() < 30:
                continue
            kind, _, colour = self.model.names[int(c)].partition(":")
            ys, xs = np.nonzero(mk)
            if any(o["kind"] == kind and o["color"] == colour and
                   (o["mask"] & mk).sum() > 0.3 * min(o["mask"].sum(), mk.sum()) for o in out):
                continue      # the same brick found twice (halves of a 2x4, a top face and a whole brick)
            out.append({"kind": kind, "color": colour, "conf": float(cf), "uv": [float(xs.mean()), float(ys.mean())],
                        "area_px": int(mk.sum()), "mask": mk})
        return out


def plate_fit(mask: np.ndarray, cam, z: float = PLATE_RIM_Z, res: float = 0.002):
    """Plate mask -> (centre xy, radius) of its rim. The mask is warped through the rim plane onto a metric grid and the
    outline is fitted with a circle (least squares on the boundary points nearest to the camera, where no outer wall
    shows). A raw-mask centroid is pulled toward the walls and floor it also covers."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    corners = cam.deproject(np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]], float), z)
    (x0, y0), (x1, y1) = corners.min(0) - 0.02, corners.max(0) + 0.02
    w, h = int((x1 - x0) / res) + 1, int((y1 - y0) / res) + 1
    if w * h > 600 * 600:
        return None
    A = np.array([[res, 0, x0], [0, res, y0], [0, 0, 1.0]])
    M = cv2.warpPerspective(mask.astype(np.uint8), cam.H_plane_to_img(z) @ A, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    pts = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) * res + [x0, y0]
    c0 = pts.mean(0)
    to_cam = cam.C[:2] - c0
    near = pts[(pts - c0) @ to_cam >= 0]            # the half of the outline facing the camera: the rim edge itself
    P = near if len(near) >= 20 else pts
    Am = np.c_[2 * P, np.ones(len(P))]              # circle fit: x^2 + y^2 = 2ax + 2by + c
    sol, *_ = np.linalg.lstsq(Am, (P ** 2).sum(1), rcond=None)
    ctr = sol[:2]
    r = float(np.sqrt(max(sol[2] + ctr @ ctr, 1e-6)))
    if not 0.03 < r < 0.2:
        return None
    return ctr, r


def brick_kind(mask: np.ndarray, cam) -> tuple[str, float]:
    """Footprint from the mask -> the closest DUPLO box kind and the long side's yaw (rad). 'brick' when unsure."""
    from src.perception.brick_tex3d import fit_top_face
    try:
        box = fit_top_face(mask, cam)
    except Exception:
        box = None
    if box is None:
        return "brick", 0.0
    studs = (box.L / PITCH, box.W / PITCH)
    kind, err = min(((k, abs(studs[0] - a) + abs(studs[1] - b)) for k, (a, b) in KINDS.items()), key=lambda x: x[1])
    return (kind if err < 0.9 else "brick"), float(box.yaw)


class TopPerception:
    def __init__(self, geom: TopGeometry, detector, *, gate_m: float = 0.06, keep_s: float = 20.0, roles=None,
                 confirm_hits: int = 3):
        self.geom, self.detector = geom, detector
        self.gate, self.keep_s, self.confirm_hits = gate_m, keep_s, confirm_hits
        self.roles = dict(PLATE_ROLES, **(roles or {}))
        self.tracks: list[dict] = []
        self.next_id = 1
        self.held_id: int | None = None
        self.last_dets: list[dict] = []
        self.view = PlannerView()

    def planner_image(self, raw_rgb: np.ndarray, ids, highlight: dict | None = None) -> np.ndarray:
        """Height-aware orthophoto of this frame (uses the detections of the latest `update`) with the IDs drawn."""
        cam = self.geom.cam
        shown = {}
        for g in ids.goals:            # the rim circle (true centre, z=28 mm) as it appears in the z=0 picture
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            rim = np.c_[g.xyz[0] + g.radius * np.cos(a), g.xyz[1] + g.radius * np.sin(a), np.full(48, PLATE_RIM_Z)]
            shown[g.id] = [self.view.px(p) for p in cam.deproject(cam.project(rim), 0.0)]
        # labels where the bricks APPEAR in the z=0 picture (their blob centroid deprojected at z=0); the IDs' xyz stay
        # the true positions used for the crosshair
        seen = {f"brick_{t['id']}": t["view_xy"] for t in self.tracks if t["kind"] == "brick" and "view_xy" in t}
        at = {b.id: seen[b.source_id] for b in ids.bricks if b.source_id in seen}
        return draw_ids(self.view.render(raw_rgb, self.geom.cam, self.last_dets), ids, highlight, self.view.px, shown=shown,
                        brick_at=at)

    def hold(self, track_id: int | None, xy=None):
        """The rig says which brick is in the gripper (None = nothing); its position follows the gripper. On release
        the next same-coloured brick seen near the release point takes the held brick's id (identity by construction)."""
        if track_id is None and self.held_id is not None:
            tr = next((x for x in self.tracks if x["id"] == self.held_id), None)
            if tr is not None:
                self._released = (tr, time.monotonic())
        self.held_id = track_id
        if track_id is not None and xy is not None:
            for t in self.tracks:
                if t["id"] == track_id:
                    t["xy"] = [float(xy[0]), float(xy[1])]

    def update(self, raw_rgb: np.ndarray, t: float, joints: dict | None = None, ext: dict | None = None) -> dict:
        dets = self.detector(raw_rgb)
        self.last_dets = dets
        for d in dets:
            d["xy"] = self.geom.world(d["uv"], BLOB_PLANE_Z if d["kind"] == "brick" else PLATE_RIM_Z).tolist()
            if d["kind"] == "plate" and d.get("mask") is not None:
                fit = plate_fit(d["mask"], self.geom.cam)
                if fit is not None:
                    d["xy"], d["radius"] = [float(fit[0][0]), float(fit[0][1])], fit[1]
            d["view_xy"] = self.geom.world(d["uv"], 0.0).tolist()       # where it appears in a z=0 view
        free = list(range(len(dets)))
        first = not self.tracks
        rel = getattr(self, "_released", None)
        if rel is not None and time.monotonic() - rel[1] < 8.0:       # the released brick, where it landed
            tr = rel[0]
            cand = [(float(np.hypot(*(np.array(dets[i]["xy"]) - tr["xy"]))), i) for i in free
                    if dets[i]["kind"] == "brick" and dets[i]["color"] == tr["color"]]
            cand = [c for c in cand if c[0] < 0.10]
            if cand:
                _, i = min(cand)
                free.remove(i)
                self._assign(tr, dets[i], t)
                self._released = None
        for tr in sorted(self.tracks, key=lambda x: -x["seen"]):
            cand = [(float(np.hypot(*(np.array(dets[i]["xy"]) - tr["xy"]))), i) for i in free
                    if dets[i]["kind"] == tr["kind"] and dets[i]["color"] == tr["color"]]
            cand = [c for c in cand if c[0] < (self.gate if tr["kind"] == "brick" else 0.12)]
            if cand and tr["id"] != self.held_id and tr["seen"] != t:
                _, i = min(cand)
                free.remove(i)
                self._assign(tr, dets[i], t)
        for i in free:
            d = dets[i]
            if d["kind"] == "brick" and self.held_id is not None:
                continue      # a new brick-coloured blob while something is held is the held brick itself
            tr = {"id": self.next_id, "kind": d["kind"], "color": d["color"], "first": t, "shape": "brick", "yaw": 0.0,
                  "hits": self.confirm_hits if first else 0}     # the scene at rest is trusted at once
            self.next_id += 1
            self._assign(tr, d, t)
            self.tracks.append(tr)
        # unconfirmed tracks (seen fewer than confirm_hits times: arm parts, a held brick, glare) expire after 1 s
        self.tracks = [tr for tr in self.tracks if tr["id"] == self.held_id or
                       t - tr["seen"] <= (self.keep_s if tr["hits"] >= self.confirm_hits else 1.0)]
        return self.world(t, joints, ext)

    def _assign(self, tr, d, t):
        tr.update(xy=[float(d["xy"][0]), float(d["xy"][1])], seen=t, conf=d["conf"], uv=d["uv"], view_xy=d["view_xy"],
                  hits=tr.get("hits", 0) + 1)
        if d["kind"] == "brick":
            if tr.get("shape", "brick") == "brick" or d["conf"] > tr.get("shape_conf", 0):
                shape, yaw = brick_kind(d["mask"], self.geom.cam)
                if shape != "brick":
                    tr.update(shape=shape, yaw=yaw, shape_conf=d["conf"])
        elif d.get("radius"):       # from the rim circle fit, smoothed
            tr["radius"] = float(d["radius"]) if "radius" not in tr else 0.7 * tr["radius"] + 0.3 * float(d["radius"])
        else:                       # fallback: radius from the mask area at the rim plane
            a, b = (self.geom.world([d["uv"][0] + k, d["uv"][1]], PLATE_RIM_Z) for k in (-5, 5))
            tr["radius"] = float(np.sqrt(d["area_px"] / np.pi) * np.hypot(*(a - b)) / 10.0)

    def world(self, t: float, joints: dict | None = None, ext: dict | None = None) -> dict:
        bricks, bins = [], []
        for tr in self.tracks:
            if tr["hits"] < self.confirm_hits and tr["id"] != self.held_id:
                continue
            age = round(t - tr["seen"], 2)
            if tr["kind"] == "brick":
                c, s = np.cos(tr["yaw"] / 2), np.sin(tr["yaw"] / 2)
                bricks.append({"id": tr["id"], "name": f"brick_{tr['id']}", "kind": tr["shape"], "color_name": tr["color"],
                               "pos": [round(tr["xy"][0], 4), round(tr["xy"][1], 4), BLOB_PLANE_Z],
                               "quat": [round(c, 4), 0.0, 0.0, round(s, 4)], "held": tr["id"] == self.held_id,
                               "yaw_rad": round(tr["yaw"], 4) if tr["shape"] != "brick" else None,
                               "confidence": round(tr["conf"], 2), "age_s": age})
            else:
                bins.append({"id": tr["id"], "name": f"bin_{self.roles.get(tr['color'], tr['color'])}", "kind": "plate",
                             "color_name": tr["color"], "pos": [round(tr["xy"][0], 4), round(tr["xy"][1], 4), 0.0],
                             "radius": round(tr.get("radius", 0.095), 3), "role": self.roles.get(tr["color"], ""), "age_s": age,
                             "view_xy": [round(v, 4) for v in tr["view_xy"]]})
        return {"type": "world", "v": 1, "source": f"top camera + brick detector ({self.geom.source})", "t": round(t, 3),
                "unit": "rad", "joints": joints or {}, "bricks": bricks, "bins": bins, "unknowns": [], "table_z": 0.0,
                "ext": {"detector_ms": getattr(self.detector, "last_ms", None), **(ext or {})}}


def scene_from_world(world: dict, grid=None):
    """The twin's world message -> the planner's IDs (the `from_world` the orchestrator lacked). Bricks that sit on a
    plate get in_goal; a held brick is not pickable."""
    from src.orchestrator.scene import from_graph

    bins, colors = {}, {}
    for b in world.get("bins", []):
        name = b.get("name") or f"bin_{b['id']}"
        while name in bins:
            name += "_"
        bins[name] = {"pos_3d": b["pos"], "kind": b.get("kind", "plate"), "radius": b.get("radius", 0.095)}
        colors[name] = b.get("color_name", "")
    nodes = {}
    for b in world.get("bricks", []):
        key = b.get("name") or f"brick_{b['id']}"
        xy = np.asarray(b["pos"][:2], float)
        on = any(np.hypot(*(xy - np.asarray(v["pos_3d"][:2], float))) < v["radius"] for v in bins.values())
        nodes[key] = {"pos_3d": b["pos"], "label": b.get("kind", "brick"), "color": b.get("color_name", ""),
                      "source_id": key, "in_bin": on, "missed": bool(b.get("held"))}
        colors[key] = b.get("color_name", "")
    return from_graph({"bins": bins, "nodes": nodes, "edges": []}, grid, colors)


ORTHO_X, ORTHO_Y = (0.02, 0.50), (-0.36, 0.36)      # the planner picture's table window (m), as scripts/brick_deproject_vis.py


class PlannerView:
    """The planner's picture of the real table: a height-aware orthophoto (owner 2026-12-05: "use the better height
    aware top projection for the Gemma images"). The table is warped at z=0; every brick's own pixels are warped
    through its top-face plane (DUPLO height, plus the plate floor when it sits on a plate) and pasted onto its fitted
    footprint, and its z=0 smear is filled with table colour, so bricks sit where they really are and do not lean.
    Robot at the bottom, image-left = the robot's left: the orientation the quadrant names are written for.
    Method and window: scripts/brick_deproject_vis.py (session "3D Texture Deprojection and Tracking")."""

    def __init__(self, px_per_mm: float = 1.0):
        self.s = 1.0 / (1000.0 * px_per_mm)
        self.size = (int(round((ORTHO_Y[1] - ORTHO_Y[0]) / self.s)), int(round((ORTHO_X[1] - ORTHO_X[0]) / self.s)))   # (w, h)

    def px(self, xy) -> tuple[int, int]:
        return int(round((ORTHO_Y[1] - xy[1]) / self.s)), int(round((ORTHO_X[1] - xy[0]) / self.s))

    def _H(self, cam, z: float) -> np.ndarray:
        A = np.array([[0, -self.s, ORTHO_X[1]], [-self.s, 0, ORTHO_Y[1]], [0, 0, 1.0]])      # ortho px -> world xy
        return cam.H_plane_to_img(z) @ A

    def _warp(self, img, cam, z, nearest=False):
        return cv2.warpPerspective(img, self._H(cam, z), self.size,
                                   flags=(cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP)

    def render(self, raw_rgb: np.ndarray, cam, dets: list[dict], height_aware: bool = False) -> np.ndarray:
        """height_aware=False (owner 2026-12-05 20:05: "use the depth ignoring one again"): the plain table-plane warp."""
        from src.perception.brick_tex3d import DUPLO_H, fit_top_face

        naive = self._warp(raw_rgb, cam, 0.0)
        if not height_aware:
            return naive
        out = naive.copy()
        plates = [d["mask"] for d in dets if d["kind"] == "plate"]
        plate_u = np.any(np.stack(plates), 0) if plates else None
        for d in dets:
            if d["kind"] != "brick":
                continue
            mk = d["mask"]
            h = DUPLO_H + (PLATE_Z if plate_u is not None and plate_u[mk].mean() > 0.5 else 0.0)
            try:
                box = fit_top_face(mk, cam, h=h)
            except Exception:
                box = None
            if box is None or box.L > 0.1:
                continue
            m8 = mk.astype(np.uint8)
            smear = self._warp(m8, cam, 0.0, nearest=True).astype(bool)
            ring = cv2.dilate(smear.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~smear
            out[smear] = np.median(naive[ring], 0) if ring.any() else (200, 200, 200)
            top = np.zeros(self.size[::-1], np.uint8)
            cv2.fillConvexPoly(top, np.array([self.px(c[:2]) for c in box.corners()], np.int32), 1)
            sel = self._warp(m8, cam, h, nearest=True).astype(bool) & top.astype(bool)
            out[sel] = self._warp(raw_rgb, cam, h)[sel]
        return out


def planner_px(xy) -> tuple[int, int]:
    """World xy -> pixel in the canonical top-down view turned a quarter clockwise (robot at the bottom)."""
    u, v = world_to_topdown_pixel(np.asarray(xy, float)[:2])
    return TOPDOWN_SIZE - 1 - v, u


def draw_ids(img_rgb: np.ndarray, ids, highlight: dict | None = None, px=None, mm_per_px: float = 1.0,
             shown: dict | None = None, brick_at: dict | None = None) -> np.ndarray:
    """Quadrant grid, goal and brick labels on a top view with the robot at the bottom. `px` maps world xy to a
    pixel of `img_rgb` (default: `PlannerView().px`). `shown`: goal id -> xy where the plate appears in the picture
    (its rim leans in a z=0 view); the circle is drawn there, the drop point itself stays the true centre."""
    img, hl = img_rgb.copy(), highlight or {}
    px = px or PlannerView().px

    def label(text, at, color):
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x = int(np.clip(at[0], 1, img.shape[1] - w - 3))
        y = int(np.clip(at[1], h + 3, img.shape[0] - base - 2))
        cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    for q in ids.quadrants:
        a, b = px((q.x_range[1], q.y_range[1])), px((q.x_range[0], q.y_range[0]))     # top-left, bottom-right
        cv2.rectangle(img, a, b, (235, 200, 60), 1)
        cv2.putText(img, q.id, (a[0] + 4, a[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, q.id, (a[0] + 4, a[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 200, 60), 1, cv2.LINE_AA)
    for g in ids.goals:
        col = hl.get(g.id, (70, 220, 255))
        poly = (shown or {}).get(g.id)
        if poly:
            pts = np.array(poly, np.int32)
            cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)
            u, v = (int(x) for x in pts.mean(0))
        else:
            u, v = px(g.xyz)
            cv2.circle(img, (u, v), max(8, int(g.radius * 1000 / mm_per_px * 0.9)), col, 2, cv2.LINE_AA)
        cv2.drawMarker(img, px(g.xyz), col, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)      # the true drop point
        label(g.id, (u - 8, v + 5), col)
    for b in ids.bricks:
        u, v = px((brick_at or {}).get(b.id, b.xyz))
        col = hl.get(b.id, (255, 255, 255))
        cv2.circle(img, (u, v), 3, col, -1)
        label(b.id, (u + 6, v - 6), col)
    return img
