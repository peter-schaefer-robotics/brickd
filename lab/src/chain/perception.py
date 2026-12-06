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

from src.common import ROOT
from src.sim.real_align import (BLOB_PLANE_Z, TOP_CAMERA_PATH, TOPDOWN_SIZE, camera_from_blob_homography,
                                load_top_camera, topdown_H_raw, world_to_topdown_pixel)

PYLIB = Path.home() / ".cache/so101-yoloe/pylib"
WEIGHTS = Path(os.environ.get("SO101_BRICK_SEG") or Path.home() / ".cache/so101-yoloe/brick-seg-real/best.pt")
PITCH = 0.0159                          # DUPLO stud pitch
PLATE_Z = 0.006                         # plate floor above the table
PLATE_RIM_Z = 0.028                     # KALAS rim: a plate's outline in the image is its rim
PLATE_ROLES = {"green": "good", "pink": "reject", "blue": "structural", "yellow": "extra"}   # owner can change
KINDS = {"brick_1x2": (2, 1), "brick_2x2": (2, 2), "brick_2x3": (3, 2), "brick_2x4": (4, 2)}


CAM3D_PATH = ROOT / "configs/calibration/top_camera_3d_2026-12-05.json"


def view_shift(ref_bgr, live_bgr, min_inliers: int = 40):
    """Homography live pixel -> reference pixel from features of the static scene (ArUco sheet, tape, table edges;
    moved bricks, plates and the arm drop out in RANSAC). Same method as ik_teacher_lib.view_shift (the sort demo's
    map). -> (H or None, median shift px, inliers)."""
    orb = cv2.ORB_create(5000)
    g1, g2 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (ref_bgr, live_bgr))
    mask = np.full(g1.shape, 255, np.uint8)
    mask[:420, 860:] = 0                                  # the parked arm
    k1, d1 = orb.detectAndCompute(g1, mask)
    k2, d2 = orb.detectAndCompute(g2, mask)
    if d1 is None or d2 is None:
        return None, None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(m) < min_inliers:
        return None, None, len(m)
    p1 = np.float32([k1[x.queryIdx].pt for x in m])
    p2 = np.float32([k2[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(p2, p1, cv2.RANSAC, 2.0)
    if H is None or inl.sum() < min_inliers:
        return None, None, int(0 if inl is None else inl.sum())
    inl = inl.ravel().astype(bool)
    moved = np.linalg.norm(cv2.perspectiveTransform(p2[inl].reshape(-1, 1, 2), H).reshape(-1, 2) - p2[inl], axis=1)
    return H, float(np.median(moved)), int(inl.sum())


def _warp_pts(uv, H) -> np.ndarray:
    uv = np.asarray(uv, float).reshape(-1, 2)
    return cv2.perspectiveTransform(uv.reshape(-1, 1, 2), np.asarray(H, float)).reshape(-1, 2)


class DriftCamera:
    """A camera calibrated in the reference view, used on live frames of a camera that has drifted: live pixels go
    through the drift homography (live -> reference) before backprojection, projected points come back through its
    inverse. Images are never warped (owner 2026-12-06: detect and track on the raw frames, backproject when needed)."""

    def __init__(self, base, drift):
        self.base, self.D, self.Dinv = base, np.asarray(drift, float), np.linalg.inv(np.asarray(drift, float))
        self.K, self.R, self.t, self.size = base.K, base.R, base.t, base.size

    @property
    def C(self):
        return self.base.C

    def deproject(self, uv, z: float = 0.0):
        return self.base.deproject(_warp_pts(uv, self.D), z)

    def project(self, X):
        return _warp_pts(self.base.project(X), self.Dinv)

    def H_plane_to_img(self, z: float):
        return self.Dinv @ self.base.H_plane_to_img(z)


class TopGeometry:
    """Raw top image <-> table. Holds the camera and the raw -> canonical 480x480 top-down homography (z=0).

    Recalibrated 2026-12-06:
    - drift: the top camera moves (13.5 px ~ 13 mm between 17:47 and 00:13). align() warps a live frame into the
      reference view the map was fitted on (configs/calibration/top_ref_2026-12-05_nodepth.jpg), re-measured every
      `drift_every` s; all geometry then runs in that view.
    - 3D: `cam` stays the training-convention camera (markers of the policy views must match training);
      `cam3d` is the physical camera (factory D415 intrinsics, pose fitted to the depth-measured table: 605 mm,
      34.1 deg, 4 mm against the map). Off-plane geometry (plate rims, brick top faces, parallax) uses cam3d;
      world(uv, z) = the map's point on the blob plane + cam3d's parallax from that plane to z."""

    def __init__(self, cam, H_raw_to_topdown, source: str, cam3d=None, ref_bgr=None, drift_every: float = 3.0,
                 max_shift: float = 40.0):
        self._cam, self.H, self.source = cam, np.asarray(H_raw_to_topdown, float), source
        self._cam3d = cam3d if cam3d is not None else cam
        self.ref = ref_bgr
        self.drift = np.eye(3)
        self.H_base = np.eye(3)        # rebased reference (top_rebase_*.json): new reference view -> the calibrated one
        self.drift_px, self.drift_inliers, self.drift_t = 0.0, 0, 0.0
        self.drift_every, self.max_shift = drift_every, max_shift
        self.drift_error = ""

    def load_3d(self, path: Path = CAM3D_PATH) -> "TopGeometry":
        """The physical camera and the drift reference from the recalibration file (if present)."""
        from src.perception.brick_tex3d import PlaneCamera
        if Path(path).is_file():
            c = json.loads(Path(path).read_text())
            self._cam3d = PlaneCamera.from_json(path)
            ref = ROOT / c.get("reference_image", "")
            if ref.is_file():
                self.ref = cv2.imread(str(ref))
            self.source += f" + 3D camera {Path(path).name}"
        # The camera was knocked further than the drift check allows (2026-12-06 ~08:40: 75 px): the newest
        # top_rebase_*.json gives a new reference picture and the measured homography from it to the calibrated
        # reference; the drift is then H_base @ (live -> new reference), so every calibration above stays valid.
        for rb in sorted((ROOT / "configs/calibration").glob("top_rebase_*.json"))[-1:]:
            r = json.loads(rb.read_text())
            img = cv2.imread(str(ROOT / r["reference_image"]))
            if img is not None:
                self.ref, self.H_base = img, np.asarray(r["H_new_to_base"], float)
                self.drift = self.H_base.copy()
                self.source += f" + rebased {rb.name}"
        return self

    @property
    def cam(self):
        """The training-convention camera, on live frames (drift applied to coordinates)."""
        return self._cam if np.allclose(self.drift, np.eye(3)) else DriftCamera(self._cam, self.drift)

    @property
    def cam3d(self):
        """The physical camera, on live frames (drift applied to coordinates)."""
        return self._cam3d if np.allclose(self.drift, np.eye(3)) else DriftCamera(self._cam3d, self.drift)

    def align(self, raw_rgb: np.ndarray, force: bool = False) -> np.ndarray:
        """Measure the camera's drift on this live frame (at most every drift_every s; a failed measurement keeps the
        last one and says so in drift_error) and return the frame UNCHANGED: geometry applies the drift to
        coordinates (cam, cam3d, world, warp), the image is never resampled."""
        if self.ref is None or raw_rgb is None:
            return raw_rgb
        now = time.monotonic()
        if force or now - self.drift_t > self.drift_every:
            self.drift_t = now
            H, moved, inl = view_shift(self.ref, cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR))
            if H is None or moved is None or moved > self.max_shift:
                self.drift_error = f"top view does not match the reference (shift {moved} px, {inl} features): last drift kept"
            else:
                self.drift, self.drift_px, self.drift_inliers, self.drift_error = self.H_base @ H, moved, inl, ""
        return raw_rgb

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
        """The canonical top-down view (only the policies trained on it need this; s4 sees the hand camera only)."""
        return cv2.warpPerspective(raw_rgb, self.H @ self.drift, (TOPDOWN_SIZE, TOPDOWN_SIZE))

    def world(self, uv_raw, z: float = BLOB_PLANE_Z) -> np.ndarray:
        """xy of the point at height z seen at an (aligned) pixel: the map on the blob plane, cam3d's parallax to z."""
        uv = np.asarray(uv_raw, float)[None]
        xy = self.cam.deproject(uv, BLOB_PLANE_Z)[0]
        if abs(z - BLOB_PLANE_Z) > 1e-6 and self._cam3d is not self._cam:
            xy = xy + self.cam3d.deproject(uv, z)[0] - self.cam3d.deproject(uv, BLOB_PLANE_Z)[0]
        elif abs(z - BLOB_PLANE_Z) > 1e-6:
            xy = self.cam.deproject(uv, z)[0]
        return xy

    @staticmethod
    def pixel(xy) -> tuple[int, int]:
        return world_to_topdown_pixel(np.asarray(xy, float)[:2])


def ov_devices() -> list[str]:
    try:
        import openvino
        return list(openvino.Core().available_devices)
    except Exception:
        return []


def best_device(kind: str) -> str:
    """Measured on the Core Ultra X9 388H (so101-lab/docs/bench/2026-12-06_0057): the detector on the NPU (2.1 ms, and
    4.6 ms while s4 holds the iGPU, against 62 ms when it shares the iGPU); PatchCore on the iGPU (3.1 ms; the arm stands
    still while inspecting, so the policy is idle); the mark classifier on the NPU. Without those devices: CPU."""
    devs = ov_devices()
    want = {"detector": "NPU", "patchcore": "GPU", "classifier": "NPU"}[kind]
    if any(d.startswith(want) for d in devs):
        return want
    return "CPU"


class BrickDetector:
    def __init__(self, weights: Path = WEIGHTS, device: str = "cpu", conf: float = 0.3):
        if PYLIB.is_dir() and str(PYLIB) not in sys.path:
            sys.path.append(str(PYLIB))
        from ultralytics import YOLO

        ov = Path(weights).with_name("best_openvino_model")
        if device.lower() == "auto":
            device = best_device("detector").lower() if ov.is_dir() else "cpu"
        self.model = YOLO(str(ov if device.lower() in ("npu", "ov-cpu", "gpu") and ov.is_dir() else weights), task="segment")
        self.device = {"npu": "intel:npu", "gpu": "intel:gpu", "ov-cpu": "intel:cpu"}.get(device.lower(), device)
        self.conf, self.last_ms = conf, None

    def __call__(self, rgb: np.ndarray) -> list[dict]:
        t0 = time.perf_counter()
        r = self.model.predict(rgb[:, :, ::-1], conf=self.conf, imgsz=640, agnostic_nms=True, device=self.device,
                               verbose=False, retina_masks=True)[0]
        self.last_ms = round((time.perf_counter() - t0) * 1000, 1)
        from src.chain import chipstat
        chipstat.record("brick segmentation (YOLO11n-seg)", self.last_ms, chipstat.dev_label(self.device))
        out = []
        if r.masks is None:
            return out
        for c, cf, mk in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.masks.data.cpu().numpy() > 0.5):
            if mk.sum() < 30:
                continue
            kind, _, colour = self.model.names[int(c)].partition(":")
            # Overlap with a stronger detection of the same class (masks come strongest first):
            # - about the same size: the same object found twice (halves of a 2x4, a top face and a whole brick) -> drop;
            # - this mask much larger and holding the other: it covers that brick AND a neighbour (two touching
            #   bricks, 2026-12-06: a green 2x2 + 2x4 in the green plate came out as one) -> keep the rest as its own.
            skip = False
            for o in out:
                if o["kind"] != kind or o["color"] != colour:
                    continue
                inter = int((o["mask"] & mk).sum())
                small = min(int(o["mask"].sum()), int(mk.sum()))
                if inter <= 0.3 * small:
                    continue
                rest = mk & ~cv2.dilate(o["mask"].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                if kind == "brick" and mk.sum() > 1.6 * o["mask"].sum() and rest.sum() >= 0.35 * o["mask"].sum():
                    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8))
                    if n_ > 1:
                        mk = lab_ == 1 + int(np.argmax(st_[1:, 4]))     # the neighbour's part only
                        continue
                skip = True
                break
            if skip or mk.sum() < 30:
                continue
            ys, xs = np.nonzero(mk)
            out.append({"kind": kind, "color": colour, "conf": float(cf), "uv": [float(xs.mean()), float(ys.mean())],
                        "area_px": int(mk.sum()), "mask": mk})
        return out


PLATE_R_RANGE = (0.085, 0.105)          # KALAS rim radius 95 mm: fits outside this are not a whole plate's rim
RIM_TOL = 0.004                          # m: an outline point this close to the circle is on the rim


def _rim_ransac(pts: np.ndarray, iters: int = 300, seed: int = 0):
    """Circle through the outline points that lie on the rim, when the plate is partly hidden (the arm in front):
    the edge where the arm cuts the plate lies INSIDE the true circle, so circles are scored by the points on them
    minus those clearly outside them (a circle may not cut through the visible plate). -> (centre, r) or None."""
    if len(pts) < 30:
        return None
    rng = np.random.default_rng(seed)
    best, best_score = None, -1e9
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        A = np.array([b - a, c - a]) * 2
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        ctr = np.linalg.solve(A, np.array([b @ b - a @ a, c @ c - a @ a]))
        r = np.linalg.norm(a - ctr)
        if not PLATE_R_RANGE[0] <= r <= PLATE_R_RANGE[1]:
            continue
        d = np.linalg.norm(pts - ctr, axis=1)
        score = np.sum(np.abs(d - r) < RIM_TOL) - 4 * np.sum(d > r + 2 * RIM_TOL)
        if score > best_score:
            best, best_score = (ctr, r), score
    if best is None or best_score < 0.25 * len(pts):
        return None
    ctr, r = best
    on = pts[np.abs(np.linalg.norm(pts - ctr, axis=1) - r) < RIM_TOL]
    Am = np.c_[2 * on, np.ones(len(on))]                 # least squares on the rim points only
    sol, *_ = np.linalg.lstsq(Am, (on ** 2).sum(1), rcond=None)
    c2, r2 = sol[:2], float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 1e-6)))
    return (c2, r2) if PLATE_R_RANGE[0] - 0.005 <= r2 <= PLATE_R_RANGE[1] + 0.005 else (ctr, float(r))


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
    robust = _rim_ransac(pts)
    if robust is not None:
        return robust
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
        cam = self.geom.cam3d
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
                fit = plate_fit(d["mask"], self.geom.cam3d)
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
                shape, yaw = brick_kind(d["mask"], self.geom.cam3d)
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


# ---- what the tracker sees, drawn (live "fits" frame on the chain page, scripts/perception_testcase.py) -------------
FIT_COLOURS = {"red": (230, 40, 40), "orange": (255, 140, 0), "green": (40, 200, 60), "blue": (60, 110, 255),
               "cyan": (0, 200, 220), "yellow": (240, 210, 0), "pink": (255, 120, 190)}


BRICK_L_MAX, BRICK_W_MAX, BRICK_MIN = 0.085, 0.048, 0.012   # m: a DUPLO 2x4 is 64 x 32; larger fits are no brick
STEADY_XY, STEADY_YAW, STEADY_SIZE = 0.008, np.radians(15), 0.010   # a new fit this close to the shown box is noise
STEADY_ALPHA = 0.15                      # ... and is averaged in this much
STEADY_SHOW = 2                          # views of a track before its box is drawn


def fit_is_brick(box, colour: str, bins: list) -> bool:
    """A fitted top face that can be a brick: brick-sized, and not a piece of a plate of the same colour (the arm
    cuts a plate; YOLO then calls the visible part a brick: 04:40 'T48 green 132x67mm' on the green plate)."""
    if not (BRICK_MIN <= box.W <= BRICK_W_MAX and box.L <= BRICK_L_MAX):
        return False
    for p in bins or []:
        same = (p.get("color_name") or p.get("color") or "") in (colour, {"cyan": "blue", "blue": "cyan"}.get(colour, colour))
        if same and np.hypot(*(np.asarray(p["pos"][:2]) - box.xy)) < float(p.get("radius", 0.09)) - 0.01:
            return False
    return True


def steady_box(prev, box):
    """Hold a track's drawn box steady: a fit near the shown one is averaged in (slowly), one far from it replaces
    it only when the next fit agrees. -> (box to show, views that agreed so far)."""
    import dataclasses
    if prev is None:
        return box, 1
    shown, n = prev
    d = float(np.hypot(*(box.xy - shown.xy)))
    dyaw = float((box.yaw - shown.yaw + np.pi / 2) % np.pi - np.pi / 2)        # a box's long side: 180 deg period
    if d < STEADY_XY and abs(dyaw) < STEADY_YAW and abs(box.L - shown.L) < STEADY_SIZE:
        a = STEADY_ALPHA
        return dataclasses.replace(shown, xy=shown.xy + a * (box.xy - shown.xy), yaw=shown.yaw + a * dyaw,
                                   L=shown.L + a * (box.L - shown.L), W=shown.W + a * (box.W - shown.W)), n + 1
    pend = getattr(shown, "_pending", None)
    if pend is not None and np.hypot(*(box.xy - pend.xy)) < STEADY_XY:
        return box, max(n, STEADY_SHOW)                                           # it really moved: take the new one
    shown = dataclasses.replace(shown)
    object.__setattr__(shown, "_pending", box)
    return shown, n


BRICK_TOP = 0.0192                       # m: a DUPLO brick's top on the table (fit_top_face's default plane)


class ScaledCamera:
    """A camera on a picture `s` times larger (same field of view): pixels scale, rays stay."""

    def __init__(self, base, s: float):
        self.base, self.s = base, float(s)
        self.K, self.R, self.t = base.K, base.R, base.t

    @property
    def C(self):
        return self.base.C

    def project(self, X):
        return self.base.project(X) * self.s

    def deproject(self, uv, z: float = 0.0):
        return self.base.deproject(np.asarray(uv, float) / self.s, z)


class FitsView:
    """Runs the tracker on raw top frames and draws what it sees: every brick's fitted 3D box (top face through the
    physical camera), the plate rims, track IDs, the camera drift; keeps a texture bank per track for a sheet."""

    def __init__(self, geom: "TopGeometry", detector: "BrickDetector"):
        self.geom, self.per = geom, TopPerception(geom, detector)
        self.heights = None                  # topcam_hires.HeightMap, made with the first depth frame
        self.banks: dict = {}
        self.info: dict = {}
        self.last_fits: list = []            # [(raw uv, colour, L m, W m)] of the latest pass
        self.t0 = time.monotonic()
        self.smooth: dict = {}               # track id -> (BoxFit shown, views agreeing): what is drawn is held steady
        self.last_boxes: list = []           # [{uv, colour, corners_uv (4x2 raw top face), L, W}] of the latest pass

    def update(self, raw_rgb: np.ndarray, hires: np.ndarray | None = None, depth: np.ndarray | None = None) -> np.ndarray:
        """raw_rgb: the 1280x720 top frame; hires: the same view at full resolution (textures); depth: metres aligned to
        the colour camera (heights: the brick's measured top for its 3D box)."""
        from src.perception.brick_tex3d import TextureBank, fit_top_face, rectify
        if depth is not None and self.heights is None:
            from src.chain.topcam_hires import HeightMap
            try:
                self.heights = HeightMap(self.geom._cam3d)
            except Exception:
                log.exception("height map")
                depth = None
        g = self.geom
        g.align(raw_rgb)
        world = self.per.update(raw_rgb, time.monotonic() - self.t0, {}, {})
        cam = g.cam3d
        ov = raw_rgb.copy()
        tracks = {b["id"]: b for b in world["bricks"]}
        fits, boxes = [], []
        for d in self.per.last_dets:
            if d["kind"] != "brick" or d.get("mask") is None:
                continue
            box = fit_top_face(d["mask"], cam)
            top_z = None
            if box is not None and depth is not None and self.heights is not None:
                # depth: the brick's measured top (in a plate, stacked) instead of the table + one brick height
                top_z = self.heights.top_height(depth, d["mask"], g.drift)
                if top_z is not None and 0.008 < top_z < 0.09 and abs(top_z - BRICK_TOP) > 0.003:
                    box = fit_top_face(d["mask"], cam, h=top_z) or box
                elif top_z is not None and not 0.008 < top_z < 0.09:
                    top_z = None
            if box is None or not fit_is_brick(box, d["color"], world.get("bins", [])):
                continue
            fits.append((tuple(d["uv"]), d["color"], float(box.L), float(box.W)))
            boxes.append({"uv": tuple(d["uv"]), "colour": d["color"], "corners_uv": cam.project(box.corners()),
                          "L": float(box.L), "W": float(box.W), "top_z": top_z})
            tid = min(tracks, key=lambda i: np.hypot(*(np.asarray(tracks[i]["pos"][:2]) - box.xy)), default=None)
            if tid is not None and np.hypot(*(np.asarray(tracks[tid]["pos"][:2]) - box.xy)) >= 0.04:
                tid = None
            if tid is not None:
                box, n = steady_box(self.smooth.get(tid), box)
                self.smooth[tid] = (box, n)
                if n < STEADY_SHOW:
                    continue                                   # seen too few times yet: not drawn
            if tid is not None and np.hypot(*(np.asarray(tracks[tid]["pos"][:2]) - box.xy)) < 0.04:
                bank = self.banks.setdefault(tid, TextureBank())
                if hires is not None:                          # textures from the full-resolution frame
                    s = hires.shape[1] / raw_rgb.shape[1]
                    mk = cv2.resize(d["mask"].astype(np.uint8), hires.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
                    views = rectify(hires, mk, ScaledCamera(cam, s), box)
                else:
                    views = rectify(raw_rgb, d["mask"], cam, box)
                for v in views:
                    bank.add(v)
                self.info[tid] = {"colour": d["color"], "size_mm": [round(1000 * box.L), round(1000 * box.W)],
                                  "xy_mm": [round(1000 * box.xy[0]), round(1000 * box.xy[1])]}
            col = FIT_COLOURS.get(d["color"], (255, 255, 255))
            top, bot = box.corners(), box.corners(max(0.0, (top_z or BRICK_TOP) - BRICK_TOP))
            pt, pb = cam.project(top).astype(int), cam.project(bot).astype(int)
            for k in range(4):
                cv2.line(ov, tuple(pb[k]), tuple(pb[(k + 1) % 4]), col, 1, cv2.LINE_AA)
                cv2.line(ov, tuple(pb[k]), tuple(pt[k]), col, 1, cv2.LINE_AA)
            cv2.polylines(ov, [pt.reshape(-1, 1, 2)], True, col, 2, cv2.LINE_AA)
            # the planner's ID when the rig can name it (namer: raw pixel, colour -> "B8"), else the tracker's own
            name = self.namer(d["uv"], d["color"]) if getattr(self, "namer", None) else None
            if tid is not None and tid in self.info:
                self.info[tid]["name"] = name or f"T{tid}"
            label = (f"{name} " if name else (f"T{tid} " if tid is not None else "")) + \
                f"{d['color']} {1000 * box.L:.0f}x{1000 * box.W:.0f}mm" + (f" h{1000 * top_z:.0f}" if top_z else "")
            x, y = pt.min(0)
            cv2.putText(ov, label, (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(ov, label, (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        self.last_fits, self.last_boxes = fits, boxes
        a = np.linspace(0, 2 * np.pi, 48)
        for p in world["bins"]:
            rim = np.c_[p["pos"][0] + p["radius"] * np.cos(a), p["pos"][1] + p["radius"] * np.sin(a), np.full(48, PLATE_RIM_Z)]
            cv2.polylines(ov, [cam.project(rim).astype(np.int32).reshape(-1, 1, 2)], True,
                          FIT_COLOURS.get(p["color_name"], (255, 255, 255)), 2, cv2.LINE_AA)
        txt = f"drift {g.drift_px:4.1f} px (corrected)  {len(tracks)} bricks  " + (g.drift_error[:60] if g.drift_error else "")
        cv2.putText(ov, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(ov, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        return ov

    def sheet(self) -> np.ndarray | None:
        """Per tracked brick: fused top / long-side / short-side textures (RGB)."""
        rows = []
        for tid, bank in sorted(self.banks.items()):
            tiles = []
            for kind in ("top", "long", "short"):
                tex = bank.fused(kind)
                if tex is None:
                    tex = np.full((40, 40, 3), 30, np.uint8)
                s = 160 / max(tex.shape[:2])
                tile = cv2.resize(tex, (max(int(tex.shape[1] * s), 1), max(int(tex.shape[0] * s), 1)), interpolation=cv2.INTER_CUBIC)
                canvas = np.full((180, 180, 3), 245, np.uint8)
                y0, x0 = (180 - tile.shape[0]) // 2, (180 - tile.shape[1]) // 2
                canvas[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
                cv2.putText(canvas, kind, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
                tiles.append(canvas)
            head = np.full((180, 170, 3), 255, np.uint8)
            m = self.info.get(tid, {})
            for i, line in enumerate([m.get("name", f"T{tid}"), m.get("colour", ""), f"{m.get('size_mm', ['?', '?'])[0]} x {m.get('size_mm', ['?', '?'])[1]} mm",
                                      f"xy {m.get('xy_mm', ['?', '?'])[0]}, {m.get('xy_mm', ['?', '?'])[1]} mm"]):
                cv2.putText(head, str(line), (8, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            rows.append(np.hstack([head] + tiles))
        return np.vstack(rows) if rows else None
