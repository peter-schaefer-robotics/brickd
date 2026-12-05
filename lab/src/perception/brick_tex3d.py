"""Prototype: brick masks from one calibrated RGB camera -> 3D boxes on the table, 3D tracks, rectified face textures.

Pieces (no learning here, the masks come from YOLOE in `scripts/yoloe_brick_tex3d.py`):
- `PlaneCamera.from_homography`: full pinhole camera (K, R, t) from a raw-image -> table-plane homography (focal length,
  pose by single-view planar calibration, principal point fixed at the image centre, no distortion). Lets us
  deproject at any height, not only z=0.
- `fit_top_face`: a brick of height h seen from above covers its top face F (at z=h) plus the side faces that lean
  toward the camera. Deprojected onto the plane z=h, the silhouette is S ~ F + segment(0, d) with
  d = (C_xy - p_xy) * h / C_z (the bottom outline shifted toward the camera's nadir). So F ~ S & (S - d): one
  erosion along d, then a min-area rectangle -> (x, y, yaw, L, W) of the top face in metres.
- `face_quads` + `rectify`: corners of the top face and the camera-facing side faces -> perspective-rectified
  textures at a fixed px/mm, with a visibility (cosine) and an occlusion (mask coverage) quality.
- `Tracker3D`: Hungarian matching on 3D distance within colour class; lost tracks are kept for the whole episode and
  re-identified by colour + size when a brick reappears elsewhere (carried by the gripper).
- `TextureBank`: per track and face kind, keeps the K best views, aligned by the allowed symmetries (180 deg, plus
  90 deg for square tops), fused by a per-pixel median.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

DUPLO_PITCH = 0.0318      # m per stud
DUPLO_H = 0.0192          # m, brick body height (top face plane, studs excluded)
TEX_PX_PER_MM = 3.0


# ---------------------------------------------------------------------------------------------------------- camera
@dataclass
class PlaneCamera:
    K: np.ndarray            # 3x3
    R: np.ndarray            # world -> camera rotation
    t: np.ndarray            # world -> camera translation
    size: tuple[int, int]    # (w, h)
    rms_px: float = 0.0

    @property
    def C(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R, self.t[:, None]])

    @classmethod
    def from_homography(cls, G_raw_to_world: np.ndarray, size=(640, 480), f0: float = 610.0,
                        x_range=(0.0, 0.45), y_range=(-0.25, 0.22), fix_f: bool = False,
                        plane_z: float = 0.0) -> "PlaneCamera":
        """G maps raw pixels (u, v, 1) to metres (x, y, 1) on the plane z=plane_z. fix_f: keep focal f0, solve the pose
        only (use when the intrinsics are known from a cleaner calibration and only the camera moved).
        plane_z: height of the plane the homography was fitted on. A homography fitted between brick-blob centroids
        and FK grasp points describes a plane ~half a brick above the table, not the table (docs/TOPDOWN_CONVENTION.md)."""
        w, h = size
        Ginv = np.linalg.inv(G_raw_to_world)
        xs, ys = np.meshgrid(np.linspace(*x_range, 12), np.linspace(*y_range, 12))
        obj = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, float(plane_z))], 1)
        uvw = (Ginv @ np.stack([obj[:, 0], obj[:, 1], np.ones(len(obj))])).T
        img = uvw[:, :2] / uvw[:, 2:3]
        ok = (img[:, 0] > -50) & (img[:, 0] < w + 50) & (img[:, 1] > -50) & (img[:, 1] < h + 50) & (uvw[:, 2] > 0)
        obj, img = obj[ok].astype(np.float32), img[ok].astype(np.float32)
        K0 = np.array([[f0, 0, (w - 1) / 2], [0, f0, (h - 1) / 2], [0, 0, 1]], np.float64)
        if fix_f:
            _, rv, tv = cv2.solvePnP(obj, img, K0, None)
            R, _ = cv2.Rodrigues(rv)
            pr, _ = cv2.projectPoints(obj, rv, tv, K0, None)
            rms = float(np.sqrt(((pr.reshape(-1, 2) - img) ** 2).sum(1).mean()))
            return cls(K=K0, R=R, t=tv.ravel(), size=size, rms_px=rms)
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
                 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        rms, K, _, rv, tv = cv2.calibrateCamera([obj], [img], size, K0, np.zeros(5), flags=flags)
        R, _ = cv2.Rodrigues(rv[0])
        return cls(K=K, R=R, t=tv[0].ravel(), size=size, rms_px=float(rms))

    @classmethod
    def from_json(cls, path) -> "PlaneCamera":
        import json
        from pathlib import Path
        c = json.loads(Path(path).read_text())
        R = c.get("R_world_to_cam", c.get("R"))
        t = c.get("t_world_to_cam", c.get("t"))
        return cls(np.array(c["K"], float), np.array(R, float), np.array(t, float), tuple(c["size"]), float(c.get("rms_px", 0.0)))

    def project(self, X: np.ndarray) -> np.ndarray:
        """(N, 3) world -> (N, 2) pixels."""
        X = np.atleast_2d(X)
        p = (self.P @ np.hstack([X, np.ones((len(X), 1))]).T).T
        return p[:, :2] / p[:, 2:3]

    def H_plane_to_img(self, z: float) -> np.ndarray:
        """Homography plane z=const (x, y, 1) -> pixels."""
        P = self.P
        return np.column_stack([P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]])

    def deproject(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """(N, 2) pixels -> (N, 2) world xy on the plane z."""
        Hinv = np.linalg.inv(self.H_plane_to_img(z))
        uv = np.atleast_2d(uv).astype(np.float64)
        p = (Hinv @ np.hstack([uv, np.ones((len(uv), 1))]).T).T
        return p[:, :2] / p[:, 2:3]


# ------------------------------------------------------------------------------------------------ top-face fitting
@dataclass
class BoxFit:
    xy: np.ndarray           # top-face centre, world m
    yaw: float               # rad, of the long side
    L: float                 # m, long side
    W: float                 # m, short side
    h: float                 # m, top-face height used
    xy_naive: np.ndarray     # mask centroid deprojected at z=0 (plain 2D homography baseline)
    erode_frac: float        # area kept by the erosion (1 = nothing removed)

    def corners(self, z: float | None = None) -> np.ndarray:
        """(4, 3) top-face corners (counter-clockwise seen from above)."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        ax, ay = np.array([c, s]) * self.L / 2, np.array([-s, c]) * self.W / 2
        pts = [self.xy + ax + ay, self.xy - ax + ay, self.xy - ax - ay, self.xy + ax - ay]
        zz = self.h if z is None else z
        return np.array([[p[0], p[1], zz] for p in pts])


def fit_top_face(mask: np.ndarray, cam: PlaneCamera, h: float = DUPLO_H, res_mm: float = 1.0,
                 margin: float = 0.03) -> BoxFit | None:
    """Full-image bool mask of one brick -> top-face box on plane z=h (see module doc)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 15:
        return None
    naive = cam.deproject(np.array([[xs.mean(), ys.mean()]]), 0.0)[0]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    corners_w = cam.deproject(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), h)
    gx0, gy0 = corners_w.min(0) - margin
    gx1, gy1 = corners_w.max(0) + margin
    s = res_mm / 1000.0
    gw, gh = int(np.ceil((gx1 - gx0) / s)), int(np.ceil((gy1 - gy0) / s))
    if gw * gh > 400 * 400 or gw < 2 or gh < 2:
        return None
    # grid pixel (i, j) -> world (gx0 + i*s, gy0 + j*s) -> image
    A = np.array([[s, 0, gx0], [0, s, gy0], [0, 0, 1]])
    Hg = cam.H_plane_to_img(h) @ A                      # grid -> image
    S = cv2.warpPerspective(mask.astype(np.uint8), Hg, (gw, gh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    if S.sum() < 10:
        return None
    jj, ii = np.nonzero(S)
    c_w = np.array([gx0 + ii.mean() * s, gy0 + jj.mean() * s])
    C = cam.C
    d = (C[:2] - c_w) * h / max(C[2] - h, 1e-3)         # bottom outline shift toward the camera, in m
    M = np.float32([[1, 0, -d[0] / s], [0, 1, -d[1] / s]])
    S2 = cv2.warpAffine(S, M, (gw, gh), flags=cv2.INTER_NEAREST)
    F = S & S2
    frac = float(F.sum()) / float(S.sum())
    if frac < 0.15:
        F, frac = S, 1.0
    jj, ii = np.nonzero(F)
    (ci, cj), (a, b), ang = cv2.minAreaRect(np.stack([ii, jj], 1).astype(np.float32))
    a, b = (a + 1) * s, (b + 1) * s                      # pixel-count -> extent
    yaw = np.deg2rad(ang)
    if b > a:
        a, b, yaw = b, a, yaw + np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return BoxFit(xy=np.array([gx0 + ci * s, gy0 + cj * s]), yaw=float(yaw), L=float(a), W=float(b), h=h,
                  xy_naive=naive, erode_frac=frac)


# -------------------------------------------------------------------------------------------------------- textures
@dataclass
class FaceView:
    kind: str                # 'top', 'long', 'short'
    tex: np.ndarray          # rectified RGB
    quality: float           # visibility cosine * mask coverage
    coverage: float


def face_quads(box: BoxFit) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """[(kind, (4,3) corners ordered TL,TR,BR,BL in texture space, outward normal)] for top + 4 sides."""
    top = box.corners()
    bot = box.corners(0.0)
    out = [("top", top[[1, 0, 3, 2]], np.array([0, 0, 1.0]))]
    for k in range(4):
        a, b = k, (k + 1) % 4
        mid = (top[a] + top[b]) / 2
        n = np.array([mid[0] - box.xy[0], mid[1] - box.xy[1], 0.0])
        n /= np.linalg.norm(n) + 1e-9
        kind = "long" if k in (0, 2) else "short"
        out.append((kind, np.array([top[a], top[b], bot[b], bot[a]]), n))
    return out


def rectify(img: np.ndarray, mask: np.ndarray, cam: PlaneCamera, box: BoxFit,
            px_per_mm: float = TEX_PX_PER_MM) -> list[FaceView]:
    views = []
    C = cam.C
    for kind, quad, n in face_quads(box):
        centre = quad.mean(0)
        v = C - centre
        cosv = float(n @ v / np.linalg.norm(v))
        if cosv < 0.15:
            continue
        uv = cam.project(quad).astype(np.float32)
        wm = np.linalg.norm(quad[1] - quad[0]) * 1000 * px_per_mm
        hm = np.linalg.norm(quad[3] - quad[0]) * 1000 * px_per_mm
        tw, th = max(int(round(wm)), 4), max(int(round(hm)), 4)
        dst = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
        Hm = cv2.getPerspectiveTransform(uv, dst)
        tex = cv2.warpPerspective(img, Hm, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bx0, by0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
        bx1, by1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [mask.shape[1], mask.shape[0]])
        if bx1 - bx0 < 2 or by1 - by0 < 2:
            continue
        poly = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillConvexPoly(poly, (uv - [bx0, by0]).astype(np.int32), 1)
        area = int(poly.sum())
        if area < 6:
            continue
        cov = float((poly & mask[by0:by1, bx0:bx1].astype(np.uint8)).sum()) / area
        inside = float(np.mean((uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])))
        views.append(FaceView(kind, tex, cosv * cov * inside, cov))
    return views


def register_to(tex: np.ndarray, ref: np.ndarray, max_shift_frac: float = 0.2) -> np.ndarray:
    """Sub-pixel translation alignment of `tex` onto `ref` (same size) with ECC; unchanged if ECC fails or jumps."""
    try:
        a = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(tex, cv2.COLOR_RGB2GRAY).astype(np.float32)
        warp = np.eye(2, 3, dtype=np.float32)
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4), None, 3)
        if np.abs(warp[:, 2]).max() > max_shift_frac * min(tex.shape[:2]):
            return tex
        return cv2.warpAffine(tex, warp, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return tex


def _rots(tex: np.ndarray, square: bool) -> list[np.ndarray]:
    out = [tex, cv2.rotate(tex, cv2.ROTATE_180)]
    if square:
        out += [cv2.rotate(tex, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(tex, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    return out


@dataclass
class TextureBank:
    k: int = 10
    min_quality: float = 0.35
    views: dict = field(default_factory=dict)           # kind -> list[(quality, tex)]
    shape: dict = field(default_factory=dict)           # kind -> (h, w) canonical

    def add(self, v: FaceView) -> None:
        if v.quality < self.min_quality:
            return
        lst = self.views.setdefault(v.kind, [])
        if v.kind not in self.shape:
            self.shape[v.kind] = v.tex.shape[:2]
        th, tw = self.shape[v.kind]
        square = v.kind == "top" and abs(th - tw) < 0.2 * max(th, tw)
        cands = [cv2.resize(t, (tw, th)) for t in _rots(v.tex, square) if (t.shape[0] > t.shape[1]) == (th > tw) or square]
        if not cands:
            cands = [cv2.resize(v.tex, (tw, th))]
        if lst:
            ref = lst[0][1].astype(np.float32)
            errs = [np.abs(c.astype(np.float32) - ref).mean() for c in cands]
            tex = register_to(cands[int(np.argmin(errs))], lst[0][1])
        else:
            tex = cands[0]
        lst.append((v.quality, tex))
        lst.sort(key=lambda q: -q[0])
        del lst[self.k:]

    def fused(self, kind: str) -> np.ndarray | None:
        lst = self.views.get(kind)
        if not lst:
            return None
        return np.median(np.stack([t for _, t in lst]), 0).astype(np.uint8)

    def consistency(self, kind: str) -> float | None:
        """Mean abs difference (0..255) between the stored views and their median: low = the same face every time."""
        lst = self.views.get(kind)
        if not lst or len(lst) < 2:
            return None
        f = self.fused(kind).astype(np.float32)
        return float(np.mean([np.abs(t.astype(np.float32) - f).mean() for _, t in lst]))


# ---------------------------------------------------------------------------------------------------------- colour
def colour_name(rgb_pixels: np.ndarray) -> tuple[str, float]:
    """Median hue of the saturated pixels -> coarse DUPLO colour name (cyan vs blue by the G/B ratio)."""
    if len(rgb_pixels) == 0:
        return "unknown", 0.0
    hsv = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    sat = hsv[:, 1] > 100
    if sat.sum() < 5:
        return "unknown", float(np.median(hsv[:, 1]))
    hue = hsv[sat, 0].astype(np.float32)
    ang = np.deg2rad(hue * 2)
    hm = (np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    if hm < 4 or hm >= 165:
        name = "red"
    elif hm < 20:
        name = "orange"
    elif hm < 35:
        name = "yellow"
    elif hm < 85:
        name = "green"
    elif hm < 135:
        rgb = np.median(rgb_pixels[sat].astype(np.float32), 0)
        name = "cyan" if rgb[1] / max(rgb[2], 1) >= 0.78 else "blue"
    else:
        name = "purple"
    return name, float(hm)


# --------------------------------------------------------------------------------------------------------- tracker
# Hue classes that flip into each other under plate reflections / shade (red<->orange, blue<->cyan) match as one group.
COLOUR_GROUP = {"red": "warm", "orange": "warm", "blue": "bluish", "cyan": "bluish"}


def same_group(a: str, b: str) -> bool:
    return COLOUR_GROUP.get(a, a) == COLOUR_GROUP.get(b, b)


@dataclass
class Det:
    box: BoxFit
    colour: str
    hue: float
    conf: float
    mask: np.ndarray | None = None
    views: list = field(default_factory=list)


@dataclass
class Track:
    id: int
    colour: str
    xy: np.ndarray
    L: float
    W: float
    yaw: float
    first: int
    last: int
    hits: int = 1
    hist: list = field(default_factory=list)            # (frame, x, y, yaw, L, W, xn, yn)
    reids: list = field(default_factory=list)           # (frame, jump_m)
    bank: TextureBank = field(default_factory=TextureBank)
    votes: dict = field(default_factory=dict)           # colour name -> count (track colour = majority)
    carries: list = field(default_factory=list)         # (grasp_frame, place_frame, jump_m) from the gripper
    hand: list = field(default_factory=list)            # hand-camera crops (sharpness, rgb)


class Tracker3D:
    def __init__(self, gate_m: float = 0.07, gate_growth_m: float = 0.01, active_frames: int = 15,
                 reid_size_m: float = 0.014):
        self.tracks: list[Track] = []
        self.gate, self.growth, self.active, self.reid_size = gate_m, gate_growth_m, active_frames, reid_size_m
        self._next = 1
        self.carried: Track | None = None
        self._grasp_frame = -1

    def attach(self, frame: int, xy: np.ndarray, max_dist: float = 0.05) -> Track | None:
        """Gripper closed at world xy: the nearest recently seen track becomes 'carried' (no matching, no re-ID)."""
        cand = [t for t in self.tracks if frame - t.last <= 6 * self.active]
        if not cand:
            return None
        t = min(cand, key=lambda t: np.linalg.norm(t.xy - xy))
        if np.linalg.norm(t.xy - xy) > max_dist:
            return None
        self.carried, self._grasp_frame = t, frame
        return t

    def place(self, frame: int, det: Det) -> Track | None:
        """Gripper opened: `det` (nearest detection to the release point) is the carried brick, whatever its colour."""
        t = self.carried
        if t is None:
            return None
        t.carries.append((self._grasp_frame, frame, float(np.linalg.norm(t.xy - det.box.xy))))
        t.xy = det.box.xy.copy()
        t.last = frame - 3                                  # 'just seen' so the normal update below adopts the det
        self.carried = None
        return t

    def _size_ok(self, t: Track, d: Det) -> bool:
        return abs(t.L - d.box.L) < self.reid_size and abs(t.W - d.box.W) < self.reid_size

    def update(self, frame: int, dets: list[Det], forced: list[tuple[Track, Det]] = ()) -> list[tuple[Track, Det]]:
        """forced: (track, det) pairs decided outside (e.g. `place`); they skip the matching."""
        pairs: list[tuple[Track, Det]] = list(forced)
        fd = {id(d) for _, d in forced}
        ft = {id(t) for t, _ in forced}
        dets = [d for d in dets if id(d) not in fd]
        act = [t for t in self.tracks if frame - t.last <= self.active and t is not self.carried and id(t) not in ft]
        used_d: set[int] = set()
        if act and dets:
            cost = np.full((len(act), len(dets)), 1e6)
            for i, t in enumerate(act):
                gate = self.gate + self.growth * (frame - t.last - 1)
                for j, d in enumerate(dets):
                    if not same_group(d.colour, t.colour):
                        continue
                    dist = float(np.linalg.norm(t.xy - d.box.xy))
                    if dist < gate:
                        cost[i, j] = dist + 0.5 * abs(t.L - d.box.L)
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 1e5:
                    pairs.append((act[i], dets[j]))
                    used_d.add(j)
        matched = {id(t) for t, _ in pairs}
        for j, d in enumerate(dets):
            if j in used_d:
                continue
            # re-identify a lost track of the same colour and size (brick carried and set down elsewhere)
            lost = [t for t in self.tracks if id(t) not in matched and frame - t.last > 2 and t is not self.carried
                    and same_group(t.colour, d.colour) and self._size_ok(t, d)]
            if lost:
                t = min(lost, key=lambda t: np.linalg.norm(t.xy - d.box.xy))
                t.reids.append((frame, float(np.linalg.norm(t.xy - d.box.xy))))
            else:
                t = Track(self._next, d.colour, d.box.xy.copy(), d.box.L, d.box.W, d.box.yaw, frame, frame, hits=0)
                self._next += 1
                self.tracks.append(t)
            pairs.append((t, d))
            matched.add(id(t))
        for t, d in pairs:
            a = 0.5 if t.hits else 1.0
            t.xy = (1 - a) * t.xy + a * d.box.xy if frame - t.last <= 2 else d.box.xy.copy()
            t.L, t.W = (1 - a) * t.L + a * d.box.L, (1 - a) * t.W + a * d.box.W
            t.yaw, t.last = d.box.yaw, frame
            t.hits += 1
            t.votes[d.colour] = t.votes.get(d.colour, 0) + 1
            t.colour = max(t.votes, key=t.votes.get)
            t.hist.append((frame, *d.box.xy, d.box.yaw, d.box.L, d.box.W, *d.box.xy_naive))
            for v in d.views:
                t.bank.add(v)
        return pairs
