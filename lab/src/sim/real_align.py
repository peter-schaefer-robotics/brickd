"""Real-setup alignment for SO-101 sim-to-real (2026-12-05 Build environment).

Single source of truth for:
- Exact 2026-12-05 follower calibration (RANGE_M100_100 <-> MuJoCo radians)
- Camera poses aligned to the real Top (D415), Side (D415), and Hand (Innomaker) views
- Wide vs tight camera-pose domain randomization basis
- Matte off-white 3D-printed arm appearance matching the real kit
- Background cutout via MuJoCo segmentation (everything outside table/arm/bricks/plates = 0)
- THE TOP-DOWN CONVENTION (sim and real must match; read docs/TOPDOWN_CONVENTION.md before touching markers/warps):
    * the canonical top view is the TABLE PLANE z=0 seen straight down (480x480 over TOPDOWN_X/Y_RANGE). Anything
      above the table leans away from the camera in it (a brick top 13-28 mm, the gripper 10 cm up 8-17 cm). That
      lean is real and identical in sim (render angled camera -> warp_top_down) and real (`topdown_warp`).
    * a marker is the TRUE world xy of the brick body centre (`world_to_topdown_pixel(xy)`), never the centroid of
      the brick's blob in a warped image (the blob centroid sits ~half a lean outward).
    * a homography fitted between brick blobs and FK grasp points describes a plane ~half a brick ABOVE the table
      (BLOB_PLANE_Z); turn it into a camera with `camera_from_blob_homography`, then warp at z=0.
  Use only `topdown_warp`, `topdown_H_raw`, `marker_from_raw_blob`, `marker_from_topdown_blob`, `world_to_topdown_pixel`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import cv2
import numpy as np
import mujoco as mj
from src.common import PROMPT_COMBINED, ROOT, config

import os as _os

# Follower calibration used to convert RANGE_M100_100 <-> joint angles. The arm was recalibrated at 14:12 on
# 2026-12-05: Build-68 (02:00-04:00) uses follower_arm_2026-12-05.json, the NoDepth Studio sessions (15:40-17:05) use
# follower_arm_2026-12-05_1412.json (wrist_roll homing 183 -> 1217). Override with SO101_FOLLOWER_CALIB.
CALIB_PATH = Path(_os.environ.get("SO101_FOLLOWER_CALIB") or ROOT / "configs" / "calibration" / "follower_arm_2026-12-05.json")
if not CALIB_PATH.is_absolute():
    CALIB_PATH = ROOT / CALIB_PATH
JOINT_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
JOINTS_SHORT = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# Real Build-env median start pose (68-ep dataset) in MuJoCo radians
REAL_HOME_RAD = np.array([-0.275, -1.838, 1.549, 1.075, -0.222, 0.015], dtype=np.float64)

# Canonical straight-down top-down table bounds (robot base on right, -y at top)
TOPDOWN_X_RANGE = (0.00, 0.48)
TOPDOWN_Y_RANGE = (-0.26, 0.22)
TOPDOWN_SIZE = 480

# Real top camera in robot-base frame: loaded from the calibration file (single source of truth, see
# docs/TOPDOWN_CONVENTION.md). 2026-12-05 evening: camera had moved (pos y 0.24 -> 0.435 m, fovy 43.4 -> 48.4 deg);
# the sim top camera (build_aligned_cfg / nominal_top_calibration) follows this file.
TOP_CAMERA_PATH = ROOT / "configs" / "calibration" / "top_camera_studio_2026-12-05.json"
LEGACY_TOP_POS = np.array([0.36, 0.24, 0.56], dtype=np.float64)    # Build env / build-68 recordings, until ~15:00 CET
LEGACY_TOP_TGT = np.array([0.32, -0.02, 0.00], dtype=np.float64)
LEGACY_TOP_UP = np.array([0.0, -1.0, 0.0], dtype=np.float64)
LEGACY_TOP_FOVY = 43.4


def _load_top_pose(path: Path = TOP_CAMERA_PATH):
    """Sim top camera: the real camera CENTRE (the only thing that shapes the canonical z=0 view), aimed/zoomed so the
    4:3 sim render covers the whole canonical window (`sim_render` in the json; the real camera is 16:9)."""
    try:
        c = json.loads(Path(path).read_text())
        r = c["sim_render"]
        return (np.array(c["C_world"], float), np.array(r["lookat"], float), np.array(r["up"], float), float(r["fovy_deg"]))
    except (OSError, KeyError, ValueError):
        return LEGACY_TOP_POS, LEGACY_TOP_TGT, LEGACY_TOP_UP, LEGACY_TOP_FOVY


REAL_TOP_POS, REAL_TOP_TGT, REAL_TOP_UP, REAL_TOP_FOVY = _load_top_pose()

REAL_SIDE_POS = np.array([0.28, 0.42, 0.14], dtype=np.float64)
REAL_SIDE_TGT = np.array([0.16, -0.02, 0.09], dtype=np.float64)
REAL_SIDE_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)

# Real DUPLO colors visible on the hackathon table (cyan, orange, green, blue, red, yellow)
REAL_BRICK_COLORS = [
    [0.08, 0.62, 0.72],  # cyan/teal
    [0.95, 0.42, 0.05],  # orange
    [0.06, 0.55, 0.20],  # green
    [0.06, 0.35, 0.82],  # blue
    [0.82, 0.10, 0.10],  # red
    [0.95, 0.75, 0.06],  # yellow
]


def _load_cal():
    cal = json.loads(CALIB_PATH.read_text())
    cmin = np.array([cal[j]["range_min"] for j in JOINTS_SHORT[:5]], dtype=np.float64)
    cmax = np.array([cal[j]["range_max"] for j in JOINTS_SHORT[:5]], dtype=np.float64)
    gmin = float(cal["gripper"]["range_min"])
    gmax = float(cal["gripper"]["range_max"])
    return cmin, cmax, gmin, gmax


CAL_MIN, CAL_MAX, GRIP_MIN_TICKS, GRIP_MAX_TICKS = _load_cal()


def m100_from_rad(q_rad, cal_path: str | Path | None = None) -> np.ndarray:
    """Convert MuJoCo joint radians (6,) -> Physical AI Studio RANGE_M100_100 (6,).

    cal_path: as in rad_from_m100 (default CALIB_PATH, the 01:52 calibration). A checkpoint trained on recordings
    after the 14:12 recalibration (real v3) must get its state through the 14:12 file, or state and actions disagree."""
    deg = np.rad2deg(np.asarray(q_rad, dtype=np.float64))
    cmin, cmax, gmin, gmax = CAL_MIN, CAL_MAX, GRIP_MIN_TICKS, GRIP_MAX_TICKS
    if cal_path is not None:
        cal = json.loads(Path(cal_path).read_text())
        cmin = np.array([cal[j]["range_min"] for j in JOINTS_SHORT[:5]], dtype=np.float64)
        cmax = np.array([cal[j]["range_max"] for j in JOINTS_SHORT[:5]], dtype=np.float64)
        gmin, gmax = float(cal["gripper"]["range_min"]), float(cal["gripper"]["range_max"])
    ticks_b = deg[..., :5] * 4096.0 / 360.0 + 2047.0
    body = (ticks_b - cmin) / (cmax - cmin) * 200.0 - 100.0
    ticks_g = deg[..., 5:6] * 4096.0 / 360.0 + 2047.0
    grip = (ticks_g - gmin) / (gmax - gmin) * 100.0
    return np.concatenate([body, grip], axis=-1).astype(np.float32)


def rad_from_m100(a_m100, cal_path: str | Path | None = None) -> np.ndarray:
    """Convert Physical AI Studio RANGE_M100_100 (..., 6) -> MuJoCo joint radians (..., 6).

    cal_path: the follower calibration the data was RECORDED with. Default = CALIB_PATH (01:52 calibration, build-68).
    Recordings after the 14:12 recalibration (all Studio 1280x720 sessions) need
    configs/calibration/follower_arm_2026-12-05_1412.json; the wrong file moves FK by cm (docs/TOPDOWN_CONVENTION.md)."""
    a = np.asarray(a_m100, dtype=np.float64)
    cmin, cmax, gmin, gmax = CAL_MIN, CAL_MAX, GRIP_MIN_TICKS, GRIP_MAX_TICKS
    if cal_path is not None:
        cal = json.loads(Path(cal_path).read_text())
        cmin = np.array([cal[j]["range_min"] for j in JOINTS_SHORT[:5]], dtype=np.float64)
        cmax = np.array([cal[j]["range_max"] for j in JOINTS_SHORT[:5]], dtype=np.float64)
        gmin, gmax = float(cal["gripper"]["range_min"]), float(cal["gripper"]["range_max"])
    ticks_b = (a[..., :5] + 100.0) / 200.0 * (cmax - cmin) + cmin
    deg_b = (ticks_b - 2047.0) * 360.0 / 4096.0
    ticks_g = a[..., 5:6] / 100.0 * (gmax - gmin) + gmin
    deg_g = (ticks_g - 2047.0) * 360.0 / 4096.0
    return np.deg2rad(np.concatenate([deg_b, deg_g], axis=-1))


def look_at_xyaxes(pos, target, up) -> list[float]:
    pos, target, up = map(lambda v: np.asarray(v, dtype=np.float64), (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    cam_up /= np.linalg.norm(cam_up)
    return np.concatenate([right, cam_up]).tolist()


def build_aligned_cfg(
    *,
    bg_mode: str = "cutout",
    cam_mode: str = "wide",
    seed: int = 0,
    real_start_prob: float = 0.80,
) -> dict:
    """Return a sim_env config aligned to the real 2026-12-05 Build rig."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 20261205]))
    cfg = copy.deepcopy(config())
    cfg["background"] = {
        "random": (bg_mode == "random_bg"),
        "wall_probability": 0.7 if bg_mode == "random_bg" else 0.0,
    }
    cfg["table_markers"] = True
    cfg["hand_blur_sigma"] = float(rng.choice([0.0, 0.0, 0.6, 1.0, 1.4]))
    cfg["brick"]["colors"] = list(REAL_BRICK_COLORS)
    # Mix of bare-table blue-circle drop spots (40%), flat plates, bowls, and boxes
    # so the policy learns to place at the blue circle anywhere (plates OR non-plates).
    cfg["bins"]["invisible_probability"] = 0.40
    cfg["bins"]["plate_probability"] = 0.50
    cfg["bins"]["bowl_probability"] = 0.50
    cfg["bins"]["random_colors"] = True
    cfg["bins"]["prefill_probability"] = 0.35

    # Camera-pose basis randomization
    if cam_mode == "wide":
        pos_jit = 0.035      # +-3.5 cm on top & side
        tgt_jit = 0.025      # +-2.5 cm look-at shift
        fovy_jit = 3.0       # +-3 deg FOV
        cfg["cameras"]["jitter_m"] = 0.012
        cfg["cameras"]["top_tilt_deg"] = 5.0
    elif cam_mode == "low":
        # owner 2026-12-05: "decrease the random offsets massively" for the next run (precision over robustness).
        # ~4x smaller camera DR than "wide", plus smaller servo offsets / start jitter below (teacher side:
        # LOW_OFFSET_TEACHER in scripts/gen_real_aligned.py).
        pos_jit = 0.008      # +-0.8 cm (wide: 3.5 cm)
        tgt_jit = 0.006      # +-0.6 cm look-at (wide: 2.5 cm)
        fovy_jit = 1.0       # +-1 deg FOV (wide: 3)
        cfg["cameras"]["jitter_m"] = 0.004
        cfg["cameras"]["top_tilt_deg"] = 1.5
    elif cam_mode == "tight":
        pos_jit = 0.004
        tgt_jit = 0.004
        fovy_jit = 0.5
        cfg["cameras"]["jitter_m"] = 0.003
        cfg["cameras"]["top_tilt_deg"] = 1.0
    else:
        raise ValueError(f"unknown cam_mode: {cam_mode}")

    top_pos = REAL_TOP_POS + rng.uniform(-pos_jit, pos_jit, 3)
    top_tgt = REAL_TOP_TGT + rng.uniform(-tgt_jit, tgt_jit, 3)
    side_pos = REAL_SIDE_POS + rng.uniform(-pos_jit, pos_jit, 3)
    side_tgt = REAL_SIDE_TGT + rng.uniform(-tgt_jit, tgt_jit, 3)

    cfg["cameras"]["top"] = {
        "pos": top_pos.tolist(),
        "xyaxes": look_at_xyaxes(top_pos, top_tgt, REAL_TOP_UP),
        "fovy": float(REAL_TOP_FOVY + rng.uniform(-fovy_jit, fovy_jit)),
    }
    cfg["cameras"]["inspect"] = {
        "pos": side_pos.tolist(),
        "xyaxes": look_at_xyaxes(side_pos, side_tgt, REAL_SIDE_UP),
        "fovy": float(43.4 + rng.uniform(-fovy_jit, fovy_jit)),
    }
    cfg["cameras"]["wrist"] = {
        "fovy": float(70.1 + rng.uniform(-fovy_jit, fovy_jit)),
    }

    # Match measured real follower servo dynamics (from 68-ep Build dataset):
    # real lag minimizes tracking error at 3-4 frames (100-133 ms); static err ~0.4-1.4 deg (p90 ~1-4 deg).
    cfg["robot"]["latency_frames"] = [2, 4]
    cfg["robot"]["backlash_deg"] = [0.4, 2.0] if cam_mode != "low" else [0.2, 0.8]
    cfg["robot"]["zero_offset_deg"] = 1.8 if cam_mode != "low" else 0.5

    # Start pose: 80% near real Build-env home pose, 20% parked home pose
    if rng.random() < real_start_prob:
        hj = 0.04 if cam_mode == "low" else 0.10
        home = REAL_HOME_RAD + rng.uniform(-hj, hj, 6)
        home[5] = float(rng.uniform(0.0, 0.15))  # mostly closed like real start
        cfg["robot"]["home"] = home.tolist()

    return cfg


def paint_real_appearance(env, seed: int) -> None:
    """Recolor yellow Menagerie plastic -> matte off-white and brighten table like real rig."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 9911]))
    m = env.model
    # Off-white 3D-printed PLA with slight lighting/tint variation
    white = np.array([0.89, 0.89, 0.87]) + rng.uniform(-0.05, 0.05, 3)
    white = np.clip(white, 0.72, 0.96)
    for mid in range(m.nmat):
        rgba = m.mat_rgba[mid]
        # Menagerie SO-101 yellow plastic material has high R, high G, low B
        if rgba[0] > 0.65 and rgba[1] > 0.45 and rgba[2] < 0.30:
            m.mat_rgba[mid, :3] = white
    # Also brighten table to white/light-gray like real table
    try:
        tid = m.geom("table").id
        tv = float(rng.uniform(0.72, 0.88))
        m.geom_rgba[tid, :3] = [tv, tv, tv * 0.99]
    except KeyError:
        pass


def project_world_to_pixel(xyz, K: np.ndarray, T_cam_in_world: np.ndarray) -> tuple[int, int] | None:
    """Project a 3D world point (robot-base metres) into a camera pixel (u, v)."""
    R = T_cam_in_world[:3, :3]
    t = T_cam_in_world[:3, 3]
    p_cam = R.T @ (np.asarray(xyz, dtype=np.float64) - t)
    if p_cam[2] <= 1e-4:
        return None
    uvw = K @ p_cam
    return int(round(uvw[0] / uvw[2])), int(round(uvw[1] / uvw[2]))


TOP_HOMOGRAPHY_PATH = ROOT / "configs" / "calibration" / "top_homography_2026-12-05.json"


def calibrated_top_warp(rgb: np.ndarray, path: Path = TOP_HOMOGRAPHY_PATH) -> np.ndarray:
    """Raw 640x480 real Top frame -> canonical 480x480 top-down view with the measured homography (FK touch points,
    RMS 4.6 mm, same grid as world_to_topdown_pixel). The nominal camera model is ~8 cm off on the real rig."""
    h = json.loads(Path(path).read_text())
    n = int(h.get("topdown_size", TOPDOWN_SIZE))
    return cv2.warpPerspective(rgb, np.asarray(h["H_raw_to_topdown"], dtype=np.float64), (n, n))


BUILD68_CORRECTION_PATH = ROOT / "configs" / "calibration" / "real_build68_top_correction.json"


def build68_top_warp(rgb: np.ndarray) -> np.ndarray:
    """Top-down warp for the real Build-env recordings (IntelHack/so101-real-build-68, 2026-12-05 02:00-04:00 CET).

    The top camera sat ~6 cm off its 09:46 calibrated pose while these were recorded (FK grasp points vs. the detected
    picked brick: constant shift, 11 mm median residual). The fitted affine correction is folded into the homography
    so the corrected view is sampled straight from the raw frame (no black borders).

    CONVENTION WARNING (docs/TOPDOWN_CONVENTION.md): the affine was fitted on brick-blob centroids vs FK, so this view
    is effectively the plane ~half a brick above the table, not z=0 like the sim view. Kept unchanged because
    `pi05_real_pp28` was trained on it (eval must match); new datasets must use `topdown_warp`."""
    corr = json.loads(BUILD68_CORRECTION_PATH.read_text())
    h = json.loads(TOP_HOMOGRAPHY_PATH.read_text())
    A = np.vstack([np.asarray(corr["affine_2x3"], dtype=np.float64), [0.0, 0.0, 1.0]])
    n = int(h.get("topdown_size", TOPDOWN_SIZE))
    return cv2.warpPerspective(rgb, A @ np.asarray(h["H_raw_to_topdown"], dtype=np.float64), (n, n))


def build68_markers() -> dict[int, tuple[tuple[int, int], tuple[int, int]]]:
    """Per-episode (source, goal) top-down pixels for the Build-env 'Pick, Place' episodes, in build68_top_warp
    coordinates: source = detected picked brick (first vs last frame), goal = detected landing spot, else the FK
    grasp/release point (consistent after the correction)."""
    corr = json.loads(BUILD68_CORRECTION_PATH.read_text())
    return {int(k): (tuple(v["src"]), tuple(v["dst"])) for k, v in corr["markers"].items()}


def grasp_release_from_gripper(g) -> tuple[int, int] | None:
    """Grasp/release frame indices of a real SO-101 episode from the follower gripper (RANGE_M100_100, 0..100).

    The gripper on this rig only opens to ~23-50, closes onto the brick and stays blocked flat (~10-20), then opens a
    little / closes fully to release. A fixed threshold (the old '>25 then <=25') misses most episodes, so this finds
    the longest flat, above-fully-closed run after the first opening: grasp = its start, release = its end."""
    g = np.convolve(np.asarray(g, dtype=np.float64), np.ones(5) / 5, mode="same")
    lo, hi = np.percentile(g, 5), g.max()
    opened = np.where(g > lo + 0.5 * (hi - lo))[0]
    if not len(opened):
        return None
    w = 9
    ptp = np.array([np.ptp(g[max(0, i - w // 2): i + w // 2 + 1]) for i in range(len(g))])
    held = (g > lo + 4) & (ptp < 2.5) & (np.arange(len(g)) > opened[0]) & (g < hi - 3)
    best, cur, start = (0, 0, 0), 0, 0
    for i, h in enumerate(held):
        if h:
            start = i if cur == 0 else start
            cur += 1
            if cur > best[0]:
                best = (cur, start, i)
        else:
            cur = 0
    return (best[1], best[2]) if best[0] >= 12 else None


def nominal_top_calibration(h: int = 480, w: int = 640, fovy: float = REAL_TOP_FOVY) -> tuple[np.ndarray, np.ndarray]:
    """Return nominal (K, T_cam_in_world) for the real Top D415 camera."""
    f = h / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
    K = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    xy = np.asarray(look_at_xyaxes(REAL_TOP_POS, REAL_TOP_TGT, REAL_TOP_UP), dtype=np.float64)
    right, cam_up = xy[:3], xy[3:]
    # MuJoCo cam_xmat columns are (right, up, -forward); OpenCV/pinhole columns are (right, down, forward)
    fwd = np.cross(cam_up, right)
    fwd /= np.linalg.norm(fwd)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = -cam_up
    T[:3, 2] = fwd
    T[:3, 3] = REAL_TOP_POS
    return K, T


def annotate_top_source_goal(
    img: np.ndarray,
    src_uv: tuple[int, int] | None = None,
    dst_uv: tuple[int, int] | None = None,
) -> np.ndarray:
    """Draw green crosshair at source brick and blue circle at goal bin/plate on top RGB frame."""
    out = img.copy()
    h, w = out.shape[:2]
    if src_uv is not None:
        u, v = int(np.clip(src_uv[0], 0, w - 1)), int(np.clip(src_uv[1], 0, h - 1))
        cv2.drawMarker(out, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 34, 5, cv2.LINE_8)
        cv2.drawMarker(out, (u, v), (30, 255, 65), cv2.MARKER_CROSS, 34, 2, cv2.LINE_8)
    if dst_uv is not None:
        u, v = int(np.clip(dst_uv[0], 0, w - 1)), int(np.clip(dst_uv[1], 0, h - 1))
        cv2.circle(out, (u, v), 22, (0, 0, 0), 6, cv2.LINE_8)
        cv2.circle(out, (u, v), 22, (35, 120, 255), 3, cv2.LINE_8)
    return out


def world_to_topdown_pixel(
    xy,
    *,
    x_range: tuple[float, float] = TOPDOWN_X_RANGE,
    y_range: tuple[float, float] = TOPDOWN_Y_RANGE,
    size: int = TOPDOWN_SIZE,
) -> tuple[int, int]:
    """Map world (x, y) on z=0 table plane -> canonical top-down pixel (u, v) (robot base on right)."""
    x0, x1 = x_range
    y0, y1 = y_range
    u = (x1 - float(xy[0])) / (x1 - x0) * (size - 1)
    v = (float(xy[1]) - y0) / (y1 - y0) * (size - 1)
    return int(round(u)), int(round(v))


# ------------------------------------------------------------------------------------------- top-down convention
# docs/TOPDOWN_CONVENTION.md. Canonical view = table plane z=0; markers = true world xy (see module docstring).
BLOB_PLANE_Z = 0.0096   # an upright DUPLO brick's silhouette centroid ~ the point at half its body height (19.2 mm / 2)


def load_top_camera(path: Path = TOP_CAMERA_PATH):
    """Calibrated real top camera (PlaneCamera: K, R, t) from a calibration json (default: the current rig)."""
    from src.perception.brick_tex3d import PlaneCamera
    return PlaneCamera.from_json(path)


def _topdown_to_world() -> np.ndarray:
    (x0, x1), (y0, y1), n = TOPDOWN_X_RANGE, TOPDOWN_Y_RANGE, TOPDOWN_SIZE
    return np.array([[-(x1 - x0) / (n - 1), 0.0, x1], [0.0, (y1 - y0) / (n - 1), y0], [0.0, 0.0, 1.0]])


def topdown_H_raw(cam, z: float = 0.0) -> np.ndarray:
    """Homography raw image px -> canonical top-down px for the plane z. Use z=0 (the table) for images; that is what
    the sim's `warp_top_down` produces."""
    return np.linalg.inv(_topdown_to_world()) @ np.linalg.inv(cam.H_plane_to_img(z))


def topdown_warp(rgb: np.ndarray, cam) -> np.ndarray:
    """Real raw top frame -> canonical 480x480 top-down view of the TABLE plane (same semantics as sim)."""
    return cv2.warpPerspective(rgb, topdown_H_raw(cam, 0.0), (TOPDOWN_SIZE, TOPDOWN_SIZE))


def camera_from_blob_homography(H_world_to_raw: np.ndarray, size, blob_z: float = BLOB_PLANE_Z, f0: float | None = None):
    """Camera from a homography fitted between brick-blob centroids (raw px) and FK grasp points (world xy).

    Such a fit describes the plane z~blob_z, NOT the table: warping with it directly shifts the table by half a brick's
    lean and puts the brick blobs onto their true xy, unlike sim. The focal length is not observable from one
    homography; by default it is taken from the rig calibration (scaled to `size`) and only the pose is solved."""
    from src.perception.brick_tex3d import PlaneCamera
    if f0 is None:
        rig = json.loads(TOP_CAMERA_PATH.read_text())
        f0 = float(rig["K"][0][0]) * float(size[0]) / float(rig["size"][0])
    return PlaneCamera.from_homography(np.linalg.inv(np.asarray(H_world_to_raw, float)), size=tuple(int(v) for v in size),
                                       f0=f0, fix_f=True, plane_z=blob_z)


def marker_from_raw_blob(uv_raw, cam, blob_z: float = BLOB_PLANE_Z) -> tuple[int, int]:
    """Brick blob centroid in the RAW top image -> marker (top-down px of the brick's true xy)."""
    xy = cam.deproject(np.asarray(uv_raw, float)[None], blob_z)[0]
    return world_to_topdown_pixel(xy)


def marker_from_topdown_blob(uv_topdown, cam, blob_z: float = BLOB_PLANE_Z) -> tuple[int, int]:
    """Brick blob centroid found in a z=0 canonical top-down image -> marker at the brick's true xy (undo half the lean)."""
    p = _topdown_to_world() @ np.array([uv_topdown[0], uv_topdown[1], 1.0])
    raw = cam.project(np.array([[p[0] / p[2], p[1] / p[2], 0.0]]))
    return marker_from_raw_blob(raw[0], cam, blob_z)


def naive_lean_m(xy, z: float, cam) -> np.ndarray:
    """Where a point at height z appears in the z=0 top-down view, minus its true xy (metres, away from the camera)."""
    raw = cam.project(np.array([[xy[0], xy[1], z]]))
    return cam.deproject(raw, 0.0)[0] - np.asarray(xy, float)


def warp_top_down(
    rgb: np.ndarray,
    K: np.ndarray,
    T_cam_in_world: np.ndarray,
    *,
    x_range: tuple[float, float] = TOPDOWN_X_RANGE,
    y_range: tuple[float, float] = TOPDOWN_Y_RANGE,
    size: int = TOPDOWN_SIZE,
) -> np.ndarray:
    """Warp an angled top RGB frame onto the canonical straight-down z=0 table plane."""
    x0, x1 = x_range
    y0, y1 = y_range
    world_pts = np.array(
        [[x1, y0, 0.0], [x0, y0, 0.0], [x0, y1, 0.0], [x1, y1, 0.0]],
        dtype=np.float64,
    )
    R = T_cam_in_world[:3, :3]
    t = T_cam_in_world[:3, 3]
    src_pts = []
    for p in world_pts:
        pc = R.T @ (p - t)
        uvw = K @ pc
        src_pts.append([uvw[0] / uvw[2], uvw[1] / uvw[2]])
    src_pts = np.array(src_pts, dtype=np.float32)
    dst_pts = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(rgb, H, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def render_aligned_cameras(
    env,
    *,
    bg_mode: str = "cutout",
    src_xy=None,
    dst_xy=None,
) -> dict[str, np.ndarray]:
    """Render (top [straight-down 480x480], side [480x640], hand [480x640]) with cutout & source/goal markers."""
    mapping = (("top", "top"), ("side", "inspect"), ("hand", "wrist"))
    out: dict[str, np.ndarray] = {}
    for out_key, sim_cam in mapping:
        env.renderer.update_scene(env.data, camera=sim_cam)
        rgb = env.renderer.render().copy()
        if bg_mode == "cutout" and out_key in ("top", "side"):
            env.renderer.enable_segmentation_rendering()
            try:
                seg = env.renderer.render()
            finally:
                env.renderer.disable_segmentation_rendering()
            # seg[:, :, 1] == -1 is background skybox/void (non-geom)
            rgb[seg[:, :, 1] < 0] = 0
        if out_key == "top":
            top_K, top_T = env.camera_calibration("top")
            rgb = warp_top_down(rgb, top_K, top_T)
            src_uv = world_to_topdown_pixel(src_xy) if src_xy is not None else None
            dst_uv = world_to_topdown_pixel(dst_xy) if dst_xy is not None else None
            if src_uv is not None or dst_uv is not None:
                rgb = annotate_top_source_goal(rgb, src_uv=src_uv, dst_uv=dst_uv)
        if out_key == "hand":
            sigma = float(env.cfg.get("hand_blur_sigma", 0.0))
            if sigma > 0.0:
                rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
        out[out_key] = rgb
    return out
