"""Top-down convention (docs/TOPDOWN_CONVENTION.md): canonical view = table plane z=0, markers = true world xy."""
import json

import cv2
import numpy as np

from src.perception.brick_tex3d import BoxFit, DUPLO_H
from src.sim.real_align import (BLOB_PLANE_Z, REAL_TOP_POS, TOP_CAMERA_PATH, TOPDOWN_SIZE, camera_from_blob_homography,
                                load_top_camera, marker_from_raw_blob, marker_from_topdown_blob, naive_lean_m,
                                nominal_top_calibration, rad_from_m100, topdown_H_raw, world_to_topdown_pixel)

GRID = [(x, y) for x in np.linspace(0.12, 0.42, 6) for y in np.linspace(-0.22, 0.18, 6)]


def _apply(H, uv):
    p = H @ np.array([uv[0], uv[1], 1.0])
    return p[:2] / p[2]


def test_topdown_H_maps_table_points_like_sim():
    cam = load_top_camera()
    H = topdown_H_raw(cam, 0.0)
    for xy in GRID:
        raw = cam.project(np.array([[*xy, 0.0]]))[0]
        assert np.linalg.norm(_apply(H, raw) - world_to_topdown_pixel(xy)) < 1.0


def test_blob_homography_is_not_the_table_and_the_fix():
    cam = load_top_camera()
    # what prep scripts do: homography between brick-blob centroids (~half a brick up) and FK xy
    W = np.float32(GRID)
    P = np.float32([cam.project(np.array([[*xy, BLOB_PLANE_Z]]))[0] for xy in GRID])
    H_w2r, _ = cv2.findHomography(W, P)
    x0, x1, y0, y1, n = 0.0, 0.48, -0.26, 0.22, TOPDOWN_SIZE
    W2T = np.array([[-(n - 1) / (x1 - x0), 0, x1 * (n - 1) / (x1 - x0)], [0, (n - 1) / (y1 - y0), -y0 * (n - 1) / (y1 - y0)], [0, 0, 1]])
    naive_H = W2T @ np.linalg.inv(H_w2r)
    errs_naive = [np.linalg.norm(_apply(naive_H, cam.project(np.array([[*xy, 0.0]]))[0]) - world_to_topdown_pixel(xy)) for xy in GRID]
    assert max(errs_naive) > 4.0                        # the table is shifted by half a lean: the bug
    fixed = camera_from_blob_homography(H_w2r, cam.size)
    Hf = topdown_H_raw(fixed, 0.0)
    errs = [np.linalg.norm(_apply(Hf, cam.project(np.array([[*xy, 0.0]]))[0]) - world_to_topdown_pixel(xy)) for xy in GRID]
    assert max(errs) < 2.0
    for xy, uv in zip(GRID, P):                         # markers from raw blobs land on the true xy
        assert np.linalg.norm(np.subtract(marker_from_raw_blob(uv, fixed), world_to_topdown_pixel(xy))) <= 1.5


def test_marker_from_topdown_blob_undoes_half_the_lean():
    cam = load_top_camera()
    H = topdown_H_raw(cam, 0.0)
    for xy in [(0.2, 0.0), (0.25, -0.2), (0.4, 0.15)]:
        box = BoxFit(np.array(xy), 0.3, 0.0318, 0.0318, DUPLO_H, np.zeros(2), 1.0)
        uv = cam.project(np.vstack([box.corners(), box.corners(0.0)]))
        m = np.zeros((cam.size[1], cam.size[0]), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        td = cv2.warpPerspective(m, H, (TOPDOWN_SIZE, TOPDOWN_SIZE), flags=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(td)
        blob = (xs.mean(), ys.mean())
        truth = np.array(world_to_topdown_pixel(xy))
        assert np.linalg.norm(np.subtract(blob, truth)) > 4.0      # leaned blob centroid is off
        assert np.linalg.norm(np.subtract(marker_from_topdown_blob(blob, cam), truth)) < 3.0
        assert np.linalg.norm(naive_lean_m(xy, DUPLO_H, cam)) > 0.010


def test_sim_top_camera_follows_calibration_and_covers_window():
    c = json.loads(TOP_CAMERA_PATH.read_text())
    assert np.allclose(REAL_TOP_POS, c["C_world"])
    K, T = nominal_top_calibration()                    # sim 640x480 render with the calibrated pose / fovy
    R, t = T[:3, :3], T[:3, 3]
    for xy in [(0.0, -0.26), (0.48, -0.26), (0.48, 0.22), (0.0, 0.22)]:
        pc = R.T @ (np.array([*xy, 0.0]) - t)
        u, v, w = K @ pc
        assert w > 0 and 0 <= u / w < 640 and 0 <= v / w < 480, xy


def test_rad_from_m100_uses_recording_calibration():
    a = np.array([10.0, -20.0, 30.0, 5.0, 0.0, 20.0])
    old = rad_from_m100(a)
    new = rad_from_m100(a, "configs/calibration/follower_arm_2026-12-05_1412.json")
    assert np.abs(np.rad2deg(new - old)).max() > 1.0
