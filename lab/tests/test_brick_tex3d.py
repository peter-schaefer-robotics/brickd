import cv2
import numpy as np
import pytest

from src.perception.brick_tex3d import (BoxFit, Det, PlaneCamera, TextureBank, Tracker3D, colour_name,
                                        fit_top_face, rectify)
from src.sim.real_align import nominal_top_calibration


def _camera():
    K, T = nominal_top_calibration()
    R, t = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    P = K @ np.hstack([R, t[:, None]])
    H_world_to_img = P[:, [0, 1, 3]]
    return PlaneCamera.from_homography(np.linalg.inv(H_world_to_img)), T[:3, 3], K


def _render(cam, xy, yaw, L, W, h):
    box = BoxFit(np.array(xy, float), yaw, L, W, h, np.zeros(2), 1.0)
    pts = np.vstack([box.corners(), box.corners(0.0)])
    uv = cam.project(pts)
    hull = cv2.convexHull(np.round(uv * 8).astype(np.int32))
    m = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=3)
    return m.astype(bool), box


def test_camera_from_homography_recovers_pose():
    cam, C_true, K = _camera()
    assert cam.rms_px < 0.05
    assert np.linalg.norm(cam.C - C_true) < 1e-3
    assert abs(cam.K[0, 0] - K[0, 0]) < 1.0


@pytest.mark.parametrize("xy,yaw,L,W", [((0.30, 0.00), 0.4, 0.0636, 0.0318), ((0.15, -0.15), -1.1, 0.0318, 0.0318),
                                        ((0.40, 0.15), 0.0, 0.0636, 0.0318)])
def test_top_face_fit_removes_side_faces(xy, yaw, L, W):
    cam, _, _ = _camera()
    mask, _ = _render(cam, xy, yaw, L, W, 0.0192)
    fit = fit_top_face(mask, cam)
    assert np.linalg.norm(fit.xy - xy) < 0.003          # height-aware top face centre within 3 mm
    assert np.linalg.norm(fit.xy - xy) <= np.linalg.norm(fit.xy_naive - xy) + 5e-4   # never worse than z=0 centroid
    assert abs(fit.L - L) < 0.004 and abs(fit.W - W) < 0.004
    if abs(L - W) > 0.01:
        dyaw = (fit.yaw - yaw + np.pi / 2) % np.pi - np.pi / 2
        assert abs(dyaw) < np.deg2rad(4)


def test_rectify_and_bank_fuse_top_face():
    cam, _, _ = _camera()
    mask, box = _render(cam, (0.3, 0.0), 0.3, 0.0636, 0.0318, 0.0192)
    img = np.zeros((480, 640, 3), np.uint8)
    img[mask] = (200, 30, 30)
    views = rectify(img, mask, cam, box)
    kinds = {v.kind for v in views}
    assert "top" in kinds and kinds & {"long", "short"}
    top = next(v for v in views if v.kind == "top")
    assert top.coverage > 0.95 and abs(top.tex.shape[1] / top.tex.shape[0] - 2.0) < 0.1
    bank = TextureBank()
    for v in views:
        bank.add(v)
    assert bank.fused("top").mean(axis=(0, 1))[0] > 150


def test_tracker_keeps_id_and_reidentifies_carried_brick():
    def det(x, y, c="red", L=0.0636):
        return Det(BoxFit(np.array([x, y]), 0.0, L, 0.0318, 0.0192, np.array([x, y]), 1.0), c, 0.0, 0.5)
    tr = Tracker3D()
    a = tr.update(0, [det(0.2, 0.0), det(0.3, 0.1, "blue")])
    ida = a[0][0].id
    tr.update(1, [det(0.202, 0.001), det(0.3, 0.1, "blue")])
    for f in range(2, 30):                                # red brick carried away, hidden by the gripper
        tr.update(f, [det(0.3, 0.1, "blue")])
    p = tr.update(30, [det(0.1, -0.15), det(0.3, 0.1, "blue")])
    red = next(t for t, d in p if d.colour == "red")
    assert red.id == ida and red.reids and red.reids[0][1] > 0.15
    assert len(tr.tracks) == 2


def test_colour_name():
    assert colour_name(np.array([[200, 20, 20]] * 20))[0] == "red"
    assert colour_name(np.array([[20, 160, 190]] * 20))[0] == "cyan"
    assert colour_name(np.array([[20, 90, 210]] * 20))[0] == "blue"
    assert colour_name(np.array([[240, 110, 15]] * 20))[0] == "orange"


def test_carry_keeps_id_through_colour_flip_and_ignores_lost_tracks():
    def det(x, y, c="red", L=0.0318):
        return Det(BoxFit(np.array([x, y]), 0.0, L, 0.0318, 0.0192, np.array([x, y]), 1.0), c, 0.0, 0.5)
    tr = Tracker3D()
    first = tr.update(0, [det(0.2, 0.0), det(0.3, 0.1, "orange")])
    picked = next(t for t, d in first if d.box.xy[0] == 0.2)
    assert tr.attach(1, np.array([0.205, 0.0])) is picked
    for f in range(2, 20):
        tr.update(f, [det(0.3, 0.1, "orange")])          # picked brick hidden in the gripper
    d = det(0.05, -0.2, "orange")                       # placed on a plate, now reads orange
    assert tr.place(20, d) is picked
    pairs = tr.update(20, [d, det(0.3, 0.1, "orange")], forced=[(picked, d)])
    assert next(t for t, dd in pairs if dd is d) is picked
    assert picked.carries and picked.carries[0][2] > 0.2 and len(tr.tracks) == 2


def test_register_to_recovers_shift():
    from src.perception.brick_tex3d import register_to
    rng = np.random.default_rng(0)
    ref = cv2.GaussianBlur((rng.random((60, 90, 3)) * 255).astype(np.uint8), (7, 7), 0)
    moved = cv2.warpAffine(ref, np.float32([[1, 0, 2.5], [0, 1, -1.5]]), (90, 60), borderMode=cv2.BORDER_REPLICATE)
    back = register_to(moved, ref)
    inner = (slice(8, -8), slice(8, -8))
    assert np.abs(back[inner].astype(float) - ref[inner]).mean() < 0.4 * np.abs(moved[inner].astype(float) - ref[inner]).mean()
