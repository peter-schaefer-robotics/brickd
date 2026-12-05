"""Tests for robust RGB-D localization, MSAA-safe rendering, and data-gen localization gate."""
import numpy as np
import pytest
from src.perception.detector import Detection, GTDetector
from src.perception.scene_graph import SceneGraph, filter_mask, filter_points, obb
from src.sim.env import SO101Env
from src.sim.ik_teacher import Teacher


def test_obb_robust_to_two_percent_spatial_outliers():
    rng = np.random.default_rng(7)
    clean = np.c_[
        rng.uniform(0.20, 0.2318, 500),
        rng.uniform(-0.0159, 0.0159, 500),
        np.full(500, 0.0237),
    ]
    # 2% contaminated points ~120 mm away (mirrors MSAA-blended silhouette hits).
    outliers = np.c_[
        rng.uniform(0.32, 0.35, 10),
        rng.uniform(0.08, 0.11, 10),
        np.full(10, 0.0237),
    ]
    pos, size, _, _, _ = obb(
        np.vstack([clean, outliers]),
        0.0,
        expected_sizes=((0.0318, 0.0318), (0.0636, 0.0318)),
        max_radius=0.055,
    )
    gt_center = np.array([0.2159, 0.0])
    assert np.linalg.norm(pos[:2] - gt_center) < 0.002
    assert np.all(size[:2] < 0.040)


def test_filter_points_rejects_high_z_occluder_outliers():
    rng = np.random.default_rng(11)
    brick_pts = np.c_[
        rng.uniform(0.18, 0.2118, 400),
        rng.uniform(-0.0159, 0.0159, 400),
        rng.normal(0.0237, 0.0005, 400),
    ]
    arm_pts = np.c_[
        rng.uniform(0.18, 0.2118, 25),
        rng.uniform(-0.0159, 0.0159, 25),
        rng.uniform(0.075, 0.095, 25),
    ]
    filtered = filter_points(np.vstack([brick_pts, arm_pts]), 0.0, max_height=0.095)
    assert filtered[:, 2].max() < 0.045


def test_filter_mask_drops_distant_disconnected_islands():
    mask = np.zeros((240, 320), dtype=bool)
    mask[100:124, 140:164] = True  # 576 px main brick
    mask[20:24, 20:26] = True      # 24 px distant MSAA island
    mask[200:203, 280:285] = True  # 15 px distant MSAA island
    clean, stats = filter_mask(mask)
    assert stats['components'] == 3
    assert stats['kept_pixels'] == 576
    assert stats['dropped_pixels'] == 39
    assert not clean[20:24, 20:26].any()
    assert not clean[200:203, 280:285].any()


def test_env_disables_offscreen_msaa_and_seed_91000_localization():
    e = SO101Env(dr_profile='nominal', held_out=True, wrist_color_mode='rgb')
    try:
        e.reset(seed=91000, options={'task': 2, 'brick_count': 6})
        assert e.model.vis.quality.offsamples == 0
        rgb, depth, seg, K, T = e.camera('top')
        normal = e.rnd.table_rotation[:, 2]
        dets = GTDetector(e.model).detect(seg)
        graph = SceneGraph(e.cfg['brick']['height_reject']).update(
            dets, depth, K, T, lambda xy: -np.dot(normal[:2], xy) / normal[2]
        )
        by_src = {n['source_id']: n for n in graph['nodes'].values()}
        for b in e.rnd.bricks:
            node = by_src[b.name]
            err_mm = np.linalg.norm(e.brick_position(b.name)[:2] - node['pos_3d'][:2]) * 1000
            assert err_mm < 10.0, f'{b.name} localization error {err_mm:.1f}mm'
            assert 'visibility' in node
        # Which brick the parked arm occludes depends on the top-camera pose (real kit pose),
        # so only check that the visibility report is well-formed.
        assert all(isinstance(n['visibility']['occluded'], bool) for n in by_src.values())
    finally:
        e.close()


def test_teacher_localization_accuracy_gate_rejects_bad_estimate():
    e = SO101Env(dr_profile='nominal', held_out=True, wrist_color_mode='rgb')
    try:
        obs, _ = e.reset(seed=91000, options={'task': 2, 'brick_count': 6})
        # Any real RGB-D estimate has some error; a 0.05 mm gate must reject it immediately.
        teacher = Teacher(e, max_localization_error_m=0.00005)
        brick_3 = next(b for b in e.rnd.bricks if b.name == 'brick_3')
        res = teacher.run(obs, record=True, task=2, brick=brick_3)
        assert not res.success
        assert 'localization error' in res.reason
        assert res.localization_error_mm is not None and res.localization_error_mm > 0.05
    finally:
        e.close()
