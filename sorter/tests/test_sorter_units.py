"""Unit checks of the sorter's decision rule, site settings, calibration maths and refit split (no simulation)."""
import copy

import cv2
import numpy as np
import pytest

from src.sorter import anomaly
from src.sorter import calibrate as cal

NAMES = ['circle', 'cross', 'good', 'mark']


def view(cls, conf, score, camera='inspect'):
    probs = np.full(len(NAMES), (1 - conf) / (len(NAMES) - 1))
    probs[NAMES.index(cls)] = conf
    return cls, conf, score, probs, None, camera


@pytest.mark.parametrize('views, expected, by', [
    ([view('good', .99, .55), view('good', 1., .52), view('good', .95, .45)], 'good', 'both'),  # band, classifier sure
    ([view('good', .99, .3), view('good', .9, .2)], 'good', 'patchcore'),                       # PatchCore clean
    ([view('cross', .99, .7), view('good', .9, .4)], 'cross', 'classifier'),                    # classifier sure of a defect
    ([view('good', .97, .85), view('good', .99, .5)], 'unsure', 'patchcore'),                   # the two disagree
    ([view('mark', .7, .65), view('good', .99, .5)], 'mark', 'both'),                           # both lean to a defect
    ([view('good', .99, .7), view('good', .99, .3)], 'unsure', 'both'),                         # above high: no clearing
    ([view('good', .6, .9), view('good', .99, .3)], 'cross', 'both'),                           # PatchCore sure, classifier unsure
    ([view('good', .99, .3, 'wrist')], None, None),                                             # no station view
])
def test_vote(views, expected, by):
    decision, signal = anomaly.vote(views, NAMES)
    assert decision == expected
    if decision is not None:
        assert set(signal) == {'label', 'score', 'region', 'mark', 'decided_by'} and signal['label'] == decision
        assert signal['decided_by'] == by


def test_vote_unsure_names_no_mark():
    _, signal = anomaly.vote([view('good', .97, .85)], NAMES)
    assert signal['mark'] is None


def test_board_origin_is_image_top_left():
    """The sheet marks the origin at the image's top-left corner, x right, y down: OpenCV's board frame."""
    img = cal.board_image(px_per_m=4000, margin_m=0)  # 4 px per mm
    corners, ids, _, _ = cv2.aruco.CharucoDetector(cal.board()).detectBoard(img)
    obj = cal.board().getChessboardCorners()
    pix = np.asarray(corners).reshape(-1, 2) / 4 / 1000
    assert np.allclose(pix, obj[ids.ravel(), :2], atol=0.0005)


def test_config_pose_round_trip():
    cam = {'pos': [0.5373, -0.21, 0.6162], 'xyaxes': [0.2313, 0.9725, 0.0282, -0.8763, 0.1957, 0.4403], 'fovy': 43.4}
    T = cal.from_config(cam)
    back = cal.from_config(cal.to_config(T, 43.4))
    assert cal.pose_error(T, back)[0] < 1e-4 and cal.pose_error(T, back)[1] < 0.01
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6)


def test_board_frame_lies_flat():
    T = cal.base_from_board(0.1, 0.2, 30)
    assert np.allclose(T[:3, 2], [0, 0, -1]) and np.isclose(np.linalg.det(T[:3, :3]), 1)
    assert np.allclose(T[:3, 0], [np.cos(np.radians(30)), np.sin(np.radians(30)), 0])


def test_site_apply(tmp_path):
    from src.sorter import pipeline, site
    saved = (copy.deepcopy(pipeline.HUES), copy.deepcopy(pipeline.BIN_FOR), pipeline.HUE_TOL,
             anomaly.PC_SURE, anomaly.PC_HIGH, anomaly.PC_LOW)
    try:
        site.apply(site.SITE)
        assert pipeline.BIN_FOR == {'good': 'bin_good', 'circle': 'bin_structural'}
        assert pipeline.HUES['bin_reject'] == 275 and pipeline.HUE_TOL == 12
        bad = tmp_path / 'bad.yaml'
        bad.write_text('thresholds: {patchcore: {sure: 0.8, high: 0.45, low: 0.4}}\n')
        with pytest.raises(ValueError):
            site.apply(bad)
    finally:
        pipeline.HUES.clear(), pipeline.HUES.update(saved[0])
        pipeline.BIN_FOR.clear(), pipeline.BIN_FOR.update(saved[1])
        pipeline.HUE_TOL, anomaly.PC_SURE, anomaly.PC_HIGH, anomaly.PC_LOW = saved[2:]


def test_refit_split_keeps_bricks_together(tmp_path):
    from src.sorter import refit
    for k in range(10):
        for v in range(4):
            (tmp_path / 'good').mkdir(exist_ok=True)
            (tmp_path / 'good' / f'seed1_brick_{k}_{v}.jpg').write_bytes(b'')
    (tmp_path / 'hidden').mkdir()
    (tmp_path / 'hidden' / 'seed1_brick_9_0.jpg').write_bytes(b'')
    (tmp_path / 'cross').mkdir()
    (tmp_path / 'cross' / 'seed2_brick_0_0.jpg').write_bytes(b'')
    fit, val, marked = refit.split(tmp_path)
    assert {refit.brick_of(p) for p in fit}.isdisjoint({refit.brick_of(p) for p in val})
    assert len(fit) + len(val) == 40 and len(val) == 8
    assert [p.parent.name for p in marked] == ['cross']


def test_site_sure_auto_reads_refit(tmp_path):
    import json
    from src.sorter import site
    saved = (anomaly.PC_SURE, anomaly.PC_HIGH, anomaly.PC_LOW)
    try:
        (tmp_path / 'm/patchcore').mkdir(parents=True)
        (tmp_path / 'm/patchcore/refit.json').write_text(json.dumps({'suggested_sure': 0.7}))
        cfg = tmp_path / 'site.yaml'
        cfg.write_text(f"models: {tmp_path / 'm'}\nthresholds: {{patchcore: {{sure: auto, high: 0.6, low: 0.4}}}}\n")
        site.apply(cfg)
        assert anomaly.PC_SURE == 0.7
    finally:
        anomaly.PC_SURE, anomaly.PC_HIGH, anomaly.PC_LOW = saved


def test_site_decider_auto(tmp_path):
    import json
    from src.sorter import pipeline, site
    saved = pipeline.DECIDER
    try:
        cfg = tmp_path / 'site.yaml'
        cfg.write_text(f"models: {tmp_path / 'm'}\ndecider: auto\n")
        site.apply(cfg)
        assert pipeline.DECIDER == 'classifier'          # no refit yet: the classifier decides, Anomalib logs
        (tmp_path / 'm/patchcore').mkdir(parents=True)
        (tmp_path / 'm/patchcore/refit.json').write_text(json.dumps({'suggested_sure': 0.75}))
        site.apply(cfg)
        assert pipeline.DECIDER == 'anomalib'
    finally:
        pipeline.DECIDER = saved


def test_classifier_clears_up_to_sure_when_set():
    saved = anomaly.CLS_CLEARS
    try:
        views = [view('good', .99, .7), view('good', .99, .3)]
        anomaly.CLS_CLEARS = 'high'
        assert anomaly.vote(views, NAMES)[0] == 'unsure'
        anomaly.CLS_CLEARS = 'sure'
        assert anomaly.vote(views, NAMES)[0] == 'good'
    finally:
        anomaly.CLS_CLEARS = saved


def test_profiled_grasp_goes_low_and_towards_the_tall_end():
    from src.sorter import pipeline
    # a curved 2x2 seen from above: its top falls from 28.8 mm (the tall end, -x) to 6 mm at +x; footprint 32 mm
    xs, ys = np.meshgrid(np.linspace(-.015, .015, 16), np.linspace(-.015, .015, 16))
    z = np.where(xs < 0, .0288, .0288 - xs / .0159 * (.0288 - .006))
    node = {'pos_3d': np.array([.2, 0., .0144]), 'size_3d': np.array([.0318, .0318, .0288]), 'top_z': .0288, 'yaw': 0.,
            'points': np.c_[xs.ravel() + .2, ys.ravel(), z.ravel()]}
    saved = pipeline.PROFILED_GRASP
    try:
        pipeline.PROFILED_GRASP = 'centre'
        assert np.isclose(pipeline.grasp_height(node), .0288 - pipeline.GRASP_BELOW_TOP)
        pipeline.PROFILED_GRASP = 'low_tall'
        assert np.isclose(pipeline.grasp_height(node), .007)          # 7 mm above the table
        assert pipeline.tall_side(node) == -1                          # the tall end lies towards -x
    finally:
        pipeline.PROFILED_GRASP = saved


def test_true_pose_node_says_its_shape():
    from src.sorter import pipeline
    node = {'pos_3d': np.array([.2, 0., .0144]), 'size_3d': np.array([.0318, .0318, .0288]), 'top_z': .0288, 'yaw': 0.,
            'profiled': True, 'tall': -1}   # as src/sorter/demos.py builds it for a slope (no depth points)
    assert pipeline.profiled(node) and pipeline.tall_side(node) == -1
    assert np.isclose(pipeline.grasp_height(node), .007)


def test_main_skill_marks_target_and_box():
    """The adapter for main's VLA (src/sorter/main_vla.py): main's 25-value state, and the canonical top view with the
    crosshair on the surveyed brick. Only the conditioning, no model."""
    from types import SimpleNamespace
    from src.common import config
    from src.perception.canonical_view import CanonicalView, PolicyConditioning
    from src.sorter.main_vla import MainSkill
    from src.sorter.scenes import SceneEnv
    env = SceneEnv(dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
    env.reset(seed=98002)
    skill = MainSkill.__new__(MainSkill)
    skill.cond, skill.box = PolicyConditioning(CanonicalView(**config()['canonical_view'])), 'bin_good'
    brick = env.rnd.bricks[0]
    node = {'pos_3d': env.brick_position(brick.name), 'yaw': .3, 'size_3d': np.asarray(brick.size, float)}
    sorter = SimpleNamespace(bins={'bin_good': {'pos_3d': env.bin_position('bin_good')}})
    skill.condition(sorter, node=node)
    obs = skill.observation(env)
    state = obs['observation.state']
    assert state.shape == (25,)
    assert np.allclose(state[18:21], node['pos_3d'], atol=1e-5) and np.allclose(state[22:], sorter.bins['bin_good']['pos_3d'], atol=1e-5)
    top = obs['observation.images.top']
    x, y = np.rint(skill.cond.view.pixel(node['pos_3d'][:2])).astype(int)
    assert top.shape == (256, 256, 3) and tuple(top[y, x]) == (30, 255, 65)  # the green crosshair's centre
