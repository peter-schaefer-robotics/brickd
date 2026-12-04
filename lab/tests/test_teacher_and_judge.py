"""4-fold square yaw, varied layouts, min-jerk teacher, quality judge, flex gripper, training recipe."""
import json

import numpy as np
import pytest

from src.common import config
from src.data.quality import JudgeConfig, Trace, judge, phases
from src.perception.canonical_view import PolicyConditioning, target_yaw
from src.perception.scene_graph import canonical_yaw, obb, xy_gap, yaw_symmetry
from src.sim.ik_teacher import blended_polyline, min_jerk

SIZES = ((0.0318, 0.0318), (0.0636, 0.0318))


def top_face(size, yaw, center=(0.22, 0.03), seed=0, n=700, noise=0.0008):
    rng = np.random.default_rng(seed)
    local = np.c_[rng.uniform(-size[0] / 2, size[0] / 2, n), rng.uniform(-size[1] / 2, size[1] / 2, n)]
    c, s = np.cos(yaw), np.sin(yaw)
    xy = local @ np.array([[c, s], [-s, c]]) + center + rng.normal(0, noise, (n, 2))
    return np.c_[xy, np.full(n, 0.0237) + rng.normal(0, 0.0005, n)]


def angle_error(a, b, period):
    return abs((a - b + period / 2) % period - period / 2)


@pytest.mark.parametrize('yaw', [0.0, 0.2, 0.6, 0.78, -0.77, 1.3, 2.9, -2.2])
def test_square_obb_yaw_is_four_fold_and_accurate(yaw):
    _, size, est, _, _ = obb(top_face(SIZES[0], yaw, seed=int(abs(yaw) * 100)), 0.0, expected_sizes=SIZES)
    assert yaw_symmetry(size) == 4
    assert -np.pi / 4 <= canonical_yaw(est, 4) < np.pi / 4
    assert np.degrees(angle_error(est, yaw, np.pi / 2)) < 3.0


@pytest.mark.parametrize('yaw', [0.1, 0.9, 1.57, -1.2, 2.6])
def test_oblong_obb_keeps_two_fold_yaw(yaw):
    _, size, est, _, _ = obb(top_face(SIZES[1], yaw, seed=3), 0.0, expected_sizes=SIZES)
    assert yaw_symmetry(size) == 2
    assert np.degrees(angle_error(est, yaw, np.pi)) < 2.0


def test_state_yaw_wraps_by_symmetry():
    square = {'pos_3d': np.array([.2, 0, .012]), 'size_3d': np.array([.0318, .0318, .0237]), 'yaw': 1.2}
    oblong = {'pos_3d': np.array([.2, 0, .012]), 'size_3d': np.array([.0636, .0318, .0237]), 'yaw': 2.0}
    assert np.isclose(target_yaw(square), 1.2 - np.pi / 2)
    assert np.isclose(target_yaw(oblong), 2.0 - np.pi)
    for yaw in np.linspace(-np.pi, np.pi, 41):
        assert -np.pi / 4 <= target_yaw({**square, 'yaw': yaw}) < np.pi / 4
        assert -np.pi / 2 <= target_yaw({**oblong, 'yaw': yaw}) < np.pi / 2
    cond = PolicyConditioning()
    cond.select({'nodes': {'b': square}, 'bins': {}}, 'b')
    state = cond.prepare({'observation.state': np.zeros(18, np.float32)})['observation.state']
    assert np.isclose(state[-4], 1.2 - np.pi / 2, atol=1e-6)


def test_scatter_layout_is_balanced_jittered_and_clear(tmp_path):
    from src.sim.randomizer import Randomizer
    x = tmp_path / 'source.xml'
    x.write_text('<mujoco><compiler meshdir="assets"/><option/><worldbody><body><camera name="wrist_cam" pos="0 0 0"/>'
                 '</body></worldbody><actuator/></mujoco>')
    cfg = config(); b = cfg['brick']
    slots = np.array([[sx, sy] for sx in b['scatter_x'] for sy in b['scatter_y']])
    oblong_yaws, offsets = [], []
    for seed in range(40):
        rnd = Randomizer(cfg, seed, 'nominal')
        rnd.build(x, 2, brick_count=6)
        bricks = rnd.bricks
        assert sum(br.size[0] > .05 for br in bricks) == 3
        nodes = [{'pos_3d': br.pos, 'size_3d': br.size, 'yaw': br.yaw} for br in bricks]
        for i in range(6):
            for j in range(i + 1, 6):
                assert xy_gap(nodes[i], nodes[j]) >= b['min_clearance'] - 1e-6
        for br in bricks:
            offsets.append(np.min(np.linalg.norm(slots - br.pos[:2], axis=1)))
            if br.size[0] > .05:
                oblong_yaws.append(canonical_yaw(br.yaw, 2))
    assert max(offsets) > 0.008                       # wider than the legacy +-2 mm jitter
    assert max(offsets) <= np.hypot(b['scatter_jitter'], b['scatter_jitter']) + 1e-6
    spread = np.abs(np.asarray(oblong_yaws))
    assert spread.min() < 0.4 and spread.max() > 1.2   # 2x4 rotation actually covered


def test_min_jerk_and_blended_path():
    s = min_jerk(30)
    assert np.isclose(s[-1], 1) and np.all(np.diff(s) > 0)
    v = np.diff(np.r_[0, s])
    assert v[0] < v[14] and v[-1] < v[14]              # starts and ends slowly
    pts = blended_polyline([[0, 0, 0], [0, 0, .1], [.2, 0, .1], [.2, 0, .05]], radius=.02)
    assert np.allclose(pts[0], 0) and np.allclose(pts[-1], [.2, 0, .05])
    assert np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1)) <= .0021
    assert pts[:, 2].max() <= .1 + 1e-9               # corner cutting never overshoots


def synthetic_trace(stall_s: float = 0.0, oscillate: bool = False, fps: float = 30.0) -> Trace:
    """Approach -> close -> lift -> transport -> release; optional dead hold / jitter near the target."""
    seg = []

    def line(a, b, n):
        s = min_jerk(n)
        return [np.asarray(a) + k * (np.asarray(b) - np.asarray(a)) for k in s]

    target = np.array([.22, .03, .012])
    seg += [(p, .45) for p in line([.15, -.12, .15], target + [0, 0, .055], 45)]
    hold_pos = target + [0, 0, .055]
    for k in range(int(stall_s * fps)):
        jitter = (np.array([.0025, 0, 0]) * np.sin(k * 2 * np.pi / 6)) if oscillate else 0
        seg.append((hold_pos + jitter, .45))
    seg += [(p, .45) for p in line(hold_pos, target + [0, 0, .004], 20)]
    seg += [(target + [0, 0, .004], .45 - k * .1) for k in range(6)]
    seg += [(target + [0, 0, .004], -.13)] * 6
    seg += [(p, -.13) for p in line(target + [0, 0, .004], target + [0, 0, .06], 15)]
    seg += [(p, -.13) for p in line(target + [0, 0, .06], [.23, -.165, .09], 45)]
    seg += [(np.array([.23, -.165, .09]), -.13 + k * .1) for k in range(9)]
    seg += [(p, .85) for p in line([.23, -.165, .09], [.23, -.165, .14], 12)]
    tcp = np.array([p for p, _ in seg]); grip = np.array([g for _, g in seg])
    n = len(tcp)
    # Joint proxy: a smooth function of TCP so joint-space metrics see the same timing.
    q = np.c_[tcp[:, 0] * 3, tcp[:, 1] * 3, tcp[:, 2] * 5, tcp[:, 0] + tcp[:, 2], tcp[:, 1], grip]
    return Trace(fps=fps, q=q, action=q.copy(), tcp=tcp, gripper_open=.85, gripper_closed=-.13,
                 target_xyz0=target, bin_pos=np.array([.23, -.165, 0.]), bin_half=np.array([.078, .055]))


def test_judge_rejects_stall_and_oscillation_but_passes_decisive_demo():
    cfg = JudgeConfig(reference_phase_s={'approach': 2.2, 'grasp': .6, 'transport': 1.6, 'release': .7})
    smooth = judge(synthetic_trace(), cfg)
    stalled = judge(synthetic_trace(stall_s=1.6), cfg)
    jitter = judge(synthetic_trace(stall_s=1.6, oscillate=True), cfg)
    assert not smooth['rejected'], smooth['reject_reasons']
    assert smooth['metrics']['dead_hold_s'] < .2 and smooth['metrics']['fumbles'] == 0
    assert stalled['rejected'] and any('dead_hold_s' in r for r in stalled['reject_reasons'])
    assert stalled['metrics']['dead_hold_s'] > 1.0
    assert jitter['metrics']['oscillation_s'] > .5
    assert smooth['score'] > stalled['score'] and smooth['score'] > jitter['score']
    ph = phases(synthetic_trace())
    assert ph['close'] is not None and ph['lift'] > ph['close'] and ph['release'] > ph['lift']
    w = np.asarray(stalled['chunk_weights'])
    assert len(w) == len(synthetic_trace(stall_s=1.6).q) and w[50:70].max() == 0 and w.max() > 0


def test_judge_counts_fumbles():
    t = synthetic_trace()
    regrasp = t.action.copy()
    close = phases(t)['close']
    regrasp[close + 3:close + 9, 5] = .45                # re-open and close again before lifting
    t.action = regrasp
    assert judge(t)['metrics']['fumbles'] >= 1


@pytest.fixture(scope='module')
def teacher_runs():
    pytest.importorskip('mujoco')
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher
    e = SO101Env(dr_profile='nominal', render=False)
    out = []
    try:
        for slot in range(6):
            obs, _ = e.reset(seed=2000, options={'task': 2, 'brick_count': 6})
            brick = next(b for b in e.rnd.bricks if e.rnd.scatter_slots[b.name] == slot)
            out.append(Teacher(e).run(obs, record=True, task=2, brick=brick))
    finally:
        e.close()
    return out


def test_teacher_is_successful_smooth_and_decisive(teacher_runs):
    ok = [r for r in teacher_runs if r.success]
    assert len(ok) >= 5, [r.reason for r in teacher_runs]
    for r in ok:
        m = r.quality['metrics']
        assert not r.quality['rejected'], r.quality['reject_reasons']
        assert m['dead_hold_s'] < .4 and m['idle_fraction'] < .05
        assert len(r.frames) < 240
        actions = np.array([f['action'] for f in r.frames])
        same = np.all(np.isclose(actions[1:], actions[:-1], atol=1e-6), axis=1)
        longest = max((len(run) for run in ''.join('1' if v else '0' for v in same).split('0')), default=0)
        assert longest < 8                              # no fixed 22/35/25-frame dead holds
        assert r.grasp_yaw is not None and r.state_yaw is not None
        if not r.yaw_flip:
            symmetry = 4 if r.quality['metrics'].get('oblong') is False else 2
            period = np.pi / 2 if symmetry == 4 else np.pi
            assert angle_error(r.grasp_yaw, r.state_yaw, period) < 1e-6   # grasps the conditioned yaw


def test_flex_gripper_pads_comply():
    pytest.importorskip('mujoco')
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher
    e = SO101Env(dr_profile='nominal', render=False, gripper_model='flex')
    try:
        obs, _ = e.reset(seed=2000, options={'task': 2, 'brick_count': 6})
        adr = [e.model.jnt_qposadr[e.model.joint(n).id] for n in ('fixed_flex_pad_compress', 'moving_flex_pad_compress')]
        assert {'fixed_flex_pad', 'moving_flex_pad'} <= {e.model.body(i).name for i in e.jaw_bodies}
        brick = next(b for b in e.rnd.bricks if e.rnd.scatter_slots[b.name] == 2)
        t = Teacher(e); compression = []
        t.on_step = lambda o: compression.append(e.data.qpos[adr].copy())
        r = t.run(obs, record=False, task=2, brick=brick)
        assert r.success, r.reason
        assert np.max(compression) > .0005
    finally:
        e.close()


def test_training_command_recipe(tmp_path):
    from src.data.generate_dataset import features
    from src.training.train_smolvla import command
    (tmp_path / 'meta').mkdir()
    (tmp_path / 'meta/info.json').write_text(json.dumps({'features': features(25, 480, 640, cameras=('top', 'wrist'), wrist_size=256)}))
    cmd = command(tmp_path, tmp_path / 'out', 'local/test', device='cuda', steps=4000, lora_rank=16)
    args = dict(a[2:].split('=', 1) for a in cmd[1:])
    assert args['policy.scheduler_decay_steps'] == '4000' and args['steps'] == '4000'
    assert args['policy.n_action_steps'] == '20'
    feats = json.loads(args['policy.input_features'])
    assert set(feats) == {'observation.state', 'observation.images.camera1', 'observation.images.camera2'}
    assert feats['observation.images.camera2']['shape'] == [3, 256, 256]
    tfs = json.loads(args['dataset.image_transforms.tfs'])
    assert args['dataset.image_transforms.enable'] == 'true' and 'affine' not in tfs
    assert args['peft.r'] == '16' and args['policy.train_expert_only'] == 'false'
    plain = dict(a[2:].split('=', 1) for a in command(tmp_path, tmp_path / 'o', 'x', steps=100)[1:])
    assert 'peft.r' not in plain and plain['policy.scheduler_warmup_steps'] == '50'


def test_eval_summary_reports_speed():
    from src.eval.eval_swap import summarize
    rows = [{'seed': 1, 'slot': i, 'success': i < 4, 'wrong': [], 'fault': None, 'time_to_success_s': 5.0 + i if i < 4 else None,
             'quality_score': 90 - i, 'q_decisiveness': .95, 'q_dead_hold_s': .1, 'q_idle_fraction': .02, 'q_oscillation_s': 0.}
            for i in range(6)]
    s = summarize(rows)
    assert s['success_rate'] == pytest.approx(4 / 6) and s['median_time_to_success_s'] == pytest.approx(6.5)
    assert s['mean_quality_score'] == pytest.approx(87.5) and s['mean_decisiveness'] == pytest.approx(.95)


def test_offline_action_error_math():
    from src.eval.offline_action_error import chunk_errors_deg
    pred = np.zeros((20, 6)); target = np.zeros((20, 6)); target[:, 0] = np.deg2rad(2.0)
    r = chunk_errors_deg(pred, target)
    assert r['mean_deg'] == pytest.approx(2.0 / 5) and r['first_step_deg'] == pytest.approx(2.0 / 5)
