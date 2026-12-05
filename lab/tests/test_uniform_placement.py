"""bricks must be spread evenly over the reachable area -- never 6 fixed slots or a centre box --
and scenes must not repeat. These tests fail if the generator's target distribution clusters again."""
import copy

import numpy as np
import pytest

from src.common import config
from src.data.coverage import spatial_spread
from src.sim.randomizer import Randomizer

CFG = config()
AX, AY = CFG['brick']['area_x'], CFG['brick']['area_y']


@pytest.fixture(scope='module')
def assets():
    from src.sim.env import SO101Env
    return SO101Env(dr_profile='full_dr', gripper_model='flex', render=False).assets


def grid(xy, cells=(4, 3)):
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[np.linspace(*AX, cells[0] + 1), np.linspace(*AY, cells[1] + 1)])
    return h, len(xy) / h.size


def build(assets, seed, task=2, **kw):
    r = Randomizer(CFG, seed, 'full_dr'); r.build(assets, task, **kw); return r


def test_config_is_uniform():
    assert CFG['brick']['placement'] == 'uniform'


def test_single_brick_scenes_cover_area_evenly(assets):
    xy = np.array([build(assets, 3_000_000 + i, scenario='single').bricks[0].pos[:2] for i in range(360)])
    h, e = grid(xy)
    # Bins on the workspace edge sometimes cover the far corners (those bricks are re-drawn): same 0.35x floor as the gate.
    assert h.min() >= .35 * e and h.max() <= 1.8 * e, h.tolist()
    assert xy[:, 0].min() < AX[0] + .01 and xy[:, 0].max() > AX[1] - .01   # reaches near row and far row
    assert np.mean((abs(xy[:, 0] - .235) < .012) & (abs(xy[:, 1]) < .012)) < .08   # no centre box


def test_multi_brick_target_is_uniform_and_never_on_slots(assets):
    rs = [build(assets, 3_100_000 + i, brick_count=int(2 + i % 4)) for i in range(320)]
    assert not any(r.layout_fallback for r in rs)
    xy = np.array([next(b for b in r.bricks if b.name == 'brick_0').pos[:2] for r in rs])
    h, e = grid(xy)
    assert h.min() >= .4 * e and h.max() <= 1.8 * e, h.tolist()
    slots = np.array([[x, y] for x in CFG['brick']['scatter_x'] for y in CFG['brick']['scatter_y']])
    near_slot = np.min(np.linalg.norm(xy[:, None] - slots[None], axis=2), axis=1) < .015
    assert near_slot.mean() < .45   # old layout: 100% within the +-15 mm slot jitter


def test_stack_and_cluster_are_rotated(assets):
    yaws = [build(assets, 3_200_000 + i, scenario=s).bricks[0].yaw for i in range(20) for s in ('stack', 'cluster')]
    assert np.std(yaws) > .5


def test_scenes_are_clear_of_bins(assets):
    from src.perception.scene_graph import corners
    for i in range(80):
        r = build(assets, 3_300_000 + i, scenario=('single', 'stack', 'double')[i % 3])
        for b in r.bricks:
            if b.prefill: continue   # lies in a bin by design
            assert r.clear_of_bins({'pos_3d': b.pos, 'size_3d': b.size, 'yaw': b.yaw}, clearance=0.), (i, b.name)


def test_legacy_slots_still_available(assets):
    cfg = copy.deepcopy(CFG); cfg['brick']['placement'] = 'slots'
    r = Randomizer(cfg, 5, 'full_dr'); r.build(assets, 2, scenario='single')
    assert abs(r.bricks[0].pos[0] - .235) <= .0101


def rows_from(xy, seeds=None, sources=None):
    return [{'skill': 2, 'seed': (seeds[i] if seeds else i), 'target': 'brick_0', 'target_xy': list(p),
             'source': (sources[i] if sources else 'a')} for i, p in enumerate(xy)]


def test_spread_gate_rejects_slot_data_and_accepts_uniform():
    rng = np.random.default_rng(0)
    uniform = np.c_[rng.uniform(*AX, 400), rng.uniform(*AY, 400)]
    assert spatial_spread(rows_from(uniform))['passed']
    slots = np.array([[x, y] for x in CFG['brick']['scatter_x'] for y in CFG['brick']['scatter_y']])
    old = slots[rng.integers(6, size=400)] + rng.uniform(-.015, .015, (400, 2))
    centre = np.c_[rng.uniform(.225, .245, 200), rng.uniform(-.012, .012, 200)]
    assert not spatial_spread(rows_from(np.r_[old, centre]))['passed']


def test_spread_gate_rejects_reused_scenes_and_cross_shard_seeds():
    rng = np.random.default_rng(1); xy = np.c_[rng.uniform(*AX, 400), rng.uniform(*AY, 400)]
    reused = rows_from(xy, seeds=[i // 3 for i in range(400)])
    for i, r in enumerate(reused): r['target'] = f'brick_{i % 3}'
    assert spatial_spread(reused)['reused_scene_fraction'] > .5 and not spatial_spread(reused)['passed']
    cross = rows_from(xy[:2]) + rows_from(xy[2:4], seeds=[0, 1], sources=['b', 'b'])
    assert spatial_spread(cross)['seeds_in_several_shards'] == 2


def test_brick_xy_option_places_the_target_exactly(assets):
    from src.sim.env import SO101Env
    e = SO101Env(dr_profile='full_dr', gripper_model='flex', render=False)
    for xy in ((.168, -.049), (.287, .049), (.2275, 0.)):
        e.reset(seed=11, options={'task': 0, 'brick_count': 1, 'brick_xy': list(xy)})
        assert np.allclose(e.brick_position('brick_0')[:2], xy, atol=.002)
