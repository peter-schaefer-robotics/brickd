"""The real-arm runner's plumbing with a simulated scene playing the arm and cameras (no sorting: seconds)."""
import os
import sys

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import numpy as np

from src.sorter.real import RealEnv, SimCameras, SimDriver
from src.sorter.run import make_env
from src.vision.approach import robot_mask


def test_mirror_follows_the_arm_and_masks_it():
    world = make_env('nominal')
    world.reset(seed=98002, options={'task': 0, 'brick_count': 2})
    intr = {n: (world.camera_calibration(n)[0], (world.h, world.w)) for n in ('top', 'inspect', 'wrist')}
    poses = {n: world.camera_calibration(n)[1] for n in ('top', 'inspect')}
    env = RealEnv(SimDriver(world), SimCameras(world), poses, intr, cfg=world.cfg, realtime=False)
    try:
        target = env.q.copy()
        target[0] += 0.3  # turn the base: the mirror must follow what the driver reports
        for _ in range(30):
            env.step(target, observe=False)
        assert np.allclose(env.q, world.q, atol=1e-6) and np.allclose(env.xyz, world.xyz, atol=1e-6)
        for name in ('top', 'inspect', 'wrist'):
            true = robot_mask(world, world.camera(name, noise=False)[2])
            mine = robot_mask(env.mirror, env.camera(name)[2])
            assert (true & mine).sum() / max(1, (true | mine).sum()) > 0.98, name
        rgb, depth, _, K, T = env.camera('top')
        assert depth.max() > 0 and np.allclose(T, poses['top'])          # the top camera has depth
        assert env.camera('inspect')[1].max() == 0                       # the webcam has none
    finally:
        env.close()
        world.close()


def test_held_brick_hides_the_jaws_in_the_mask():
    """A brick held at the station covers part of the jaws; with it as an occluder the mirror's mask leaves the brick
    alone (without it, the mask covered two thirds of the brick's pixels)."""
    import mujoco as mj
    from src.sorter.collect import hold_at_station
    from src.sorter.pipeline import Arm
    world = make_env('nominal')
    world.reset(seed=98003, options={'task': 0, 'brick_count': 2})
    b = world.rnd.bricks[0]
    hold_at_station(world, Arm(world), b, np.random.default_rng(0))
    intr = {n: (world.camera_calibration(n)[0], (world.h, world.w)) for n in ('top', 'inspect', 'wrist')}
    poses = {n: world.camera_calibration(n)[1] for n in ('top', 'inspect')}
    env = RealEnv(SimDriver(world), SimCameras(world), poses, intr, cfg=world.cfg, realtime=False)
    try:
        seg = world.camera('inspect', noise=False)[2]
        ids = [g for g in range(world.model.ngeom) if world.model.body(int(world.model.geom_bodyid[g])).name.startswith(b.name)]
        brick = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], ids)
        box = world.data.body(b.name).xpos.copy(), world.data.body(b.name).xmat.reshape(3, 3).copy(), np.asarray(b.size, float) / 2
        env.holding = lambda: box
        mine = robot_mask(env.mirror, env.camera('inspect')[2])
        assert (mine & brick).sum() < 0.01 * brick.sum()
    finally:
        env.close()
        world.close()
