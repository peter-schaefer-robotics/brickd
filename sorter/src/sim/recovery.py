"""Portable simulator snapshots for correction demonstrations."""
import mujoco as mj
import numpy as np


def brick_joints(env):
    return {brick.name: env.model.joint(brick.name + '_free').qposadr.item()
            for brick in env.rnd.bricks}


def brick_poses(env):
    return {name: {'pos': env.data.qpos[adr:adr + 3].tolist(),
                   'quat': env.data.qpos[adr + 3:adr + 7].tolist()}
            for name, adr in brick_joints(env).items()}


def restore_start(teacher, state):
    """Drive and settle the arm with bricks staged clear, then install the saved scene.

    Replay keeps the recorded geometry even for a frame with jaw contact. It
    starts at rest, since q and the free-body poses do not describe velocities.
    """
    env = teacher.e
    joints = brick_joints(env)
    poses = state['brick_poses']
    if set(joints) != set(poses):
        raise ValueError('snapshot bricks do not match the reset scene')
    goal = np.asarray(state['q'], dtype=float)
    tolerance = np.deg2rad(1)       # settle target
    accept = np.deg2rad(2.5)        # after the settle budget, accept up to 2.5 deg (1 deg rejected 11/135 restores under flex/backlash DR)
    if (goal.shape != (6,) or not np.isfinite(goal).all()
        or not np.isclose(goal[-1], state['gripper'])
        or np.any(goal < env.limits[:, 0] - tolerance)
        or np.any(goal > env.limits[:, 1] + tolerance)):
        raise ValueError('invalid snapshot joints')
    values = {}
    for name, adr in joints.items():
        pose = np.asarray([*poses[name]['pos'], *poses[name]['quat']], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1):
            raise ValueError(f'invalid snapshot pose for {name}')
        values[adr] = pose

    recording, teacher.record = teacher.record, False
    try:
        # Keep the parked scene outside the swept volume until replay begins.
        for index, adr in enumerate(values):
            env.data.qpos[adr:adr + 3] = [2 + index, 0, 0]
        mj.mj_forward(env.model, env.data)
        route = teacher.joint_route(env.q, goal)
        for start, end in route:
            distance = np.max(np.abs(end - start))
            steps = max(1, int(np.ceil(distance / .02)))
            for fraction in np.linspace(0, 1, steps + 1)[1:]:
                teacher.tick(start + fraction * (end - start))
        command = goal.copy()
        for _ in range(90):
            teacher.tick(command)
            if np.max(np.abs(env.q - goal)) < tolerance and np.max(np.abs(env.data.qvel[env.vidx])) < .06:
                break
            command = np.clip(command + .2 * (goal - env.q), *env.limits.T)
        else:
            if not (np.max(np.abs(env.q - goal)) < accept and np.max(np.abs(env.data.qvel[env.vidx])) < .1):
                raise ValueError('arm did not settle within 2.5 degrees of the snapshot')
    finally:
        for adr, pose in values.items():
            env.data.qpos[adr:adr + 7] = pose
        env.data.qvel[:] = 0
        env.data.qacc_warmstart[:] = 0
        mj.mj_forward(env.model, env.data)
        env.update_state()
        teacher.last_command = env.q
        teacher.record = recording
    return env.observe()
