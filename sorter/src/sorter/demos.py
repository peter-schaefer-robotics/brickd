"""Demonstrations of the sorter's skills, recorded from the scripted skills in the lab simulation.

Skills (each recorded from its own start state, with small random offsets so a learned policy sees corrections):
  grasp    from the hover pose above a brick: descend, close, lift (wrist camera)
  release  holding the brick above a box: lower, open, retreat (wrist camera)
  full     from the hover pose: grasp, carry to the box named in the prompt, release (overhead + wrist camera;
           the state also holds the target box position, as the lab's VLA state holds its targets)
Frames: images as JPEG bytes, joint state, and the joint targets commanded next (the action).
The demonstrations behind runs/policies were recorded before the scripted grasp moved to 12 mm under the brick top;
they grasp 7 mm under it, like the lab teacher.

    python -m src.sorter.demos --skill grasp --episodes 4 --out /tmp/demos        # local check
    python -m src.sorter.demos --skill grasp --to-lerobot /tmp/demos /tmp/ds_grasp  # needs lerobot
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import cv2
import numpy as np

SIZE = (256, 192)          # stored image size (width, height), 4:3 like the cameras
PROMPTS = {'grasp': 'grasp the brick below the gripper', 'release': 'release the brick into the box'}
COLORS = {'bin_good': 'green', 'bin_reject': 'red', 'bin_structural': 'blue'}
JOINT_NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


def jpeg(img):
    return cv2.imencode('.jpg', cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def record_episode(skill, seed):
    """One demonstration, or None if the scripted skill failed (failures are never written)."""
    from src.sorter.pipeline import CARRY_HEIGHT, Sorter
    from src.sorter.run import make_env, paint_special_box
    r = np.random.default_rng(seed)
    env = make_env('nominal')  # the scripted teacher is reliable only with nominal physics
    try:
        env.reset(seed=seed, options={'task': 0, 'brick_count': int(r.integers(2, 6))})
        paint_special_box(env)
        sorter = Sorter(env, insp=None, log=lambda *_: None)
        arm = sorter.arm
        arm.obs = env.observe()
        sorter.calibrate_gripper()
        candidates = [b for b in env.rnd.bricks if b.kind in ('brick_2x2', 'brick_2x4', 'plate_2x4')]
        if not candidates:
            return None
        brick = candidates[int(r.integers(len(candidates)))]
        p = env.brick_position(brick.name)
        node = {'pos_3d': p, 'top_z': p[2] + brick.size[2] / 2, 'yaw': arm.grasp_target_yaw(brick) + r.normal(0, .05), 'size_3d': brick.size}
        role = str(r.choice(list(COLORS)))
        box = np.r_[env.rnd.bins[role][:2] + r.normal(0, .004, 2), env.rnd.bin_specs[role]['rim']]
        frames, actions = [], []

        def rec():
            row = {'wrist': jpeg(env.camera('wrist', noise=False)[0]), 'state': env.q.astype(np.float32)}
            if skill == 'full':
                row['top'] = jpeg(env.camera('top', noise=False)[0])
                row['state'] = np.r_[env.q, box].astype(np.float32)
            frames.append(row)
            actions.append(arm.command().astype(np.float32))

        def start_recording():
            rec()  # the observation before the first commanded target
            arm.hooks.append((1, rec))
        offset = np.r_[r.normal(0, .006, 2), r.uniform(-.004, .006)]
        node_shifted = {**node, 'pos_3d': p + offset * [1, 1, 0], 'top_z': node['top_z'] + offset[2]}
        if skill in ('grasp', 'full'):
            sorter.demo_start(node_shifted)  # parked, then straight to a hover pose near the brick
            start_recording()
            arm.move(np.r_[p[:2], node['top_z'] + .055], node['yaw'], sorter.grasp_open, vertical_weight=.025)  # correct
            if not sorter.grasp(node, approach=False):
                return None
        else:  # release: grasp and carry unrecorded, then record lowering, opening and retreating
            if not sorter.grasp(node):
                return None
            path = [[*env.xyz[:2], CARRY_HEIGHT], [.225, env.xyz[1], CARRY_HEIGHT], [*(box[:2] + offset[:2]), CARRY_HEIGHT]]
            arm.follow_path(path, None, sorter.closed, vertical_weight=.008)
            start_recording()
        if skill in ('release', 'full'):
            if skill == 'full':
                arm.follow_path([[*env.xyz[:2], CARRY_HEIGHT], [.225, env.xyz[1], CARRY_HEIGHT], [*box[:2], CARRY_HEIGHT]],
                                None, sorter.closed, vertical_weight=.008)
            arm.follow_line([*box[:2], box[2] + .045], None, sorter.closed, vertical_weight=.008)
            q = arm.command()
            q[-1] = sorter.grasp_open
            arm.hold(q, 15)
            arm.follow_line([*box[:2], CARRY_HEIGHT], None, sorter.grasp_open, vertical_weight=.008)
            arm.hold(arm.command(), 10)
            for _ in range(30):  # let it settle (unrecorded) before judging the demonstration
                env.step(arm.command(), observe=False)
            if not env.in_bin(brick.name, role):
                return None
        else:
            arm.hold(arm.command(), 6)
            if not (sorter.holding() and env.brick_position(brick.name)[2] > p[2] + .04):
                return None
        arm.hooks.clear()
        # pair each observation with the target commanded right after it
        prompt = f'put the brick in the {COLORS[role]} box' if skill == 'full' else PROMPTS[skill]
        return {'frames': frames[:-1], 'actions': np.array(actions[1:]), 'prompt': prompt, 'seed': seed, 'box': role}
    finally:
        env.close()


def to_lerobot(episodes, root, repo_id, skill):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dim = 9 if skill == 'full' else 6
    cams = ('top', 'wrist') if skill == 'full' else ('wrist',)
    features = {'observation.state': {'dtype': 'float32', 'shape': (dim,), 'names': JOINT_NAMES + ['box_x', 'box_y', 'box_z'][:dim - 6]},
                'action': {'dtype': 'float32', 'shape': (6,), 'names': JOINT_NAMES},
                **{f'observation.images.{c}': {'dtype': 'video', 'shape': (3, SIZE[1], SIZE[0]), 'names': ['channels', 'height', 'width']} for c in cams}}
    ds = LeRobotDataset.create(repo_id=repo_id, root=root, fps=30, robot_type='so101', features=features, use_videos=True, image_writer_threads=4)
    for ep in episodes:
        for f, a in zip(ep['frames'], ep['actions']):
            row = {'observation.state': f['state'], 'action': a, 'task': ep['prompt']}
            for c in cams:
                row[f'observation.images.{c}'] = cv2.imdecode(np.frombuffer(f[c], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            ds.add_frame(row)
        ds.save_episode()
    ds.finalize()
    return ds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--skill', choices=['grasp', 'release', 'full'], required=True)
    p.add_argument('--episodes', type=int, default=4)
    p.add_argument('--first-seed', type=int, default=60000)
    p.add_argument('--out', default='datasets/demos')
    p.add_argument('--to-lerobot', nargs=2, metavar=('DEMOS', 'ROOT'), help='convert recorded demos to a LeRobot dataset')
    a = p.parse_args()
    if a.to_lerobot:
        eps = [e for f in sorted(Path(a.to_lerobot[0]).glob(f'{a.skill}_*.pkl')) for e in pickle.loads(f.read_bytes())]
        to_lerobot(eps, a.to_lerobot[1], f'local/sorter_{a.skill}', a.skill)
        print(f'{len(eps)} episodes -> {a.to_lerobot[1]}')
        return
    eps, tried = [], 0
    while len(eps) < a.episodes and tried < 4 * a.episodes:
        ep = record_episode(a.skill, a.first_seed + tried)
        tried += 1
        if ep:
            eps.append(ep)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.skill}_{a.first_seed}.pkl').write_bytes(pickle.dumps(eps))
    print(f'{len(eps)} of {tried} {a.skill} demonstrations, {sum(len(e["frames"]) for e in eps)} frames -> {out}')


if __name__ == '__main__':
    main()
