"""Demonstrations of the sorter's skills, recorded from the scripted skills in the lab simulation.

Skills (each recorded from its own start state, with small random offsets so a learned policy sees corrections):
  grasp    from the hover pose above a brick: descend, close, lift (wrist camera)
  release  holding the brick above a box: lower, open, retreat (wrist camera)
  full     from the hover pose: grasp, carry to the box named in the prompt, release (overhead + wrist camera;
           the state also holds the target box position, as the lab's VLA state holds its targets)
Frames: images as JPEG bytes, joint state, and the joint targets commanded next (the action).
Scenes are the sorter's (src/sorter/scenes.py): bricks upright, on a side or upside down; all kinds, slopes and curved
bricks included (demos_v3; before, box bricks and plates only). The grasp uses the true pose with the sorter's rules
(true_node): 16 mm under the top, the jaws across the short side (slopes and curves: on their flat side faces), a 2x2
on a side by its ends.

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
# Language-conditioned skills for the end-to-end comparison (pick, place): the target is named in the prompt only.
SHAPES = {'brick_2x2': '2x2 brick', 'brick_2x4': '2x4 brick', 'plate_2x4': '2x4 plate', 'slope_2x2': 'slope',
          'curved_2x2': 'small curved brick', 'curved_2x3': 'curved 2x3 brick', 'curved_2x4': 'long curved brick'}
BOXES = {'bin_good': 'green bin', 'bin_reject': 'red bin', 'bin_structural': 'blue bin'}  # boxes or bowls, by colour
PALETTE = {'red': (.8, .07, .07), 'blue': (.06, .38, .85), 'yellow': (.95, .75, .06), 'green': (.07, .65, .2)}  # sim_env.yaml


def jpeg(img):
    return cv2.imencode('.jpg', cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


# demos_v5 (--focus): extra demonstrations aimed at s4's limits on the real arm and in the team's grid eval. More 2x4s,
# plates and the slim 1x2 / 1x4 bricks; grasps over the whole reach (s4 saw x 15-30 cm, |y| <= 6 cm only). Everything
# else stays as in demos_v4: the scene's look (boxes and bowls, no random room or plates or invisible spots, which
# the shared config gained), the teacher, the start pose, prompts, image size and joint conventions.
FOCUS_KINDS = {'brick_2x4': .26, 'plate_2x4': .14, 'plate_2x2': .14, 'brick_1x2': .20, 'brick_1x2_tall': .06,
               'brick_1x4': .08, 'brick_2x2': .12}
FOCUS_AREA = {'x_min': .11, 'r': (.13, .36), 'y_max': .20}   # grasps: brick centres evenly over this part of the reach
FOCUS_POSES = {'upright': .8, 'side': .12, 'upside_down': .08}  # the real table: studs up
FOCUS_PLATE_POSES = {'upright': .9, 'upside_down': .1}


def focus_env(skill):
    """The sorter's scene (make_env('nominal')) with the demos_v5 brick mix. Grasps: bricks anywhere in FOCUS_AREA,
    with the boxes moved out of the way (they cover |y| > 9 cm in the ring layout); releases: demos_v4's area and boxes."""
    import copy
    import src.sim.env as lab_env
    from src.common import config
    from src.sim.env import SO101Env
    from src.sorter import scenes
    wide = skill == 'grasp'
    cfg = copy.deepcopy(config())
    cfg['brick'].update(placement='uniform', kinds=dict(FOCUS_KINDS))
    cfg['bins'].update(placement='fixed', plate_probability=0., invisible_probability=0., prefill_probability=0.)
    cfg['background'] = {'random': False}
    if wide:  # the boxes are placed (and the bricks checked against them) before LabScene moves them to RING_SLOTS
        cfg['bins'].update(structural_center=[.47, 0.], good_center=[.10, -.33], reject_center=[.10, .33], perimeter_x=[.09, .11])

    class FocusScene(scenes.LabScene):
        RING_SLOTS = ((.10, .33), (.10, -.33)) if wide else scenes.LabScene.RING_SLOTS

        def area_point(self, margin=0.):
            if not wide:
                return super().area_point(margin)
            a = FOCUS_AREA
            for _ in range(1000):
                p = np.array([self.r.uniform(a['x_min'] + margin, a['r'][1] - margin), self.r.uniform(-a['y_max'] + margin, a['y_max'] - margin)])
                if a['r'][0] + margin <= np.hypot(*p) <= a['r'][1] - margin:
                    break
            return p

        def build(self, path, task, **kw):
            saved = scenes.POSES, scenes.PLATE_POSES
            scenes.POSES, scenes.PLATE_POSES = FOCUS_POSES, FOCUS_PLATE_POSES
            try:
                return super().build(path, task, **kw)
            finally:
                scenes.POSES, scenes.PLATE_POSES = saved

    class FocusEnv(scenes.SceneEnv):
        def reset(self, *, seed=None, options=None):
            saved = lab_env.Randomizer
            lab_env.Randomizer = FocusScene
            try:
                return SO101Env.reset(self, seed=seed, options=options)
            finally:
                lab_env.Randomizer = saved

    return FocusEnv(cfg, dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))


def brick_color(env, brick):
    """The palette name nearest to the brick's rendered colour."""
    m = env.model
    body = m.body(brick.name).id
    rgb = next(m.geom_rgba[g][:3] for g in range(m.ngeom) if m.geom_bodyid[g] == body)
    return min(PALETTE, key=lambda k: np.linalg.norm(rgb - np.asarray(PALETTE[k])))


def record_lang_episode(skill, seed, stats=None):
    """pick: from the parked pose (a little different each time) to the brick the prompt names, grasp, lift.
    place: holding a brick at the inspection station, to the box the prompt names, release. Top and wrist cameras and
    the joint state only: the target is named in the words alone (an end-to-end VLA's PICK and PLACE)."""
    from src.sorter.pipeline import CARRY_HEIGHT, Sorter
    from src.sorter.run import make_env, paint_special_box
    from src.sorter.scenes import STATION
    r = np.random.default_rng(seed)
    env = make_env('nominal')
    try:
        env.reset(seed=seed, options={'task': 0, 'brick_count': int(r.integers(3, 6))})
        paint_special_box(env)
        sorter = Sorter(env, insp=None, log=lambda *_: None)
        arm = sorter.arm
        arm.obs = env.observe()
        sorter.calibrate_gripper()
        bricks = [b for b in env.rnd.bricks if b.kind in SHAPES]
        names = {b.name: (brick_color(env, b), SHAPES[b.kind]) for b in bricks}
        unique = [b for b in bricks if list(names.values()).count(names[b.name]) == 1]  # say which, unambiguously
        if not unique:
            return None
        brick = unique[int(r.integers(len(unique)))]
        if stats is not None:
            stats.setdefault(brick.pose, [0, 0])[0] += 1
        p, node = env.brick_position(brick.name), true_node(env, brick)
        frames, actions = [], []

        def rec():
            frames.append({'top': jpeg(env.camera('top', noise=False)[0]), 'wrist': jpeg(env.camera('wrist', noise=False)[0]),
                           'state': env.q.astype(np.float32)})
            actions.append(arm.command().astype(np.float32))

        def start_recording():
            rec()
            arm.hooks.append((1, rec))
        home = np.asarray(env.cfg['robot']['home'], float)
        arm.move_joints(home + np.r_[r.normal(0, .04, 5), 0])
        role = None
        if skill == 'pick':
            start_recording()
            if not sorter.grasp(node):  # the scripted approach from the parked pose, then the grasp and lift
                return None
            arm.hold(arm.command(), 6)
            if not (sorter.holding() and env.brick_position(brick.name)[2] > p[2] + .04):
                return None
            prompt = 'pick up the {} {}'.format(*names[brick.name])
        else:
            if not sorter.grasp(node):
                return None
            cam = env.data.cam_xpos[env.model.camera('inspect').id]
            toward = (cam - STATION)[:2] / np.linalg.norm((cam - STATION)[:2])
            q0, _ = arm.solve(STATION, float(np.arctan2(toward[1], toward[0])), vertical_weight=.3)
            q0[-1] = sorter.closed
            q0[4] = float(np.clip(q0[4] + r.uniform(-.4, .4), *env.limits[4]))  # after the station turns
            arm.follow_path([[*env.xyz[:2], CARRY_HEIGHT], [*STATION[:2], CARRY_HEIGHT]], None, sorter.closed,
                            vertical_weight=.008, speed=.2)
            arm.move_joints(q0, speed=.6)
            if not sorter.holding():
                return None
            role = str(r.choice([k for k in BOXES if k in env.rnd.bins]))
            box = np.r_[env.rnd.bins[role][:2] + r.normal(0, .004, 2), env.rnd.bin_specs[role]['rim']]
            start_recording()
            arm.follow_path([[*env.xyz[:2], CARRY_HEIGHT], [.225, env.xyz[1], CARRY_HEIGHT], [*box[:2], CARRY_HEIGHT]],
                            None, sorter.closed, vertical_weight=.008)
            arm.follow_line([*box[:2], box[2] + .045], None, sorter.closed, vertical_weight=.008)
            q = arm.command()
            q[-1] = sorter.grasp_open
            arm.hold(q, 15)
            arm.follow_line([*box[:2], CARRY_HEIGHT], None, sorter.grasp_open, vertical_weight=.008)
            arm.hold(arm.command(), 10)
            for _ in range(30):
                env.step(arm.command(), observe=False)
            if not env.in_bin(brick.name, role):
                return None
            prompt = f'put the brick in the {BOXES[role]}'
        arm.hooks.clear()
        if stats is not None:
            stats[brick.pose][1] += 1
        return {'frames': frames[:-1], 'actions': np.array(actions[1:]), 'prompt': prompt, 'seed': seed, 'box': role,
                'pose': brick.pose, 'kind': brick.kind, 'target': brick.name, 'skill': skill}
    finally:
        env.close()


def record_episode(skill, seed, stats=None, focus=False):
    """One demonstration, or None if the scripted skill failed (failures are never written). stats: a dict that
    counts tries and successes per resting pose of the chosen brick (and, with focus, per kind). focus: the
    demos_v5 brick mix and area (focus_env)."""
    if skill in ('pick', 'place'):
        return record_lang_episode(skill, seed, stats)
    from src.sorter.pipeline import CARRY_HEIGHT, Sorter
    from src.sorter.run import make_env, paint_special_box
    r = np.random.default_rng(seed)
    env = focus_env(skill) if focus else make_env('nominal')  # the scripted teacher is reliable only with nominal physics
    try:
        env.reset(seed=seed, options={'task': 0, 'brick_count': int(r.integers(2, 6))})
        paint_special_box(env)
        sorter = Sorter(env, insp=None, log=lambda *_: None)
        arm = sorter.arm
        arm.obs = env.observe()
        sorter.calibrate_gripper()
        kinds = FOCUS_KINDS if focus else ('brick_2x2', 'brick_2x4', 'plate_2x4', 'slope_2x2', 'curved_2x2', 'curved_2x3',
                                           'curved_2x4')
        candidates = [b for b in env.rnd.bricks if b.kind in kinds]
        if not candidates:
            return None
        brick = candidates[int(r.integers(len(candidates)))]
        if stats is not None:
            stats.setdefault(brick.pose, [0, 0])[0] += 1
            if focus:
                stats.setdefault(brick.kind, [0, 0])[0] += 1
        p = env.brick_position(brick.name)
        node = true_node(env, brick)
        node['yaw'] += r.normal(0, .05)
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
        if stats is not None:
            stats[brick.pose][1] += 1
            if focus:
                stats[brick.kind][1] += 1
        # pair each observation with the target commanded right after it
        prompt = f'put the brick in the {COLORS[role]} box' if skill == 'full' else PROMPTS[skill]
        return {'frames': frames[:-1], 'actions': np.array(actions[1:]), 'prompt': prompt, 'seed': seed, 'box': role,
                'pose': brick.pose, 'kind': brick.kind, 'xy': [round(float(p[0]), 4), round(float(p[1]), 4)]}
    finally:
        env.close()


def true_node(env, brick):
    """The scene-graph node the sorter would measure, from the true pose: centre, top, footprint (long side, short
    side, height) and the grasp yaw by the sorter's rule (pipeline.sort_one): the jaws close across the short side,
    except that a 2x2 lying on a side is held by its flat end faces."""
    from src.sorter.pipeline import SHORT
    p = env.brick_position(brick.name)
    R = env.data.body(brick.name).xmat.reshape(3, 3)
    size = np.asarray(brick.size, float)
    flat = sorted((k for k in range(3) if abs(R[2, k]) < .5), key=lambda k: -size[k])  # horizontal body axes, long first
    height = float(2 * (np.abs(R) @ (size / 2))[2])
    long_axis, short_axis = flat[0], flat[-1]
    yaw = float(np.arctan2(R[1, long_axis], R[0, long_axis]))
    if getattr(brick, 'pose', 'upright') == 'side' and SHORT[0] < size[long_axis] < SHORT[1]:
        yaw += np.pi / 2
    node = {'pos_3d': p, 'top_z': p[2] + height / 2, 'yaw': yaw, 'size_3d': np.r_[size[long_axis], size[short_axis], height]}
    if brick.kind.startswith(('slope', 'curved')):
        # a profile extruded along body y: the jaws hold the flat profile faces (yaw = body x), and the tall end of
        # slopes and one-sided curves lies at -x (src/sim/duplo.py); curved 2x4s curve on both ends
        node['yaw'] = float(np.arctan2(R[1, 0], R[0, 0]))
        node['profiled'], node['tall'] = True, 0 if brick.kind == 'curved_2x4' else -1
    return node


def to_lerobot(episodes, root, repo_id, skill):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dim = 9 if skill == 'full' else 6
    cams = ('top', 'wrist') if skill in ('full', 'pick', 'place', 'lang') else ('wrist',)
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
    p.add_argument('--skill', choices=['grasp', 'release', 'full', 'pick', 'place'], required=True)
    p.add_argument('--episodes', type=int, default=4)
    p.add_argument('--first-seed', type=int, default=60000)
    p.add_argument('--out', default='datasets/demos')
    p.add_argument('--to-lerobot', nargs=2, metavar=('DEMOS', 'ROOT'), help='convert recorded demos to a LeRobot dataset')
    p.add_argument('--focus', action='store_true', help='the demos_v5 brick mix and area (focus_env)')
    a = p.parse_args()
    if a.to_lerobot:
        eps = [e for f in sorted(Path(a.to_lerobot[0]).glob(f'{a.skill}_*.pkl')) for e in pickle.loads(f.read_bytes())]
        to_lerobot(eps, a.to_lerobot[1], f'local/sorter_{a.skill}', a.skill)
        print(f'{len(eps)} episodes -> {a.to_lerobot[1]}')
        return
    eps, tried, stats = [], 0, {}
    while len(eps) < a.episodes and tried < 4 * a.episodes:
        ep = record_episode(a.skill, a.first_seed + tried, stats, focus=a.focus)
        tried += 1
        if ep:
            eps.append(ep)
            print(f'  seed {ep["seed"]}: {ep["kind"]} {ep["pose"]} at {ep["xy"]}, {len(ep["frames"])} frames', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.skill}_{a.first_seed}.pkl').write_bytes(pickle.dumps(eps))
    print(f'{len(eps)} of {tried} {a.skill} demonstrations, {sum(len(e["frames"]) for e in eps)} frames -> {out}')
    print('tries, kept:', stats)


if __name__ == '__main__':
    main()
