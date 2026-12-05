"""Labelled images from the sorter's scenes (src/sorter/scenes.py) for the vision models:
- wrist close-ups 3.5-6.5 cm above bricks lying upright, on a side or upside down;
- the station camera's views of a brick held in the jaws, turned to a random angle, the last one tilted ~15 degrees
  towards the camera as in the sorter;
- the full overhead, wrist and station images with detector labels (bricks and receptacles).

    python -m src.sorter.collect --out datasets/vision_v5 --first-seed 60000 --seeds 400 --workers 6

The simulator labels every crop: it shows a defect when at least MIN_MARK_PX pixels of the mark are visible; a crop
whose mark is hidden or only a sliver is left out rather than called good. Half of the unmarked box bricks get a
lab-style mark as well, so defects are not rare. The room behind the station, its light and the scene lights vary
per scene (an upward-looking camera often faces a bright ceiling), and the generator's sensor model (exposure,
noise, blur, JPEG) is applied to every image. The arm is painted over as at runtime (`remove_jaws`). Held bricks are
posed in the jaws directly, without physics: 12 mm under their top, up to 5 mm off centre and drooping up to 10
degrees. Hard negatives: moulding pips on most bricks and colours the lab does not use (PIPS, PALETTE).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from src.common import config
from src.sim.duplo import ORIENTED
from src.sorter import scenes
from src.sorter.scenes import STATION, LabScene, SceneEnv
from src.sim.ik_teacher import Teacher
from src.vision.approach import geom_mask, mark_kind, remove_jaws, robot_mask
from src.vision.sim_data import closeup_crop, sensor, write_detection, yolo_labels

MIN_MARK_PX = 150
STATION_VIEWS = 5
POSES = {'upright': .34, 'side': .33, 'upside_down': .33}   # more lying and upside-down bricks than in the test scenes
# Hard negatives (not defects): moulding pips on most bricks, and colours the lab does not use (white, grey, black,
# pastel). The first real-photo check rejected white bricks on their side for a small moulding dot.
PIPS = .6
PALETTE = ([.92, .92, .9], [.75, .75, .74], [.12, .12, .13], [.55, .75, .95], [.95, .62, .72], [.62, .85, .5], [.85, .55, .3])


def instance_maps(env, seg):
    """Per pixel: brick index (or -1) and receptacle index (or -1), from the segmentation render."""
    m = env.model
    valid = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    body = np.where(valid, m.geom_bodyid[np.where(valid, seg[..., 0], 0)], -1)
    bricks = [m.body(b.name).id for b in env.rnd.bricks]
    bins = [m.body(name).id for name in env.rnd.bins]
    bid, binid = np.full(seg.shape[:2], -1), np.full(seg.shape[:2], -1)
    for i, b in enumerate(bricks):
        bid[body == b] = i
    for i, b in enumerate(bins):
        binid[body == b] = i
    return bid, len(bricks), binid, len(bins)


def vary_light(env, r):
    """Scene lights, the station light and the room behind the station (colour, and a glow for bright ceilings)."""
    m = env.model
    station = m.light('station_light').id
    for i in range(m.nlight):
        m.light_diffuse[i] = m.light_diffuse[i] * r.uniform(.6, 1.3) if i != station else r.uniform(0, .8) * np.ones(3)
    mat = m.material('backdrop').id
    m.mat_rgba[mat, :3] = np.clip(r.uniform(.15, 1.) * r.uniform(.85, 1.15, 3), 0, 1)
    m.mat_emission[mat] = r.choice([0., 0., r.uniform(.2, .9)])


def shoot(env, camera, r, c):
    """Rendered image with sensor effects, plus the segmentation. As at runtime, the arm is painted over in the
    close views (wrist, station), not in the overhead survey."""
    rgb, _, seg, _, _ = env.camera(camera, noise=False)
    img = sensor(rgb, r, c['sensor'])
    return (img if camera == 'top' else remove_jaws(img, robot_mask(env, seg))), seg


def label_crop(env, b, img, seg, r, c):
    """(class, crop) for brick b in this image, or None when it is cut off or its mark is hidden or a sliver."""
    marks = int(geom_mask(env, seg, lambda n: n.startswith(b.name + '_mark')).sum())
    if b.defective and marks < MIN_MARK_PX:
        return None
    crop, window = closeup_crop(img, geom_mask(env, seg, lambda n: n.startswith(b.name + '_')), r, c['closeups'])
    if crop is None:
        return None
    others = geom_mask(env, seg, lambda n: '_mark' in n and not n.startswith(b.name + '_'))
    if others[window].sum() >= MIN_MARK_PX:
        return None
    return (mark_kind(env, b) if b.defective else 'good'), crop


def hold_at_station(env, teacher, b, r, tilt=0.):
    """Pose the arm at the station with the brick in its jaws (no physics): jaws across the brick's narrower
    horizontal side (the flat end faces of a 2x2 on its side), 12 mm under its top, a little off centre and drooping.
    tilt: the tool tilted this much towards the station camera, as in the sorter's last station view."""
    from src.sorter.pipeline import Arm, jaw_angle
    m, d = env.model, env.data
    R = d.body(b.name).xmat.reshape(3, 3).copy()
    size = np.asarray(b.size, float)
    flat = [k for k in range(3) if abs(R[2, k]) < .5]  # body axes lying horizontal
    if b.pose == 'side' and size[0] < .045:
        jaw = 0  # 2x2 on a side: hold the end faces
    elif b.kind in ORIENTED or b.kind.startswith('curved'):
        jaw = 1  # slopes and curved bricks: the flat side faces
    else:
        jaw = min(flat, key=lambda k: size[k] + (1e-3 if k == 2 else 0))
    psi = r.uniform(-np.pi, np.pi)
    q, _ = teacher.solve(STATION, psi, vertical_weight=.3)
    want = psi + np.pi / 2  # the teacher's jaws close across its yaw
    have = np.arctan2(R[1, jaw], R[0, jaw])
    R = Rotation.from_euler('z', want - have).as_matrix() @ R
    R = Rotation.from_rotvec(np.radians(r.uniform(-10, 10)) * R[:, jaw]).as_matrix() @ R  # droop about the jaw axis
    half = np.abs(R) @ (size / 2)
    other = np.cross([0, 0, 1], R[:, jaw])
    below_top = min(.012, 2 * half[2] - .007)  # as the sorter grasps: 12 mm under the top, 7 mm over the bottom
    centre = np.r_[STATION[:2], STATION[2] + below_top + r.uniform(-.003, .003) - half[2]] + other * r.uniform(-.005, .005)
    q[-1] = jaw_angle(size[jaw])
    grip = STATION
    if tilt:
        cam = d.cam_xpos[m.camera('inspect').id]
        toward = (cam - STATION)[:2] / np.linalg.norm((cam - STATION)[:2])
        q, _ = Arm(env).solve_tool(STATION, np.r_[np.sin(tilt) * toward, -np.cos(tilt)], q[4], q, iters=400)
        q[-1] = jaw_angle(size[jaw])
        d.qpos[env.qidx] = q
        mj.mj_forward(m, d)
        grip = env.xyz
        turn = Rotation.from_rotvec(tilt * np.cross(np.r_[toward, 0], [0, 0, 1])).as_matrix()
        R, centre = turn @ R, grip + turn @ (centre - STATION)
    adr = m.jnt_qposadr[m.joint(b.name + '_free').id]
    saved = d.qpos.copy()
    d.qpos[adr:adr + 3] = centre
    d.qpos[adr + 3:adr + 7] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    d.qpos[env.qidx] = q
    mj.mj_forward(m, d)
    return saved


def collect_scene(job):
    seed, out = job
    from src.sorter.run import paint_special_box
    c, out = config('vision_sim.yaml'), Path(out)
    r = np.random.default_rng([seed, 5])
    split = 'test' if seed % 10 == 0 else 'val' if seed % 10 == 1 else 'train'
    LabScene.extra_marks, LabScene.pips, LabScene.palette = .5, PIPS, PALETTE
    scenes.POSES = POSES
    env = SceneEnv(dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
    counts = {}

    def save_crop(tag, label_and_crop):
        if label_and_crop is None:
            return
        label, crop = label_and_crop
        folder = out / 'inspect' / split / label
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / f'lab5_{seed}_{tag}.jpg'), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        counts[f'{split}/{label}'] = counts.get(f'{split}/{label}', 0) + 1

    def save_detection(tag, img, seg):
        bid, n, binid, nbins = instance_maps(env, seg)
        lines, _ = yolo_labels(bid, n, binid, nbins)
        write_detection(out, split, f'lab5_{seed}_{tag}', img, lines)

    try:
        env.reset(seed=seed, options={'task': 0, 'brick_count': int(r.integers(3, 7))})
        paint_special_box(env)
        vary_light(env, r)
        teacher = Teacher(env)
        teacher.record, teacher.obs = False, env.observe()
        img, seg = shoot(env, 'top', r, c)
        save_detection('top', img, seg)
        for b in env.rnd.bricks:
            if b.fused:
                continue
            p = env.brick_position(b.name)
            R = env.data.body(b.name).xmat.reshape(3, 3)
            top = p[2] + (np.abs(R) @ (np.asarray(b.size) / 2))[2]
            for view in range(2 if b.pose == 'upright' else 3):  # wrist close-ups from above (more of the new poses)
                target = np.r_[p[:2] + r.normal(0, .01, 2), top + r.uniform(.035, .065)]
                q, _ = teacher.solve(target, r.uniform(-np.pi, np.pi), vertical_weight=r.uniform(.1, .5))
                if teacher.position_error(q, target) > .02:
                    continue
                q[-1] = r.uniform(.3, 1.) * env.cfg['robot']['open']
                saved = env.data.qpos.copy()
                env.data.qpos[env.qidx] = q
                mj.mj_forward(env.model, env.data)
                img, seg = shoot(env, 'wrist', r, c)
                save_crop(f'{b.name}_w{view}', label_crop(env, b, img, seg, r, c))
                if view == 0:
                    save_detection(f'{b.name}_w{view}', img, seg)
                env.data.qpos[:] = saved
                mj.mj_forward(env.model, env.data)
            for view in range(STATION_VIEWS):  # held at the station (it decides five of the six faces); the last tilted
                saved = hold_at_station(env, teacher, b, r, tilt=np.radians(r.uniform(12, 18)) if view == STATION_VIEWS - 1 else 0.)
                img, seg = shoot(env, 'inspect', r, c)
                save_crop(f'{b.name}_s{view}', label_crop(env, b, img, seg, r, c))
                if view == 0:
                    save_detection(f'{b.name}_s{view}', img, seg)
                env.data.qpos[:] = saved
                mj.mj_forward(env.model, env.data)
    finally:
        env.close()
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='datasets/vision_v5')
    p.add_argument('--first-seed', type=int, default=60000)
    p.add_argument('--seeds', type=int, default=400)
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    total = {}
    with Pool(a.workers) as pool:
        for k, counts in enumerate(pool.imap_unordered(collect_scene, [(s, a.out) for s in range(a.first_seed, a.first_seed + a.seeds)])):
            for key, n in counts.items():
                total[key] = total.get(key, 0) + n
            if k % 50 == 0:
                print(k, json.dumps(dict(sorted(total.items()))), flush=True)
    print(json.dumps(dict(sorted(total.items())), indent=1))


if __name__ == '__main__':
    main()
