"""Detect, approach and inspect bricks in the lab simulation (src/sim/env.py) with the sim-trained models.

Per scene: the overhead image goes through the brick detector (YOLODetector adapter) and the scene graph, which
turns masks and depth into 3D positions. The IK teacher moves the gripper, pointing down, to a hover pose above
each brick. The wrist image is taken, the gripper jaws (fixed in that view) are masked and filled in, and the
brick is detected, cropped and judged by the classifier, PatchCore and the hybrid rule. Decisions are compared
with the simulator's ground truth.

    python -m src.vision.approach --models runs/vision_v2 --seeds 20 --video 2
    python -m src.vision.approach --collect datasets/lab_closeups --first-seed 50000 --seeds 300

--collect instead renders labelled wrist close-ups in the lab simulation for fine-tuning: the arm is posed by IK
3.5-6.5 cm above each brick, and the crop is labelled from the ground truth (the lab's cross and circle marks
map to our classes, its scratch to 'mark'; hidden marks and structural defects are left out).
"""
import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import cv2
import mujoco as mj
import numpy as np

from src.perception.detector import YOLODetector
from src.perception.scene_graph import SceneGraph
from src.sim.env import SO101Env
from src.sim.ik_teacher import Teacher
from src.vision.predict import bricks
from src.vision.train import Inspector, decide

HOVER = 0.05       # m between the brick top and the gripper frame (higher is out of reach for a vertical gripper near the base)
VERTICAL = 0.3     # IK weight that keeps the gripper pointing down (the lab default is 0.1)
MIN_MARK_PX = 150  # visible mark pixels for "defect visible": the lab's marks are thin capsules, a sliver is not recognizable
MATCH = 0.03       # m between a detected and a true brick position


def robot_mask(env, seg):
    """Pixels of the arm itself (in the wrist view: the jaws), from the segmentation render."""
    m = env.model
    robot = m.body_rootid[m.geom_bodyid] == m.body('base').id
    valid = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    return valid & robot[np.where(valid, seg[..., 0], 0)]


def remove_jaws(rgb, mask):
    """Paint the jaws in the median colour of the rest of the image.

    The networks have no "ignore" input: masked pixels still enter as values, and a black jaw-shaped patch
    would look like a defect to PatchCore (and like ink to the classifier)."""
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    out = rgb.copy()
    if mask.any() and not mask.all():
        out[mask] = np.median(rgb[~mask], axis=0)
    return out


def geom_mask(env, seg, keep):
    """Pixels of the geoms whose name passes keep(name)."""
    m = env.model
    valid = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    wanted = np.array([keep(m.geom(g).name) for g in range(m.ngeom)])
    return valid & wanted[np.where(valid, seg[..., 0], 0)]


def geom_pixels(env, seg, prefix):
    return int(geom_mask(env, seg, lambda n: n.startswith(prefix)).sum())


def mark_kind(env, brick):
    """The lab's mark pattern in our classes: circle, cross, or its two-stroke scratch as 'mark'."""
    m = env.model
    ids = [g for g in range(m.ngeom) if m.geom(g).name.startswith(brick.name + '_mark')]
    if len(ids) > 4:
        return 'circle'
    return 'cross' if np.linalg.norm(m.geom_pos[ids[0]] - m.geom_pos[ids[1]]) < 1e-3 else 'mark'  # cross strokes share a centre


def truth(env, brick, seg):
    """What the wrist camera can know: good, a defect visible from above, a hidden mark or a structural defect."""
    if not brick.defective:
        return 'good'
    if geom_pixels(env, seg, brick.name + '_mark') >= MIN_MARK_PX:
        return 'defect (visible)'
    return 'structural' if brick.fused else 'defect (hidden)'


def project(K, T, point):
    """Pixel of a world point in a camera with intrinsics K and base_from_optical pose T."""
    x, y, z = T[:3, :3].T @ (np.asarray(point, float) - T[:3, 3])
    return np.array([K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2]]) if z > 0 else None


def target_box(insp, rgb, uv):
    """The detected box at the projected target position (the arm knows where it looks), or None."""
    boxes, _ = bricks(insp, rgb)
    if uv is None or not len(boxes):
        return None
    inside = [b for b in boxes if b[0] <= uv[0] <= b[2] and b[1] <= uv[1] <= b[3]]
    centre = lambda b: np.hypot((b[0] + b[2]) / 2 - uv[0], (b[1] + b[3]) / 2 - uv[1])
    best = min(inside or list(boxes), key=centre)
    return best if inside or centre(best) < 0.15 * rgb.shape[1] else None


def tile(img, text, color=(255, 255, 255)):
    img = cv2.resize(np.ascontiguousarray(img[..., ::-1]), (480, 360))
    cv2.rectangle(img, (0, 0), (480, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return img


def run_scene(seed, insp, detector, a, writer):
    env = SO101Env(dr_profile=a.profile, wrist_color_mode='rgb', cameras=('top', 'wrist'))
    try:
        obs, _ = env.reset(seed=seed, options={'task': 0, 'brick_count': a.bricks})
        top = obs['observation.images.top'].copy()
        detections = detector.detect(top)
        graph = SceneGraph(env.cfg['brick']['height_reject'])
        graph.update(detections, obs['top_depth'], obs['top_K'], obs['top_T'])
        overlay = top.copy()
        for d in detections:
            ys, xs = np.nonzero(d.mask)
            cv2.rectangle(overlay, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (0, 255, 0), 2)
        phase = ['detect']

        def record(o):
            if writer is not None:
                writer.write(np.hstack([tile(overlay, f'seed {seed}: overhead, {len(detections)} bricks detected'),
                                        tile(o['observation.images.wrist'], f'wrist camera: {phase[0]}')]))
        teacher = Teacher(env, on_step=record if writer is not None else None)
        teacher.record, teacher.obs = False, obs
        start = {b.name: env.brick_position(b.name) for b in env.rnd.bricks}
        rows = []
        for node in sorted(graph.nodes.values(), key=lambda n: n['pos_3d'][1]):
            dist, brick = min((np.linalg.norm(start[b.name][:2] - node['pos_3d'][:2]), b) for b in env.rnd.bricks)
            brick = brick if dist < MATCH else None
            phase[0] = 'approach'
            reached = teacher.move(np.r_[node['pos_3d'][:2], node['top_z'] + HOVER], grip=env.cfg['robot']['open'],
                                   vertical_weight=VERTICAL)
            rgb, _, seg, K, T = env.camera('wrist', noise=False)
            jaws = robot_mask(env, seg)
            clean = remove_jaws(rgb, jaws)
            box = target_box(insp, clean, project(K, T, np.r_[node['pos_3d'][:2], node['top_z']]))
            row = dict(seed=seed, brick=brick.name if brick else None, kind=brick.kind if brick else None,
                       localization_mm=round(dist * 1000, 1), reached=bool(reached),
                       tcp_error_mm=round(float(np.linalg.norm(env.xyz - np.r_[node['pos_3d'][:2], node['top_z'] + HOVER])) * 1000, 1),
                       jaws_in_crop=bool(box is not None and jaws[int(box[1]):int(box[3]), int(box[0]):int(box[2])].any()),
                       in_view=bool(brick and geom_pixels(env, seg, brick.name) > 300),
                       truth=truth(env, brick, seg) if brick else 'false detection')
            if box is None:
                row.update(verdict='RECHECK', classifier='RECHECK', cls='no brick in wrist view')
            else:
                probs, score = insp.judge(Inspector.crop(clean, box))
                cls, conf = insp.names[int(np.argmax(probs))], float(np.max(probs))
                row.update(cls=cls, cls_conf=round(conf, 3), patchcore=round(score, 3),
                           classifier=decide(cls, conf, None), verdict=decide(cls, conf, score > a.threshold))
                if writer is not None:
                    shown = np.ascontiguousarray(clean[..., ::-1])
                    cv2.rectangle(shown, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (0, 255, 0), 2)
                    still = np.hstack([tile(overlay, f'truth: {row["truth"]}'),
                                       tile(shown[..., ::-1], f'{row["verdict"]}: {cls} {conf:.2f}, PatchCore {score:.2f}', (0, 255, 255))])
                    for _ in range(45):
                        writer.write(still)
            rows.append(row)
        found = {r['brick'] for r in rows if r['brick']}
        rows += [dict(seed=seed, brick=b.name, kind=b.kind, truth='missed by the detector') for b in env.rnd.bricks if b.name not in found]
        return rows
    finally:
        env.close()


def collect(a):
    """Labelled wrist close-ups from the lab simulation, cropped and pre-processed as at inference."""
    from src.common import config
    from src.vision.sim_data import closeup_crop, sensor
    c, out, counts = config('vision_sim.yaml'), Path(a.collect), {}
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        r, split = np.random.default_rng(seed), 'test' if seed % 10 == 0 else 'val' if seed % 10 == 1 else 'train'
        env = SO101Env(dr_profile=a.profile, wrist_color_mode='rgb', cameras=('wrist',))
        try:
            obs, _ = env.reset(seed=seed, options={'task': 0, 'brick_count': a.bricks})
            teacher = Teacher(env)
            teacher.record, teacher.obs = False, obs
            for b in env.rnd.bricks:
                if b.fused:  # structural defect: nothing to see on the surface
                    continue
                p = env.brick_position(b.name)
                for view in range(2):
                    target = np.r_[p[:2] + r.normal(0, .01, 2), p[2] + b.size[2] / 2 + r.uniform(.035, .065)]
                    q, _ = teacher.solve(target, vertical_weight=r.uniform(.1, .5))
                    if teacher.position_error(q, target) > .02:
                        continue
                    q[-1] = r.uniform(.3, 1.) * env.cfg['robot']['open']  # the jaw opening varies
                    env.data.qpos[env.qidx] = q  # pose the arm directly; no physics step, so the bricks stay put
                    mj.mj_forward(env.model, env.data)
                    rgb, _, seg, _, _ = env.camera('wrist', noise=False)
                    if not b.defective:
                        label = 'good'
                    elif geom_pixels(env, seg, b.name + '_mark') >= MIN_MARK_PX:
                        label = mark_kind(env, b)
                    else:
                        continue  # the mark is hidden in this view
                    photo = remove_jaws(sensor(rgb, r, c['sensor']), robot_mask(env, seg))
                    crop, window = closeup_crop(photo, geom_mask(env, seg, lambda n: n.startswith(b.name + '_')), r, c['closeups'])
                    others = geom_mask(env, seg, lambda n: '_mark' in n and not n.startswith(b.name + '_'))
                    if crop is None or others[window].sum() >= MIN_MARK_PX:
                        continue
                    folder = out / 'inspect' / split / label
                    folder.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(folder / f'lab_{seed}_{b.name}_{view}.jpg'), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    counts[f'{split}/{label}'] = counts.get(f'{split}/{label}', 0) + 1
        finally:
            env.close()
    print(json.dumps(dict(sorted(counts.items())), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='runs/vision_v2')
    p.add_argument('--out', default='runs/vision_approach')
    p.add_argument('--seeds', type=int, default=20)
    p.add_argument('--first-seed', type=int, default=91000)
    p.add_argument('--bricks', type=int, default=4)
    p.add_argument('--profile', default='nominal', choices=['nominal', 'full_dr'])
    p.add_argument('--threshold', type=float, default=0.5, help='PatchCore threshold for the hybrid rule')
    p.add_argument('--calibrate', type=int, default=10, help='scenes (other seeds) whose good bricks set the PatchCore threshold')
    p.add_argument('--video', type=int, default=2, help='record this many scenes as MP4')
    p.add_argument('--collect', help='render labelled close-ups into this folder instead of evaluating')
    a = p.parse_args()
    if a.collect:
        return collect(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    insp = Inspector(Path(a.models), 'CPU')
    detector = YOLODetector(Path(a.models) / 'detect/weights/best_openvino_model', device='cpu')
    if a.calibrate:  # like on the real setup: score known-good bricks first, on seeds that are not evaluated
        good = [r['patchcore'] for s in range(a.first_seed + 1000, a.first_seed + 1000 + a.calibrate)
                for r in run_scene(s, insp, detector, a, None) if r.get('truth') == 'good' and 'patchcore' in r]
        a.threshold = max(good)
        print(f'PatchCore threshold from {len(good)} good bricks in {a.calibrate} calibration scenes: {a.threshold:.3f}', flush=True)
    rows = []
    for k, seed in enumerate(range(a.first_seed, a.first_seed + a.seeds)):
        writer = cv2.VideoWriter(str(out / f'seed{seed}.mp4'), cv2.VideoWriter_fourcc(*('avc1' if sys.platform == 'darwin' else 'mp4v')), 30, (960, 360)) if k < a.video else None
        try:
            rows += run_scene(seed, insp, detector, a, writer)
        finally:
            if writer is not None:
                writer.release()
        print(f'seed {seed}: ' + ', '.join(f"{r['truth']} -> {r.get('verdict', '-')}" for r in rows if r['seed'] == seed), flush=True)
    (out / 'approach.json').write_text(json.dumps(rows, indent=1))
    inspected = [r for r in rows if 'verdict' in r]
    summary = {'bricks': len(rows), 'detected': sum(r['truth'] != 'missed by the detector' and r['brick'] is not None for r in rows),
               'missed': sum(r['truth'] == 'missed by the detector' for r in rows),
               'false_detections': sum(r['truth'] == 'false detection' for r in rows),
               'localization_mm_median': float(np.median([r['localization_mm'] for r in inspected if r['brick']] or [0])),
               'reached': sum(r['reached'] for r in inspected), 'in_wrist_view': sum(r['in_view'] for r in inspected),
               'tcp_error_mm_median': float(np.median([r['tcp_error_mm'] for r in inspected] or [0])),
               'jaws_in_crop': sum(r['jaws_in_crop'] for r in inspected), 'patchcore_threshold': round(a.threshold, 3),
               'missed_by_kind': {k: sum(r['truth'] == 'missed by the detector' and r['kind'] == k for r in rows)
                                  for k in sorted({r['kind'] for r in rows if r['kind']})}}
    for rule in ('classifier', 'verdict'):
        table = {}
        for r in inspected:
            outcome = 'GOOD' if r[rule] == 'GOOD' else 'RECHECK' if r[rule] == 'RECHECK' else 'DEFECT'
            table.setdefault(r['truth'], {}).setdefault(outcome, 0)
            table[r['truth']][outcome] += 1
        summary['classifier only' if rule == 'classifier' else 'hybrid'] = table
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
