"""Run and score the end-to-end sorter (src/sorter/pipeline.py) in the lab simulation.

    python -m src.sorter.run --models runs/vision_v4 --scenes 10 --video 1
    python -m src.sorter.run --models runs/vision_v4 --scenes 10 --disturb      # slips and moved boxes

Each scene gets three receptacles: green (good), red (defect) and the lab's optional third bowl, painted blue
(special defects: circles). Scores compare where each brick ends up with where its ground truth says it belongs.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import cv2
import numpy as np

from src.common import config
from src.sim.env import SO101Env
from src.sorter.pipeline import BIN_FOR, Skill, Sorter
from src.vision.approach import mark_kind
from src.vision.train import Inspector

BLUE = [.15, .35, .85, 1]


def make_env(profile):
    cfg = copy.deepcopy(config())
    cfg['bins']['structural_bin'] = True
    return SO101Env(cfg=cfg, dr_profile=profile, wrist_color_mode='rgb', cameras=('wrist',))


def paint_special_box(env):
    m = env.model
    for g in range(m.ngeom):
        if m.body(int(m.geom_bodyid[g])).name == 'bin_structural':
            m.geom_rgba[g] = BLUE


def expected_box(env, brick):
    if not brick.defective:
        return 'bin_good'
    return 'bin_reject' if brick.fused else BIN_FOR.get(mark_kind(env, brick), 'bin_reject')


def final_place(env, brick, strict=False):
    """The receptacle the brick ended in, or 'table'. A brick counts as in a receptacle when its centre lies inside
    the inner outline (box) or radius (bowl) and below the rim plus a brick. The lab's own `in_bin` (strict=True)
    also needs the brick's whole tilted bounding box inside, which fails for bricks leaning on a wall or a pile."""
    if strict:
        return next((name for name in env.rnd.bins if env.in_bin(brick.name, name)), 'table')
    for name in env.rnd.bins:
        spec = env.rnd.bin_specs[name]
        p = env.rnd.table_rotation.T @ (env.brick_position(brick.name) - env.bin_position(name))
        inside = np.linalg.norm(p[:2]) < spec['radius'] if spec['kind'] == 'bowl' else np.all(abs(p[:2]) < np.array(env.cfg['bins']['inner_half']))
        if inside and p[2] < spec['rim'] + .04:
            return name
    return 'table'


class Video:
    """Overhead and wrist camera side by side, every third control tick."""

    def __init__(self, env, path, sorter):
        self.e, self.sorter, self.n = env, sorter, 0
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*('avc1' if sys.platform == 'darwin' else 'mp4v')), 10, (960, 360))

    def frame(self, caption=''):
        top = cv2.resize(self.e.camera('top', noise=False)[0], (480, 360))
        wrist = cv2.resize(self.e.camera('wrist', noise=False)[0], (480, 360))
        img = np.ascontiguousarray(np.hstack([top, wrist])[..., ::-1])
        cv2.rectangle(img, (0, 0), (960, 24), (0, 0, 0), -1)
        cv2.putText(img, caption or (self.sorter.events[-1][0] if self.sorter.events else ''), (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(img)

    def close(self):
        self.writer.release()


def disturb(sorter, env, rng):
    """Once per scene, during a transport: either make the brick slip out or move the target box away."""
    state = {'done': False}
    carry = sorter.carry

    def carry_disturbed(role):
        if state['done']:
            return carry(role)
        state['done'] = True
        kind, ticks = str(rng.choice(['slip', 'box'])), [0]
        held = min(env.rnd.bricks, key=lambda b: np.linalg.norm(env.brick_position(b.name) - env.xyz))
        bid = env.model.body(held.name).id
        box = env.model.body(role).id
        mocap = int(env.model.body_mocapid[box])

        def hook():
            ticks[0] += 1
            if kind == 'slip' and 4 <= ticks[0] < 14:  # pull the brick out of the jaws (a hand), ~15 g for 1/3 s
                env.data.xfrc_applied[bid, :3] = env.model.body_mass[bid] * 150 * np.array([0, 0, -1.])
            elif kind == 'slip' and ticks[0] == 14:
                env.data.xfrc_applied[bid] = 0
            elif kind == 'box' and ticks[0] == 3:  # someone moves the box while the arm is on its way
                start = env.data.mocap_pos[mocap].copy()
                env.data.mocap_pos[mocap] = start + np.r_[-np.sign(start[0] - .3) * .1, 0, 0]
        sorter.arm.hooks.append((2, hook))
        sorter.events.append(('disturbance', kind))
        try:
            return carry(role)
        finally:
            sorter.arm.hooks.remove((2, hook))
            env.data.xfrc_applied[bid] = 0
    sorter.carry = carry_disturbed


def load_skills(variant, root, device='auto'):
    """scripted: IK and scripted grasp/release; A: SmolVLA grasp + IK + SmolVLA release; B: the same with ACT;
    C: one SmolVLA grasps, carries and releases."""
    from src.sorter.demos import PROMPTS
    if variant == 'scripted':
        return {}
    if device == 'auto':  # SmolVLA takes ~9 s per chunk on a laptop CPU, ~1 s on its GPU
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    root = Path(root)
    if variant == 'A':
        grasp = Skill(root / 'grasp_release_smolvla', PROMPTS['grasp'], device)
        release = Skill.__new__(Skill)
        release.__dict__.update(grasp.__dict__, prompt=PROMPTS['release'])
        return {'grasp': grasp, 'release': release}
    if variant == 'B':
        return {'grasp': Skill(root / 'grasp_act', PROMPTS['grasp'], device), 'release': Skill(root / 'release_act', PROMPTS['release'], device)}
    return {'full': Skill(root / 'full_smolvla', '', device)}


def summarize(results, insp, out):
    """Write results.json and summary.json (after every scene, so a crash keeps what was done)."""
    bricks = [b for r in results for b in r['bricks']]
    summary = {'scenes': len(results), 'bricks': len(bricks),
               'right_box': sum(b['expected'] == b['ended'] for b in bricks),
               'right_box_strict': sum(b['expected'] == b['ended_strict'] for b in bricks),
               'wrong_box': sum(b['ended'] not in (b['expected'], 'table') for b in bricks),
               'left_on_table': sum(b['ended'] == 'table' for b in bricks),
               'by_expected_box': {box: {'n': sum(b['expected'] == box for b in bricks), 'right': sum(b['expected'] == box == b['ended'] for b in bricks)}
                                   for box in ('bin_good', 'bin_reject', 'bin_structural')},
               'sim_seconds_per_brick': round(sum(r['sim_seconds'] for r in results) / max(1, len(bricks)), 1),
               'events': {kind: sum(e[0] == kind for r in results for e in r['events'])
                          for kind in sorted({e[0] for r in results for e in r['events']})},
               'latency_ms_median': {k: round(float(np.median(v)), 1) for k, v in insp.ms.items() if v}}
    (out / 'results.json').write_text(json.dumps(results, indent=1, default=str))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='runs/vision_v4', help='detector with brick and bin classes, classifier, PatchCore')
    p.add_argument('--out', default='runs/sorter')
    p.add_argument('--scenes', type=int, default=10)
    p.add_argument('--first-seed', type=int, default=93000)
    p.add_argument('--bricks', type=int, default=4)
    p.add_argument('--profile', default='nominal', choices=['nominal', 'full_dr'])
    p.add_argument('--video', type=int, default=1)
    p.add_argument('--disturb', action='store_true', help='one slip or moved box per scene')
    p.add_argument('--no-underside', action='store_true', help='do not show good bricks to the side camera')
    p.add_argument('--variant', default='scripted', choices=['scripted', 'A', 'B', 'C'])
    p.add_argument('--policies', default='runs/policies', help='checkpoints from src/sorter/modal_policies.py')
    p.add_argument('--policy-device', default='auto', help='PyTorch device for learned skills (auto: cuda, mps or cpu)')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    insp = Inspector(Path(a.models), 'CPU')
    skills = load_skills(a.variant, a.policies, a.policy_device)
    results = []
    for k, seed in enumerate(range(a.first_seed, a.first_seed + a.scenes)):
        env = make_env(a.profile)
        try:
            env.reset(seed=seed, options={'task': 0, 'brick_count': a.bricks})
            paint_special_box(env)
            sorter = Sorter(env, insp, log=print, skills=skills, underside=not a.no_underside)
            sorter.arm.obs = env.observe()
            video = Video(env, out / f'seed{seed}.mp4', sorter) if k < a.video else None
            if video:
                sorter.arm.hooks.append((3, video.frame))
            if a.disturb:
                disturb(sorter, env, np.random.default_rng(seed))
            print(f'seed {seed}:', flush=True)
            t0 = env.data.time
            log = sorter.run(env.rnd.bricks)
            if video:
                video.close()
            bricks = [dict(brick=b.name, kind=b.kind, expected=expected_box(env, b), ended=final_place(env, b),
                           ended_strict=final_place(env, b, strict=True)) for b in env.rnd.bricks]
            results.append(dict(seed=seed, sim_seconds=round(float(env.data.time - t0), 1), bricks=bricks, log=log,
                                events=[list(map(str, e)) for e in sorter.events]))
            ok = sum(b['expected'] == b['ended'] for b in bricks)
            print(f'  -> {ok}/{len(bricks)} in the right box, {results[-1]["sim_seconds"]} s, events: {[e[0] for e in sorter.events]}', flush=True)
            summarize(results, insp, out)
        finally:
            env.close()
    print(json.dumps(summarize(results, insp, out), indent=1))


if __name__ == '__main__':
    main()
