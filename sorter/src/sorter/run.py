"""Run and score the end-to-end sorter (src/sorter/pipeline.py) in the lab simulation.

    python -m src.sorter.run --models runs/vision_v5 --scenes 10 --video 1
    python -m src.sorter.run --models runs/vision_v5 --scenes 10 --disturb pull,box   # pulled-out bricks, moved boxes
    python -m src.sorter.run --models runs/vision_v5b --scenes 10 --disturb drop --near-boxes 2 --in-box 1   # box ledger

Scenes come from src/sorter/scenes.py: the lab's scenes with bricks upright, on a side or upside down, hollow
undersides, marks on any face, and the inspection station. Each scene has three receptacles: green (good), red
(defect) and the lab's optional third bowl, painted blue (circles). Scores compare where each brick ends up with
where its ground truth says it belongs; the coverage oracle (src/sorter/coverage.py) logs which faces were seen.
"""
import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform == 'darwin':
    os.environ.setdefault('MUJOCO_GL', 'cgl')

import cv2
import numpy as np

from src.sorter.coverage import merge, view_coverage
from src.sorter.pipeline import BIN_FOR, Skill, Sorter
from src.sorter.scenes import FACES, LabScene, SceneEnv, mark_direction
from src.sorter.collect import MIN_MARK_PX
from src.vision.approach import geom_mask, mark_kind
from src.vision.train import Inspector

BLUE = [.15, .35, .85, 1]
SEEN = .3   # a face counts as seen when the best view shows at least this share of it


def make_env(profile):
    return SceneEnv(dr_profile=profile, wrist_color_mode='rgb', cameras=('wrist',))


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
    """Overhead, wrist and station camera side by side, every third control tick."""

    def __init__(self, env, path, sorter):
        self.e, self.sorter, self.n = env, sorter, 0
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*('avc1' if sys.platform == 'darwin' else 'mp4v')), 10, (1440, 360))

    def frame(self, caption=''):
        panels = [cv2.resize(self.e.camera(c, noise=False)[0], (480, 360)) for c in ('top', 'wrist', 'inspect')]
        img = np.ascontiguousarray(np.hstack(panels)[..., ::-1])
        cv2.rectangle(img, (0, 0), (1440, 24), (0, 0, 0), -1)
        cv2.putText(img, caption or (self.sorter.events[-1][0] if self.sorter.events else ''), (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(img)

    def close(self):
        self.writer.release()


def disturb(sorter, env, rng, kinds):
    """Once per scene, during a transport:
    pull  a hand pulls the held brick down and away, harder every 67 ms, until it leaves the jaws and drops;
    slip  a light downward tug (~15 g for 1/3 s) that a good grasp survives;
    box   the target box is moved by 10 cm while the arm is on its way;
    drop  as pull, but only once the held brick is over a receptacle, 3 cm or more above its rim: on the way over
          another box, or over its own on arrival. The brick falls into a box (or bounces out). In the third
          transport of the scene, so the boxes already hold bricks."""
    state = {'done': False, 'carries': 0}
    carry = sorter.carry

    def carry_disturbed(role):
        state['carries'] += 1
        if state['done'] or (list(kinds) == ['drop'] and state['carries'] < 3):
            return carry(role)
        state['done'] = True
        kind, ticks, gone = str(rng.choice(kinds)), [0], [False]
        held = min(env.rnd.bricks, key=lambda b: np.linalg.norm(env.brick_position(b.name) - env.xyz))
        bid = env.model.body(held.name).id
        mocap = int(env.model.body_mocapid[env.model.body(role).id])
        away = np.r_[rng.normal(0, .3, 2), -1.]
        away /= np.linalg.norm(away)

        def over_box():
            p = env.brick_position(held.name)
            for name, spec in env.rnd.bin_specs.items():
                d = env.rnd.table_rotation.T @ (p - env.bin_position(name))
                inside = np.linalg.norm(d[:2]) < spec['radius'] if spec['kind'] == 'bowl' else np.all(abs(d[:2]) < np.array(env.cfg['bins']['inner_half']) - .01)
                if inside and d[2] > spec['rim'] + .03:
                    return True
            return False

        def hook():
            ticks[0] += 1
            if kind == 'drop' and not gone[0] and ticks[0] >= 4 and (state.get('pulling') or over_box()):
                # pulled straight down until it is 2.5 cm out of the jaws (then it falls on its own), 12 tries at most:
                # a force left on a brick lying in the box pushes it through the floor
                state['pulling'] = state.get('pulling', 0) + 1
                g = min(2. ** (state['pulling'] - 1), 300.)
                if np.linalg.norm(env.brick_position(held.name) - env.xyz) > .025 or state['pulling'] > 12:
                    gone[0] = True
                    env.data.xfrc_applied[bid] = 0
                    sorter.events.append(('dropped', f'{g:.0f} g'))
                else:
                    env.data.xfrc_applied[bid, :3] = env.model.body_mass[bid] * 9.81 * g * np.array([0, 0, -1.])
            elif kind == 'pull' and ticks[0] >= 4 and not gone[0]:
                g = min(2. ** (ticks[0] - 4), 300.)  # 1 g, 2 g, 4 g ... until the jaws lose it
                env.data.xfrc_applied[bid, :3] = env.model.body_mass[bid] * 9.81 * g * away
                if np.linalg.norm(env.brick_position(held.name) - env.xyz) > .04:
                    gone[0] = True
                    env.data.xfrc_applied[bid] = 0
                    sorter.events.append(('pulled out', f'{g:.0f} g'))
            elif kind == 'slip' and 4 <= ticks[0] < 14:
                env.data.xfrc_applied[bid, :3] = env.model.body_mass[bid] * 150 * np.array([0, 0, -1.])
            elif kind == 'slip' and ticks[0] == 14:
                env.data.xfrc_applied[bid] = 0
            elif kind == 'box' and ticks[0] == 3:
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


def load_skills(variant, root, device='auto', policy='grasp_release_smolvla', main=None, views=None):
    """scripted: IK and scripted grasp/release; A: SmolVLA grasp + IK transport + SmolVLA release (the run `policy`).
    main: a checkpoint of `main`'s bench VLA that takes the grasp instead (src/sorter/main_vla.py); views: a folder
    for the marked top views it gets."""
    from src.sorter.demos import PROMPTS
    if main:
        from src.sorter.main_vla import BENCH_PROMPT, MainSkill
        skills = load_skills(variant, root, device, policy)
        import torch  # main's model runs in PyTorch: about 20 s a chunk on a 4-core CPU, under 0.5 s on an L4
        skills['grasp'] = MainSkill(main, 'pick', BENCH_PROMPT, box='bin_good', save_views=views,
                                    device='cuda' if torch.cuda.is_available() else 'cpu')
        return skills
    if variant == 'scripted':
        return {}
    if device == 'auto':  # SmolVLA takes ~9 s per chunk on a laptop CPU, ~1 s on its GPU
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    ir = Path(root) / policy / 'openvino' / 'model.xml'
    use_ir = device == 'cpu' and ir.exists() and ir.with_suffix('.json').exists()  # OpenVINO: 1.2 s a chunk, not 7
    grasp = Skill(Path(root) / policy, PROMPTS['grasp'], device, ir=ir if use_ir else None)
    release = Skill.__new__(Skill)
    release.__dict__.update(grasp.__dict__, prompt=PROMPTS['release'])
    return {'grasp': grasp, 'release': release}


def view_hook(env, cover, judged, sorter=None, capture=None, prefix=''):
    """Per judged view, for the true brick nearest the point the sorter looked at: the coverage oracle, and the
    view's ground truth next to the classifier's verdict and PatchCore's score (good, the visible mark's class, or
    hidden: a mark that is not visible in this view). For the station these are bricks really held in the jaws, a
    check on the training data's kinematically posed ones. capture: a folder that gets every station crop as the
    models saw it, under its ground truth (capture/<truth>/<prefix>_<brick>_<n>.jpg), for a refit of PatchCore on
    the sorter's own views (src/sorter/refit.py)."""
    def hook(camera, point, view):
        brick = min(env.rnd.bricks, key=lambda b: np.linalg.norm(env.brick_position(b.name) - np.asarray(point)))
        if np.linalg.norm(env.brick_position(brick.name) - np.asarray(point)) >= .05:
            return
        merge(cover.setdefault(brick.name, {}), view_coverage(env, brick, camera))
        seg = env.camera(camera, noise=False)[2]
        marks = int(geom_mask(env, seg, lambda n: n.startswith(brick.name + '_mark')).sum())
        truth = 'good' if not brick.defective else mark_kind(env, brick) if marks >= MIN_MARK_PX else 'hidden'
        judged.append(dict(camera=camera, brick=brick.name, kind=brick.kind, pose=brick.pose, truth=truth,
                           said=view[0] if view else None, conf=round(view[1], 3) if view else None,
                           score=round(float(view[2]), 3) if view and len(view) > 2 else None))
        if capture and camera == 'inspect' and view is not None and sorter is not None and sorter.last_crop_img is not None:
            folder = Path(capture) / truth
            folder.mkdir(parents=True, exist_ok=True)
            n = sum(1 for j in judged if j['brick'] == brick.name and j['camera'] == camera)
            cv2.imwrite(str(folder / f'{prefix}_{brick.name}_{n}.jpg'), sorter.last_crop_img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return hook


def loss_truth(env, sorter):
    """After the sorter declared a brick lost: was it? The true brick nearest the jaws and its distance, the jaw angle
    and the angle at the last grasp checks."""
    d = min(np.linalg.norm(env.brick_position(b.name) - env.xyz) for b in env.rnd.bricks) * 1000
    held = d < 15 and env.q[5] > (sorter.empty if sorter.empty is not None else sorter.closed) + .03  # between the jaws
    return f'{"still held" if held else "gone"}: {d:.0f} mm, jaw {env.q[5]:.2f}, checks {sorter.jaw_trace}'


def view_table(views):
    """Per ground truth (views whose mark is hidden left out): how often the view was not seen (None), called good,
    or called a defect."""
    table = {}
    for v in views:
        if v['truth'] == 'hidden':
            continue
        row = table.setdefault(v['truth'], {'n': 0, 'not seen': 0, 'good': 0, 'defect': 0})
        row['n'] += 1
        row['not seen' if v['said'] is None else 'good' if v['said'] == 'good' else 'defect'] += 1
    return table


def decision_stats(results):
    """The overhead pre-sort in shadow mode against the truth, and the station PatchCore scores per view by truth."""
    calls = []
    for r in results:
        expected = {b['brick']: b['expected'] for b in r['bricks']}
        for entry in r['log']:
            if entry.get('triage_seen') and entry['brick'] in expected:
                calls.append(BIN_FOR.get(entry['triage_seen'], 'bin_reject') == expected[entry['brick']])
    views = [v for r in results for v in r['views'] if v['camera'] == 'inspect' and v.get('score') is not None]

    def spread(rows):
        s = np.array([v['score'] for v in rows])
        return {'n': len(s), 'median': round(float(np.median(s)), 3), **{f'above_{t}': round(float(np.mean(s > t)), 3) for t in (.4, .6, .8)}} if len(s) else {'n': 0}
    return {'triage_shadow': {'calls': len(calls), 'right': int(sum(calls))},
            'station_patchcore': {'plain': spread([v for v in views if v['truth'] == 'good']),
                                  'mark_visible': spread([v for v in views if v['truth'] not in ('good', 'hidden')]),
                                  'mark_hidden': spread([v for v in views if v['truth'] == 'hidden'])}}


def summarize(results, ms, out):
    """Write results.json and summary.json (after every scene, so a crash keeps what was done)."""
    bricks = [b for r in results for b in r['bricks']]
    defective = [b for b in bricks if b['expected'] != 'bin_good']
    shown = [b for b in bricks if b['coverage']]
    count = lambda rows: {'n': len(rows), 'right': sum(b['expected'] == b['ended'] for b in rows)}
    summary = {'scenes': len(results), 'bricks': len(bricks),
               'right_box': sum(b['expected'] == b['ended'] for b in bricks),
               'right_box_strict': sum(b['expected'] == b['ended_strict'] for b in bricks),
               'wrong_box': sum(b['ended'] not in (b['expected'], 'table') for b in bricks),
               'left_on_table': sum(b['ended'] == 'table' for b in bricks),
               'by_expected_box': {box: count([b for b in bricks if b['expected'] == box]) for box in ('bin_good', 'bin_reject', 'bin_structural')},
               'by_pose': {pose: {**count([b for b in bricks if b['pose'] == pose]), 'slips': sum(b['slips'] for b in bricks if b['pose'] == pose)}
                           for pose in ('upright', 'side', 'upside_down')},
               'defects_by_mark_direction': {d: {**count([b for b in defective if b['mark_dir'] == d]),
                                                 'into_green': sum(b['ended'] == 'bin_good' for b in defective if b['mark_dir'] == d)}
                                             for d in ('up', 'side', 'down')},
               'defects_by_mark_face': {f: {**count([b for b in defective if b['mark_face'] == f]),
                                            'into_green': sum(b['ended'] == 'bin_good' for b in defective if b['mark_face'] == f)}
                                        for f in FACES},
               'good_rejected': sum(b['expected'] == 'bin_good' and b['ended'] in ('bin_reject', 'bin_structural') for b in bricks),
               'defects_into_green': sum(b['ended'] == 'bin_good' for b in defective),
               'learned_skills': {k: {'ok': sum(e[0] == k and e[1] == 'ok' for r in results for e in r['events']),
                                      'failed': sum(e[0] == k and e[1] != 'ok' for r in results for e in r['events'])}
                                  for k in ('vla grasp', 'vla release', 'main pick', 'main place')},
               'fallbacks': sum(e[0] == 'fallback' for r in results for e in r['events']),
               **decision_stats(results),
               'wrong_box_flagged': sum(b['ended'] not in (b['expected'], 'table') and b.get('flagged', False) for b in bricks),
               'flags': sum(len(r.get('flags', [])) for r in results),
               'flags_without_wrong_brick': sum(1 for r in results for f in r.get('flags', [])
                                                if not any(b['ended'] == f['box'] and b['expected'] != f['box'] for b in r['bricks'])),
               'by_placement': {k: count([b for b in bricks if (b.get('placed') or 'free').split()[0] == k]) for k in ('free', 'near', 'in')},
               'coverage_mean': {f: round(float(np.mean([b['coverage'].get(f, 0) for b in shown])), 2) for f in FACES} if shown else {},
               'all_faces_seen': sum(all(b['coverage'].get(f, 0) >= SEEN for f in FACES) for b in shown),
               'inspected_bricks': len(shown),
               'views': {camera: view_table([v for r in results for v in r['views'] if v['camera'] == camera]) for camera in ('wrist', 'inspect')},
               'sim_seconds_per_brick': round(sum(r['sim_seconds'] for r in results) / max(1, len(bricks)), 1),
               'losses': {f'{truth} ({check})': sum(1 for r in results for e, nxt in zip(r['events'], r['events'][1:])
                                                     if e[0] == 'lost' and nxt[0] == 'lost truth' and nxt[1].startswith(truth) and e[1].startswith(check))
                          for truth in ('still held', 'gone') for check in ('gripper closed', 'held brick gone')},
               'events': {kind: sum(e[0] == kind for r in results for e in r['events'])
                          for kind in sorted({e[0] for r in results for e in r['events']})},
               'latency_ms_median': {k: round(float(np.median(v)), 1) for k, v in ms.items() if v}}
    (out / 'results.json').write_text(json.dumps(results, indent=1, default=str))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


def run_scene(seed, insp, skills, bricks=4, profile='nominal', disturb_kinds=None, station=True, video=None, log=print,
              extra_marks=0., offcentre=False, near_boxes=0, in_box=0, camera_poses=None, capture=None):
    """One scene: sort it, then score every brick. video: path of an MP4 to record (overhead, wrist, station).
    extra_marks: chance that an unmarked box brick gets a mark too (defect-heavy scenes for per-face recall);
    offcentre: marks shrunk and shifted on their face; near_boxes / in_box: bricks against a receptacle's wall /
    inside one from the start; camera_poses: name -> base_from_optical the sorter believes instead of the scene's
    (from a ChArUco calibration, src/sorter/calibrate.py); capture: a folder for the station crops (view_hook)."""
    LabScene.extra_marks, LabScene.offcentre, LabScene.near_boxes, LabScene.in_box = extra_marks, offcentre, near_boxes, in_box
    env = make_env(profile)
    try:
        env.reset(seed=seed, options={'task': 0, 'brick_count': bricks})
        paint_special_box(env)
        spawn = {b.name: mark_direction(env, b) for b in env.rnd.bricks}
        sorter = Sorter(env, insp, log=log, skills=skills, station=station)
        sorter.camera_poses = dict(camera_poses or {})
        sorter.arm.obs = env.observe()
        cover, judged = {}, []
        sorter.on_view = view_hook(env, cover, judged, sorter, capture, f'seed{seed}')
        sorter.identify = lambda p: min(env.rnd.bricks, key=lambda b: np.linalg.norm(env.brick_position(b.name)[:2] - p[:2])).name
        sorter.diagnose = lambda: loss_truth(env, sorter)
        recorder = Video(env, video, sorter) if video else None
        if recorder:
            sorter.arm.hooks.append((3, recorder.frame))
        if disturb_kinds:
            disturb(sorter, env, np.random.default_rng(seed), disturb_kinds)
        log(f'seed {seed}:')
        t0 = env.data.time
        entries = sorter.run(env.rnd.bricks)
        if recorder:
            recorder.close()
        flagged = {f['box'] for f in sorter.flags}
        scored = [dict(brick=b.name, kind=b.kind, pose=b.pose, mark_face=b.mark_face, mark_dir=spawn[b.name], placed=getattr(b, 'placed', None),
                       expected=expected_box(env, b), ended=final_place(env, b), ended_strict=final_place(env, b, strict=True),
                       flagged=final_place(env, b) in flagged,
                       coverage={f: round(v[0], 2) for f, v in cover.get(b.name, {}).items()},
                       slips=sum(entry['slips'] for entry in entries if entry['brick'] == b.name))
                  for b in env.rnd.bricks]
        result = dict(seed=seed, sim_seconds=round(float(env.data.time - t0), 1), bricks=scored, log=entries,
                      views=judged, events=[list(map(str, e)) for e in sorter.events], flags=sorter.flags,
                      ledger=[{**entry, 'xy': np.round(entry['xy'], 3).tolist()} for entry in sorter.ledger])
        ok = sum(b['expected'] == b['ended'] for b in scored)
        log(f'  -> {ok}/{len(scored)} in the right box, {result["sim_seconds"]} s, events: {[e[0] for e in sorter.events]}')
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='runs/vision_v5', help='detector with brick and bin classes, classifier, PatchCore')
    p.add_argument('--out', default='runs/sorter')
    p.add_argument('--scenes', type=int, default=10)
    p.add_argument('--first-seed', type=int, default=93000)
    p.add_argument('--bricks', type=int, default=4)
    p.add_argument('--profile', default='nominal', choices=['nominal', 'full_dr'])
    p.add_argument('--video', type=int, default=1)
    p.add_argument('--disturb', help='comma list of pull, slip, box: one of them per scene during a transport')
    p.add_argument('--no-station', action='store_true', help='decide from the views above only (no station camera)')
    p.add_argument('--variant', default='scripted', choices=['scripted', 'A'])
    p.add_argument('--policies', default='runs/policies', help='checkpoints from src/sorter/modal_policies.py')
    p.add_argument('--policy', default='grasp_release_smolvla', help='the SmolVLA run for variant A')
    p.add_argument('--policy-device', default='auto', help='PyTorch device for learned skills (auto: cuda, mps or cpu)')
    p.add_argument('--extra-marks', type=float, default=0., help='mark this share of the unmarked box bricks too')
    p.add_argument('--offcentre', action='store_true', help='marks shrunk and shifted anywhere on their face')
    p.add_argument('--near-boxes', type=int, default=0, help='bricks per scene against a receptacle wall')
    p.add_argument('--in-box', type=int, default=0, help='bricks per scene inside a receptacle from the start')
    p.add_argument('--site-cameras', help='camera poses from a ChArUco calibration (configs/site_cameras.yaml)')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    insp = Inspector(Path(a.models), 'CPU')
    skills = load_skills(a.variant, a.policies, a.policy_device, a.policy)
    from src.sorter.calibrate import site_poses
    poses = site_poses(a.site_cameras) if a.site_cameras else {}
    results = []
    for k, seed in enumerate(range(a.first_seed, a.first_seed + a.scenes)):
        results.append(run_scene(seed, insp, skills, a.bricks, a.profile, a.disturb.split(',') if a.disturb else None,
                                 not a.no_station, out / f'seed{seed}.mp4' if k < a.video else None,
                                 log=lambda *m: print(*m, flush=True), extra_marks=a.extra_marks, offcentre=a.offcentre,
                                 near_boxes=a.near_boxes, in_box=a.in_box, camera_poses=poses))
        summarize(results, insp.ms, out)
    print(json.dumps(summarize(results, insp.ms, out), indent=1))


if __name__ == '__main__':
    main()
