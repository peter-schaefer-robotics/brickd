"""Run the sorter's evaluation scenes on Modal, one scene per container, so the laptop stays free.

    modal run src/sorter/modal_eval.py::main --models vision_v5 --out runs/sorter_v5
    modal run src/sorter/modal_eval.py::main --models vision_v5 --first-seed 94000 --scenes 6 --disturb pull --out runs/sorter_v5_pull
    modal run src/sorter/modal_eval.py::main --models vision_v5 --variant A --policy grasp_release_smolvla_v2 --out runs/sorter_v5_A
    modal run src/sorter/modal_eval.py::main --models vision_v5b --disturb drop --near-boxes 2 --in-box 1 --out runs/sorter_boxes
    modal run src/sorter/modal_eval.py::main_bench_main   # main's bench SmolVLA onto the volume (src/sorter/main_vla.py)

The vision models (runs/<models>/) and SmolVLA checkpoints (runs/policies/<policy>/) are read from the volume
"so101-vision"; rendering uses software OpenGL. Each container sorts one scene with src.sorter.run.run_scene and
returns its result; <out>/results.json and summary.json are written locally, with the first scene's video.
"""
import json
import sys
from pathlib import Path

import modal

VOLUME = 'so101-vision'
LAB = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/lab')
app = modal.App('so101-sorter-eval')
volume = modal.Volume.from_name(VOLUME)
image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('libosmesa6', 'libglib2.0-0', 'libgl1', 'ffmpeg')
         .uv_pip_install('mujoco==3.3.7', 'gymnasium', 'numpy', 'scipy', 'pyyaml', 'opencv-python-headless', 'PyOpenGL',
                         'pillow', 'ultralytics==8.4.220', 'openvino==2026.3.1', 'torch==2.10.0', 'torchvision==0.25.0',
                         'lerobot[smolvla]==0.4.4')
         .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa'})
         .add_local_dir(LAB / 'src', '/root/lab/src', ignore=['**/__pycache__'])
         .add_local_dir(LAB / 'configs', '/root/lab/configs')
         .add_local_dir(LAB / 'assets/so101/menagerie', '/root/lab/assets/so101/menagerie'))
# main's bench VLA (src/sorter/main_vla.py) was trained with a newer LeRobot from GitHub, whose checkpoints
# 0.4.4 cannot read; its scenes run in this image (scene_main). torch stays at the sorter's 2.10: with the 2.15 that
# LeRobot pulls in by itself, the scenes crashed (SIGSEGV).
LEROBOT_MAIN = 'aa2cdaeffedf0919f8a9e3ca26fa21d5fdbb3cea'
image_main = (modal.Image.debian_slim(python_version='3.12')
              .apt_install('libosmesa6', 'libglib2.0-0', 'libgl1', 'ffmpeg', 'git')
              .uv_pip_install('mujoco==3.3.7', 'gymnasium', 'numpy', 'scipy', 'pyyaml', 'opencv-python-headless', 'PyOpenGL',
                              'pillow', 'ultralytics==8.4.220', 'openvino==2026.3.1', 'torch==2.10.0', 'torchvision==0.25.0',
                              f'lerobot[smolvla] @ git+https://github.com/huggingface/lerobot.git@{LEROBOT_MAIN}')
              .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa'})
              .add_local_dir(LAB / 'src', '/root/lab/src', ignore=['**/__pycache__'])
              .add_local_dir(LAB / 'configs', '/root/lab/configs')
              .add_local_dir(LAB / 'assets/so101/menagerie', '/root/lab/assets/so101/menagerie'))


@app.function(image=image, cpu=4.0, memory=6144, volumes={'/vol': volume}, timeout=3 * 3600, max_containers=12, retries=1)
def scene(seed: int, models: str, bricks: int, disturb: str, station: bool, variant: str, policy: str, video: bool,
          extra_marks: float = 0., tag: str = '', offcentre: bool = False, near_boxes: int = 0, in_box: int = 0,
          capture: bool = False, vla_only: bool = False, main: str = ''):
    """One scene; returns (result, latency samples per model, video bytes or None). capture: every station crop
    goes to /vol/evals/<tag>/crops/<truth>/ (for src/sorter/refit.py). main: a checkpoint of `main`'s bench VLA on
    the volume that grasps instead (src/sorter/main_vla.py); its marked top views go to /vol/evals/<tag>/views/."""
    import os
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    from src.sorter.run import load_skills, run_scene
    from src.vision.train import Inspector
    import src.sorter.pipeline as pipeline
    pipeline.VLA_FALLBACK = not vla_only  # vla_only: no scripted grasp after a failed learned one
    insp = Inspector(Path(f'/vol/runs/{models}'), 'CPU')
    skills = load_skills(variant, '/vol/runs/policies', 'cpu', policy, main=f'/vol/{main}' if main else None,
                         views=f'/vol/evals/{tag}/views/seed{seed}' if main and tag else None)
    path = Path(f'/tmp/seed{seed}.mp4') if video else None
    result = run_scene(seed, insp, skills, bricks, 'nominal', disturb.split(',') if disturb else None, station, path,
                       log=lambda *m: print(*m, flush=True), extra_marks=extra_marks, offcentre=offcentre,
                       near_boxes=near_boxes, in_box=in_box, capture=f'/vol/evals/{tag}/crops' if capture and tag else None)
    clip = path.read_bytes() if path and path.exists() else None
    if tag:  # kept on the volume too: a dropped laptop connection cancels the scenes still running, not finished ones
        keep = Path(f'/vol/evals/{tag}')
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f'seed{seed}.json').write_text(json.dumps({'result': result, 'ms': insp.ms}, default=str))
        if clip:
            (keep / f'seed{seed}.mp4').write_bytes(clip)
        volume.commit()
    return result, insp.ms, clip


@app.function(image=image_main, gpu='L4', cpu=4.0, memory=8192, volumes={'/vol': volume}, timeout=3 * 3600,
              max_containers=12, retries=1)
def scene_main(*args):
    """scene() with main's VLA grasping, in the image with main's LeRobot. On an L4: in PyTorch on a CPU, main's
    model took about 20 s a chunk, and a scene more than 90 minutes."""
    return scene.local(*args)


@app.local_entrypoint()
def main(models: str = 'vision_v5', out: str = 'runs/sorter', scenes: int = 10, first_seed: int = 93000, bricks: int = 4,
         disturb: str = '', station: bool = True, variant: str = 'scripted', policy: str = 'grasp_release_smolvla',
         extra_marks: float = 0., video: bool = True, offcentre: bool = False, near_boxes: int = 0, in_box: int = 0,
         videos: int = 1, capture: bool = False, vla_only: bool = False, main: str = ''):
    sys.path.insert(0, str(LAB))
    from src.sorter.run import summarize
    out_dir = LAB / out
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(first_seed, first_seed + scenes))
    tag = Path(out).name
    jobs = [(s, models, bricks, disturb, station, variant, policy, video and k < videos, extra_marks, tag, offcentre, near_boxes, in_box,
             capture, vla_only, main) for k, s in enumerate(seeds)]
    results, ms = [], {}
    for got in (scene_main if main else scene).starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(got, BaseException):  # one failed scene (e.g. its container was preempted twice): go on
            print(f'a scene failed: {got!r}', flush=True)
            continue
        result, latency, clip = got
        results.append(result)
        for k, v in latency.items():
            ms.setdefault(k, []).extend(v)
        if clip:
            (out_dir / f'seed{result["seed"]}.mp4').write_bytes(clip)
        ok = sum(b['expected'] == b['ended'] for b in result['bricks'])
        print(f'seed {result["seed"]}: {ok}/{len(result["bricks"])} in the right box', flush=True)
        summarize(sorted(results, key=lambda r: r['seed']), ms, out_dir)
    print(json.dumps(summarize(sorted(results, key=lambda r: r['seed']), ms, out_dir), indent=1))


@app.function(image=image, cpu=4.0, memory=6144, volumes={'/vol': volume}, timeout=3 * 3600, retries=1)
def real_scene(seed: int, models: str, extra_marks: float = 0., offcentre: bool = False):
    """One scene through the real-arm runner (src/sorter/real.py), with a simulated scene playing arm and cameras."""
    import os
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    from src.sorter.real import sim_test
    return sim_test(seed, f'/vol/runs/{models}', extra_marks=extra_marks, offcentre=offcentre)


@app.local_entrypoint()
def real_main(models: str = 'vision_v6r', first_seed: int = 98002, scenes: int = 2, extra_marks: float = 0.,
              offcentre: bool = False):
    jobs = [(s, models, extra_marks, offcentre) for s in range(first_seed, first_seed + scenes)]
    for got in real_scene.starmap(jobs, order_outputs=False, return_exceptions=True):
        print(repr(got) if isinstance(got, BaseException) else json.dumps(got, default=str), flush=True)


@app.function(image=image, cpu=2.0, memory=4096, volumes={'/vol': volume}, timeout=3600)
def collect(name: str, start: int, count: int):
    """Render training images of the sorter's scenes (src/sorter/collect.py) into one tar on the volume."""
    import os
    import tarfile
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    from src.sorter.collect import collect_scene
    counts = {}
    for seed in range(start, start + count):
        for key, n in collect_scene((seed, '/tmp/out')).items():
            counts[key] = counts.get(key, 0) + n
    chunk = Path(f'/vol/{name}/chunks/{start:06d}.tar')
    chunk.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(chunk, 'w') as tar:
        for part in ('detect', 'inspect'):
            if Path(f'/tmp/out/{part}').exists():
                tar.add(f'/tmp/out/{part}', arcname=part)
    volume.commit()
    return counts


@app.local_entrypoint()
def collect_main(name: str = 'vision_v5b', first_seed: int = 70000, scenes: int = 300, per_worker: int = 10):
    """modal run src/sorter/modal_eval.py::collect_main --name vision_v5b --scenes 300"""
    jobs = [(name, s, min(per_worker, first_seed + scenes - s)) for s in range(first_seed, first_seed + scenes, per_worker)]
    total = {}
    for counts in collect.starmap(jobs):
        for key, n in counts.items():
            total[key] = total.get(key, 0) + n
    print(json.dumps(dict(sorted(total.items())), indent=1))


@app.function(image=image, cpu=4.0, memory=8192, volumes={'/vol': volume}, timeout=3600)
def vision_check(runs: list, split_from: str):
    """The classifier alone on the test crops of runs/<split_from>/test_split.tar, per source: accuracy, good crops
    rejected and defects passed at >= 0.8 confidence. Sources: station and wrist crops of the sorter's scenes (seeds
    from 70000: the station camera outside, hard negatives), the same from the first collection (station camera
    inside), the upright lab close-ups, and the generic renders (their stains separately)."""
    import re
    import tarfile
    import cv2
    import numpy as np
    sys.path.insert(0, '/root/lab')
    from src.vision.train import Inspector
    with tarfile.open(f'/vol/runs/{split_from}/test_split.tar') as tar:
        tar.extractall('/tmp/test', filter='data')
    crops = sorted(Path('/tmp/test/inspect/test').glob('*/*.jpg'))
    out = {}
    for run in runs:
        insp = Inspector(Path(f'/vol/runs/{run}'), 'CPU')
        groups = {}
        for f in crops:
            label, m = f.parent.name, re.match(r'lab5_(\d+)_.*_([ws])\d\.jpg$', f.name)
            if m:
                src = ('station' if m.group(2) == 's' else 'wrist') + (' (camera outside, pips)' if int(m.group(1)) >= 70000 else ' (first collection)')
            else:
                src = 'upright lab close-ups' if f.name.startswith('lab_') else 'generic stains' if label == 'stain' else 'generic'
            probs, _ = insp.judge(cv2.imread(str(f))[..., ::-1])
            cls, conf = insp.names[int(np.argmax(probs))], float(np.max(probs))
            g = groups.setdefault(src, {'n': 0, 'right class': 0, 'good': 0, 'good rejected': 0, 'defects': 0, 'defects passed': 0})
            g['n'] += 1
            g['right class'] += cls == label
            if label == 'good':
                g['good'] += 1
                g['good rejected'] += cls != 'good' and conf >= .8
            else:
                g['defects'] += 1
                g['defects passed'] += cls == 'good' and conf >= .8
        out[run] = groups
    return out


@app.local_entrypoint()
def vision_main(runs: str = 'vision_v5,vision_v5b', split_from: str = 'vision_v5b'):
    """modal run src/sorter/modal_eval.py::vision_main"""
    print(json.dumps(vision_check.remote(runs.split(','), split_from), indent=1))


@app.local_entrypoint()
def fetch_main(out: str = 'runs/sorter'):
    """Rebuild <out>/results.json and summary.json from the scenes kept on the volume (evals/<name of out>/), e.g.
    after the laptop lost its connection: modal run src/sorter/modal_eval.py::fetch_main --out runs/sorter_v5b"""
    sys.path.insert(0, str(LAB))
    from src.sorter.run import summarize
    out_dir, tag = LAB / out, Path(out).name
    out_dir.mkdir(parents=True, exist_ok=True)
    results, ms = [], {}
    for entry in volume.listdir(f'evals/{tag}'):
        data = b''.join(volume.read_file(entry.path))
        if entry.path.endswith('.json'):
            row = json.loads(data)
            results.append(row['result'])
            for k, v in row['ms'].items():
                ms.setdefault(k, []).extend(v)
        elif entry.path.endswith('.mp4'):
            (out_dir / Path(entry.path).name).write_bytes(data)
    print(json.dumps(summarize(sorted(results, key=lambda r: r['seed']), ms, out_dir), indent=1))


@app.function(image=image, cpu=4.0, memory=8192, volumes={'/vol': volume}, timeout=3600, max_containers=40, retries=1)
def grasp_trial(kind: str, pose: str, seed: int, models: str = 'vision_v5b', video: bool = False, policy: str = '',
                station: bool = False, profiled_grasp: str = 'centre', perturb: float = 0.):
    """One brick of one kind and resting pose alone on the table: survey, grasp and carry it to the green box with
    the scripted skills (policy: variant A's SmolVLA run for grasp and release instead). station: show it to the
    station camera first, as in the sorter (the turns where slopes and curved bricks slipped); profiled_grasp: the
    sorter's PROFILED_GRASP; perturb: the measured brick position is moved this far (m) in a random direction and its
    yaw by up to 15 degrees before the grasp, as calibration and depth errors would. Returns what happened, the
    measured footprint against the truth, and a video (overhead and wrist) if asked."""
    import copy
    import os
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    import numpy as np
    from src.common import config
    import src.sorter.scenes as scenes
    import src.sorter.pipeline as pipeline
    from src.sorter.pipeline import Sorter, lying_on_side
    pipeline.PROFILED_GRASP = profiled_grasp
    from src.sorter.run import Video, final_place, load_skills, paint_special_box
    from src.vision.train import Inspector
    scenes.POSES = {pose: 1.0}
    scenes.PLATE_POSES = {pose: 1.0} if pose in ('upright', 'upside_down') else scenes.PLATE_POSES
    cfg = copy.deepcopy(config())
    cfg['brick']['kinds'] = {kind: 1.0}
    env = scenes.SceneEnv(cfg=cfg, dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
    clip, out = None, {'kind': kind, 'pose': pose, 'seed': seed}
    try:
        env.reset(seed=seed, options={'task': 0, 'brick_count': 1})
        paint_special_box(env)
        b = env.rnd.bricks[0]
        skills = load_skills('A', '/vol/runs/policies', 'cpu', policy) if policy else None
        s = Sorter(env, Inspector(Path(f'/vol/runs/{models}'), 'CPU'), log=lambda *_: None, skills=skills, station=station)
        s.arm.obs = env.observe()
        recorder = Video(env, Path('/tmp/trial.mp4'), s) if video else None
        if recorder:
            s.arm.hooks.append((3, recorder.frame))
        s.calibrate_gripper()
        nodes = s.survey()
        if not nodes:
            out['result'] = 'not detected'
            return out, None
        n = nodes[0]
        R = env.data.body(b.name).xmat.reshape(3, 3)
        true_yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        out.update(measured_size=np.round(n['size_3d'], 4).tolist(), measured_yaw=round(float(n['yaw']), 3),
                   true_yaw=round(true_yaw, 3), on_side=bool(lying_on_side(n)), oriented=n.get('symmetry') == 2)
        if perturb:  # the brick believed somewhere else (calibration / depth error)
            rng = np.random.default_rng([seed, 7])
            a = rng.uniform(0, 2 * np.pi)
            n['pos_3d'][:2] += perturb * np.array([np.cos(a), np.sin(a)])
            n['yaw'] += np.radians(rng.uniform(-15, 15))
            out['perturbed'] = [round(float(perturb), 4), round(float(np.degrees(a)), 1)]
        t0 = env.data.time
        decision, role = s.sort_one(n, 'good', [])
        out.update(result=final_place(env, b), role=role, seconds=round(float(env.data.time - t0), 1), decision=decision,
                   losses=sum(e[0] == 'lost' for e in s.events), station_losses=sum(e[0] == 'lost' and 'station' in str(e[1]) for e in s.events),
                   jaw=round(float(env.q[5]), 3), events=[f'{e[0]}: {e[1]}' for e in s.events if e[0] not in ('image check',)])
        if recorder:
            recorder.close()
            clip = Path('/tmp/trial.mp4').read_bytes()
    except Exception as exc:
        out['result'] = f'error: {exc!r}'
    finally:
        env.close()
    return out, clip


@app.local_entrypoint()
def grasp_main(kinds: str = 'slope_2x2,curved_2x2,curved_2x3,curved_2x4,brick_2x4,plate_2x4', poses: str = 'upright',
               trials: int = 20, first_seed: int = 96000, videos: int = 2, out: str = 'runs/grasp_trials', seeds: str = '',
               policy: str = '', models: str = 'vision_v5b', station: bool = False, profiled_grasp: str = 'centre',
               perturb: float = 0.):
    """modal run src/sorter/modal_eval.py::grasp_main --kinds slope_2x2,curved_2x2 --trials 20
    --seeds 96008,96014 replays exactly these seeds (with video); --policy grasp_release_smolvla_v3 uses variant A."""
    out_dir = LAB / out
    out_dir.mkdir(parents=True, exist_ok=True)
    picked = [int(s) for s in seeds.split(',')] if seeds else [first_seed + i for i in range(trials)]
    jobs = [(k, p, s, models, bool(seeds) or i < videos, policy, station, profiled_grasp, perturb)
            for k in kinds.split(',') for p in poses.split(',') for i, s in enumerate(picked)]
    rows = []
    for got in grasp_trial.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(got, BaseException):
            print(f'a trial failed: {got!r}', flush=True)
            continue
        row, clip = got
        rows.append(row)
        if clip:
            (out_dir / f'{row["kind"]}_{row["pose"]}_{row["seed"]}.mp4').write_bytes(clip)
    (out_dir / 'trials.json').write_text(json.dumps(rows, indent=1, default=str))
    table = {}
    for r in rows:
        key = f'{r["kind"]} {r["pose"]}'
        t = table.setdefault(key, {'n': 0, 'green box': 0, 'any box': 0, 'table': 0, 'failed grasps': 0, 'losses': 0,
                                   'station losses': 0, 'bricks lost at least once': 0})
        t['n'] += 1
        t['green box'] += r.get('result') == 'bin_good'
        t['any box'] += str(r.get('result', '')).startswith('bin_')
        t['table'] += r.get('result') == 'table'
        t['losses'] += r.get('losses', 0)
        t['station losses'] += r.get('station_losses', 0)
        t['bricks lost at least once'] += r.get('losses', 0) > 0
        t['failed grasps'] += sum(e.startswith(('grasp failed', 'narrow grip')) for e in r.get('events', []))
    print(json.dumps(table, indent=1))


@app.function(image=image, cpu=4.0, memory=8192, volumes={'/vol': volume}, timeout=1800,
              secrets=[modal.Secret.from_name('huggingface')])
def main_bench(step: str = 'ckpt_30m'):
    """`main`'s 3-way bench SmolVLA (IntelHack/so101-vla-bench, only read) onto the volume for src/sorter/main_vla.py,
    and whether the sorter's LeRobot loads it. The report also goes to /vol/runs/main_bench/report.json."""
    import os
    import shutil
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    from huggingface_hub import HfApi, snapshot_download
    repo = 'IntelHack/so101-vla-bench'
    files = HfApi().list_repo_files(repo)
    configs = [f for f in files if f.endswith('config.json') and 'smolvla' in f.lower()]
    picked = [f for f in configs if step in f] or configs
    report = {'repo': repo, 'smolvla configs': configs[:40]}
    if not picked:
        report['files'] = files[:300]
        return report
    folder = picked[0].rsplit('/', 1)[0]
    local = snapshot_download(repo, allow_patterns=[f'{folder}/*'], local_dir='/tmp/main_bench')
    dest = Path('/vol/runs/main_bench/smolvla')
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(Path(local) / folder, dest)
    cfg = json.loads((dest / 'config.json').read_text())
    report.update(folder=folder, dest=str(dest), files_in_folder=sorted(p.name for p in dest.iterdir()),
                  config={k: cfg.get(k) for k in ('type', 'n_action_steps', 'chunk_size', 'input_features', 'output_features')})
    try:
        from src.control.policy import PolicyRunner
        runner = PolicyRunner(str(dest), device='cpu', seed=42, self_contained=True)
        report['loads'] = f'yes ({runner.kind}, images {sorted(runner.cfg.image_features)})'
    except Exception as exc:
        report['loads'] = f'no: {exc!r}'[:1500]
    Path('/vol/runs/main_bench/report.json').write_text(json.dumps(report, indent=1, default=str))
    volume.commit()
    return report


@app.local_entrypoint()
def main_bench_main(step: str = 'ckpt_30m'):
    print(json.dumps(main_bench.remote(step), indent=1, default=str))


@app.function(image=image_main, cpu=4.0, memory=8192, volumes={'/vol': volume}, timeout=1800)
def main_check(models: str = 'vision_v6r', checkpoint: str = 'runs/main_bench/smolvla'):
    """Step by step in image_main, in scene()'s order: vision models, main's VLA, a scene's render, one chunk. A crash
    names its step and stack (faulthandler)."""
    import faulthandler
    import os
    import time
    from types import SimpleNamespace
    import numpy as np
    faulthandler.enable()
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    step = lambda name: print(f'step: {name}', flush=True)
    step('torch')
    import torch
    print(torch.__version__, flush=True)
    step('vision models')
    from src.vision.train import Inspector
    Inspector(Path(f'/vol/runs/{models}'), 'CPU')
    step("main's VLA")
    from src.sorter.main_vla import BENCH_PROMPT, MainSkill
    skill = MainSkill(f'/vol/{checkpoint}', 'pick', BENCH_PROMPT, box='bin_good')
    step('scene')
    from src.sorter.scenes import SceneEnv
    env = SceneEnv(dr_profile='nominal', wrist_color_mode='rgb', cameras=('wrist',))
    env.reset(seed=98002)
    step('chunk')
    b = env.rnd.bricks[0]
    skill.condition(SimpleNamespace(bins={'bin_good': {'pos_3d': env.bin_position('bin_good')}}),
                    node={'pos_3d': env.brick_position(b.name), 'yaw': 0., 'size_3d': np.asarray(b.size, float)})
    obs = skill.observation(env)
    t0 = time.time()
    actions = skill.runner.chunk(obs, BENCH_PROMPT)
    print('actions', np.round(np.asarray(actions)[:2], 3).tolist(), 'shape', np.asarray(actions).shape,
          f'{time.time() - t0:.1f} s', flush=True)
    step('done')
