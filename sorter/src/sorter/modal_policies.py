"""Record skill demonstrations and train ACT / SmolVLA policies on Modal (the platform Physical AI Studio trains on).

    modal run src/sorter/modal_policies.py --record-skills grasp,release,full --episodes 300
    modal run src/sorter/modal_policies.py --train-runs grasp:act,release:act,grasp+release:smolvla,full:smolvla

Recording runs the scripted skills of src/sorter/demos.py in the lab simulation on parallel CPU containers (software
OpenGL); only successful demonstrations are kept. Training converts them to LeRobot v3 datasets and runs lerobot-train
(LeRobot 0.4.4, as in the lab's training wrapper) on a GPU. Checkpoints come back to runs/policies/<run>/.
"""
import json
import pickle
import subprocess
from pathlib import Path

import modal

GPU, VOLUME = ['L4', 'A10G'], 'so101-vision'   # the cheap ones (budget)
LAB = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/lab')
app = modal.App('so101-policies')
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
lab_files = lambda image: (image.add_local_dir(LAB / 'src', '/root/lab/src', ignore=['**/__pycache__'])
                           .add_local_dir(LAB / 'configs', '/root/lab/configs')
                           .add_local_dir(LAB / 'assets/so101/menagerie', '/root/lab/assets/so101/menagerie'))
render_image = lab_files(modal.Image.debian_slim(python_version='3.12')
                         .apt_install('libosmesa6', 'libglib2.0-0', 'libgl1')
                         .uv_pip_install('mujoco==3.3.7', 'gymnasium', 'numpy', 'scipy', 'pyyaml', 'opencv-python-headless', 'PyOpenGL', 'pillow')
                         .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa'}))
train_image = lab_files(modal.Image.debian_slim(python_version='3.12')
                        .apt_install('libgl1', 'libglib2.0-0', 'ffmpeg')
                        .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', 'lerobot[smolvla]==0.4.4', 'opencv-python-headless', 'pyyaml'))
COLOR_TRANSFORMS = {  # as in src/training/train_smolvla.py
    'brightness': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'brightness': [0.8, 1.2]}},
    'contrast': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'contrast': [0.8, 1.2]}},
    'saturation': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'saturation': [0.6, 1.4]}},
    'hue': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'hue': [-0.04, 0.04]}},
    'sharpness': {'weight': 1.0, 'type': 'SharpnessJitter', 'kwargs': {'sharpness': [0.6, 1.4]}},
}
POLICY_ARGS = {  # starting presets after the lab's configs/act_local_grasp.yaml and configs/smolvla_multitask.yaml
    'act': {'policy.type': 'act', 'policy.chunk_size': 20, 'policy.n_action_steps': 5, 'steps': 20000, 'batch_size': 16},
    'smolvla': {'policy.path': 'lerobot/smolvla_base', 'policy.chunk_size': 50, 'policy.n_action_steps': 20, 'policy.max_state_dim': 32,
                'policy.max_action_dim': 32, 'policy.train_expert_only': True, 'policy.train_state_proj': True, 'steps': 6000, 'batch_size': 32},
}


def train_args(run, root, policy, out, device, steps=None, cameras=None):
    """lerobot-train arguments for one run on the dataset at `root` (also used for a local smoke test). cameras: the
    dataset's camera names in slot order (camera1 = overhead, camera2 = wrist, ...); default: top first, others camera2."""
    args = dict(POLICY_ARGS[policy])
    if steps:
        args['steps'] = steps
    args.update({'dataset.repo_id': f'local/sorter_{run}', 'dataset.root': str(root), 'dataset.video_backend': 'pyav',
                 'output_dir': out, 'policy.device': device, 'policy.push_to_hub': False, 'wandb.enable': False,
                 'num_workers': 4, 'save_freq': args['steps'],
                 # the lab's photometric augmentation (no crops: they would break the camera geometry)
                 'dataset.image_transforms.enable': True, 'dataset.image_transforms.max_num_transforms': 2,
                 'dataset.image_transforms.tfs': COLOR_TRANSFORMS})
    if policy == 'smolvla':  # the lab's camera slots: camera1 = overhead, camera2 = wrist
        features = json.loads((Path(root) / 'meta/info.json').read_text())['features']
        if cameras:
            keys = {f'observation.images.{c}': f'observation.images.camera{i + 1}' for i, c in enumerate(cameras)}
        else:
            keys = {k: f'observation.images.camera{1 if k.endswith("top") else 2}' for k in features if k.startswith('observation.images.')}
        ins = {'observation.state': {'type': 'STATE', 'shape': [features['observation.state']['shape'][0]]}}
        ins.update({v: {'type': 'VISUAL', 'shape': features[k]['shape']} for k, v in keys.items()})
        args.update({'rename_map': keys, 'policy.input_features': ins, 'policy.use_amp': device == 'cuda',
                     'policy.scheduler_decay_steps': args['steps'], 'policy.scheduler_warmup_steps': min(500, args['steps'])})
    val = lambda v: json.dumps(v, separators=(',', ':')) if isinstance(v, (dict, list, bool)) else str(v)
    return [f'--{k}={val(v)}' for k, v in args.items()]


def prune_cameras(checkpoint):
    """Keep only the camera slots a SmolVLA run was trained on. The base checkpoint lists three; the unused ones
    carry no weights (one shared vision encoder) but the lab's PolicyRunner and OpenVINO export expect every
    listed camera as an input."""
    checkpoint = Path(checkpoint)
    pre = json.loads((checkpoint / 'policy_preprocessor.json').read_text())
    used = {v for step in pre['steps'] if step.get('registry_name') == 'rename_observations_processor'
            for v in step['config']['rename_map'].values()}
    drop = lambda features: {k: v for k, v in features.items() if not k.startswith('observation.images.') or k in used}
    cfg = json.loads((checkpoint / 'config.json').read_text())
    cfg['input_features'] = drop(cfg['input_features'])
    (checkpoint / 'config.json').write_text(json.dumps(cfg, indent=4))
    for step in pre['steps']:
        if step.get('registry_name') == 'normalizer_processor':
            step['config']['features'] = drop(step['config']['features'])
    (checkpoint / 'policy_preprocessor.json').write_text(json.dumps(pre, indent=2))


@app.function(image=render_image, cpu=4.0, memory=4096, volumes={'/vol': volume}, timeout=3600)
def record(skill: str, start: int, count: int, demos: str = 'demos', focus: bool = False):
    """Record `count` successful demonstrations (trying seeds from `start`) into one file on the volume.
    focus: the demos_v5 brick mix and area (src/sorter/demos.py focus_env)."""
    import sys
    sys.path.insert(0, '/root/lab')
    from src.sorter.demos import record_episode
    episodes, seed, stats = [], start, {}
    while len(episodes) < count and seed < start + 4 * count:
        ep = record_episode(skill, seed, stats, focus=focus)
        seed += 1
        if ep:
            episodes.append(ep)
    out = Path(f'/vol/{demos}/{skill}/{start:06d}.pkl')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(episodes))
    volume.commit()
    return len(episodes), seed - start, stats


@app.function(image=train_image, gpu=GPU, cpu=4.0, memory=16384, volumes={'/vol': volume}, timeout=3 * 3600)
def train(run: str, skills: list[str], policy: str, demos: str = 'demos', init: str = '', steps: int = 0):
    """Build a LeRobot dataset from the skills' demonstrations and train one policy on it. init: an earlier run
    on the volume to fine-tune from (instead of the policy's base checkpoint); steps: overrides the preset."""
    import sys
    sys.path.insert(0, '/root/lab')
    from src.sorter.demos import to_lerobot
    volume.reload()
    episodes = [e for s in skills for f in sorted(Path(f'/vol/{demos}/{s}').glob('*.pkl')) for e in pickle.loads(f.read_bytes())]
    root, kind = Path(f'/tmp/ds_{run}'), 'full' if skills == ['full'] else 'grasp'
    to_lerobot(episodes, root, f'local/sorter_{run}', kind)
    args = train_args(run, root, policy, f'/tmp/out_{run}', 'cuda', steps or None)
    if init:
        args = [a for a in args if not a.startswith('--policy.path=')] + [f'--policy.path=/vol/runs/policies/{init}']
    subprocess.run(['lerobot-train', *args], check=True)
    import shutil
    last = Path(f'/tmp/out_{run}/checkpoints/last/pretrained_model')
    dest = Path(f'/vol/runs/policies/{run}')
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(last.resolve(), dest)
    if policy == 'smolvla':
        prune_cameras(dest)
    (dest / 'demos.json').write_text(json.dumps({'skills': skills, 'demos': demos, 'init': init or None, 'episodes': len(episodes),
                                                 'frames': sum(len(e['frames']) for e in episodes)}))
    volume.commit()
    return len(episodes)


def copy_checkpoints(out, dest, policy, copied, min_age=60.0):
    """Every finished checkpoint lerobot-train wrote under <out>/checkpoints/<step>/ to <dest>/step_<step>/, once;
    a checkpoint counts as finished when its files are min_age seconds old. Returns the steps copied now."""
    import shutil
    import time
    new = []
    for d in sorted(Path(out, 'checkpoints').glob('[0-9]*')):
        model = d / 'pretrained_model'
        files = [f for f in model.rglob('*') if f.is_file()] if model.is_dir() else []
        if d.name in copied or not any(f.name == 'model.safetensors' for f in files) or \
                time.time() - max(f.stat().st_mtime for f in files) < min_age:
            continue
        target = Path(dest) / f'step_{int(d.name)}'
        shutil.copytree(model, target, dirs_exist_ok=True)
        if policy == 'smolvla':
            prune_cameras(target)
        copied.add(d.name)
        new.append(int(d.name))
    return new


@app.function(image=train_image, gpu=GPU, cpu=4.0, memory=16384, volumes={'/vol': volume}, timeout=3 * 3600)
def train_dataset(run: str, root: str, policy: str = 'smolvla', steps: int = 0, batch: int = 0, init: str = '',
                  cameras: str = 'top,hand', save_every: int = 1000):
    """Train on a LeRobot dataset already on the volume, e.g. the pieces export_segments.py cut from real recordings.
    cameras: the dataset's camera names in slot order (camera1 overhead, camera2 wrist). Returns the logged losses.
    A checkpoint is saved every save_every steps and copied to runs/policies/<run>/step_<n>/ while training runs,
    so a crash or the time limit (lerobot-train is stopped 10 minutes before the function's) keeps what was done;
    the last one also goes to runs/policies/<run>/ itself."""
    return train_dataset_impl(run, root, policy, steps, batch, init, cameras, save_every, workers=4)


@app.function(image=train_image, gpu='H100', cpu=16.0, memory=65536, volumes={'/vol': volume}, timeout=3 * 3600)
def train_dataset_h100(run: str, root: str, policy: str = 'smolvla', steps: int = 0, batch: int = 0, init: str = '',
                       cameras: str = 'top,hand', save_every: int = 1000, workers: int = 12):
    """train_dataset on an H100, with more CPU cores and loader workers so the video decoding keeps up: about three
    times as fast as an L4 for about 1.5 times the cost."""
    return train_dataset_impl(run, root, policy, steps, batch, init, cameras, save_every, workers)


def train_dataset_impl(run, root, policy, steps, batch, init, cameras, save_every, workers):
    import re
    import shutil
    import threading
    volume.reload()
    args = train_args(run, root, policy, f'/tmp/out_{run}', 'cuda', steps or None, cameras.split(',') if cameras else None)
    if batch:
        args = [a for a in args if not a.startswith('--batch_size=')] + [f'--batch_size={batch}']
    if init:
        args = [a for a in args if not a.startswith('--policy.path=')] + [f'--policy.path=/vol/runs/policies/{init}']
    if save_every:
        args = [a for a in args if not a.startswith('--save_freq=')] + [f'--save_freq={save_every}']
    if workers:
        args = [a for a in args if not a.startswith('--num_workers=')] + [f'--num_workers={workers}']
    dest = Path(f'/vol/runs/policies/{run}')
    dest.mkdir(parents=True, exist_ok=True)
    copied, stop = set(), threading.Event()

    def sync():  # every two minutes: new checkpoints to the volume
        while not stop.wait(120):
            if copy_checkpoints(f'/tmp/out_{run}', dest, policy, copied):
                volume.commit()

    syncer = threading.Thread(target=sync, daemon=True)
    syncer.start()
    try:
        proc = subprocess.run(['lerobot-train', *args], capture_output=True, text=True, timeout=3 * 3600 - 600)
        code, log = proc.returncode, proc.stdout + proc.stderr
    except subprocess.TimeoutExpired as ex:
        out = lambda b: b.decode(errors='replace') if isinstance(b, bytes) else (b or '')
        code, log = 'timeout', out(ex.stdout) + out(ex.stderr)
    stop.set()
    syncer.join(timeout=300)  # a copy in progress finishes first
    (dest / 'train_log.txt').write_text(log)
    losses = [float(x) for x in re.findall(r'loss:([0-9.]+)', log)]
    copy_checkpoints(f'/tmp/out_{run}', dest, policy, copied, min_age=0)
    if copied:  # the last checkpoint also at the top, where the runners look
        last = dest / f'step_{max(int(s) for s in copied)}'
        for f in last.iterdir():
            shutil.copy2(f, dest / f.name) if f.is_file() else shutil.copytree(f, dest / f.name, dirs_exist_ok=True)
    volume.commit()
    return {'returncode': code, 'losses': losses, 'checkpoints': sorted(int(s) for s in copied), 'tail': log[-1500:]}


segments = modal.Volume.from_name('so101-skill-segments', create_if_missing=True)  # the team's grid eval (scripts/modal_skill_segments.py)


@app.function(image=train_image, cpu=4.0, memory=16384, volumes={'/vol': volume}, timeout=2 * 3600, retries=1)
def build_part(run: str, files: list, k: int):
    """The demonstrations in these files as one LeRobot dataset part on the volume. LeRobot encodes each episode's
    video on save (~1.5-2 s an episode), so a dataset of ~900 episodes is built in parallel parts."""
    import shutil
    import sys
    import time
    sys.path.insert(0, '/root/lab')
    from src.sorter.demos import to_lerobot
    dest = Path(f'/vol/datasets/{run}_parts/part_{k:03d}')
    if (dest / 'meta/info.json').exists():
        return {'k': k, 'cached': True}
    episodes = [e for f in files for e in pickle.loads(Path(f).read_bytes())]
    root = Path(f'/tmp/part_{k:03d}')
    shutil.rmtree(root, ignore_errors=True)
    t0 = time.time()
    to_lerobot(episodes, root, f'local/sorter_{run}_part{k:03d}', 'grasp')
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest)
    volume.commit()
    return {'k': k, 'episodes': len(episodes), 'frames': sum(len(e['frames']) for e in episodes), 'seconds': round(time.time() - t0)}


@app.function(image=train_image, cpu=8.0, memory=32768, volumes={'/vol': volume}, timeout=2 * 3600)
def aggregate_parts(run: str):
    """The parts joined into /vol/datasets/<run> (lerobot.datasets.aggregate: no re-encoding)."""
    import shutil
    from lerobot.datasets.aggregate import aggregate_datasets
    volume.reload()
    parts = sorted(p for p in Path(f'/vol/datasets/{run}_parts').glob('part_*') if (p / 'meta/info.json').exists())
    local = [Path('/tmp/parts') / p.name for p in parts]
    for p, l in zip(parts, local):
        shutil.copytree(p, l, dirs_exist_ok=True)
    out = Path(f'/tmp/ds/{run}')
    shutil.rmtree(out, ignore_errors=True)
    aggregate_datasets([f'local/sorter_{run}_{p.name}' for p in parts], f'local/sorter_{run}', roots=local, aggr_root=out)
    dest = Path(f'/vol/datasets/{run}')
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(out, dest)
    volume.commit()
    info = json.loads((dest / 'meta/info.json').read_text())
    return {'parts': len(parts), 'episodes': info['total_episodes'], 'frames': info['total_frames']}


@app.function(image=train_image, cpu=1.0, memory=4096, volumes={'/vol': volume}, timeout=8 * 3600)
def build_and_train(run: str, demos: list, steps: int, batch: int, init: str, save_every: int, parts: int = 40):
    """The whole run inside Modal, so it survives the laptop: every demonstration file of the listed folders (all
    skills) -> `parts` dataset parts in parallel -> one dataset -> train_dataset_h100 (checkpoints every save_every
    steps to runs/policies/<run>/step_<n>/). Progress lines in /vol/datasets/<run>.log."""
    import time
    logf = Path(f'/vol/datasets/{run}.log')
    logf.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f'{time.strftime("%H:%M:%S")} {msg}'
        print(line, flush=True)
        with logf.open('a') as fh:
            fh.write(line + '\n')
        volume.commit()
    volume.reload()
    files = sorted((str(f), f.stat().st_size) for d in demos for f in Path(f'/vol/{d}').glob('*/*.pkl'))
    groups, sizes = [[] for _ in range(parts)], [0] * parts
    for f, size in sorted(files, key=lambda x: -x[1]):  # balanced by size (frames)
        k = sizes.index(min(sizes))
        groups[k].append(f)
        sizes[k] += size
    groups = [g for g in groups if g]
    log(f'START {run}: {len(files)} files from {demos} in {len(groups)} parts; steps {steps}, batch {batch}, init {init}')
    built = [r for r in build_part.starmap([(run, g, k) for k, g in enumerate(groups)], return_exceptions=True)]
    failed = [r for r in built if isinstance(r, Exception)]
    log(f'PARTS {len(built) - len(failed)} built, {len(failed)} failed {failed[:1]!r}; '
        f'{sum(r.get("episodes", 0) for r in built if isinstance(r, dict))} episodes')
    if failed:
        raise RuntimeError('dataset parts failed')
    agg = aggregate_parts.remote(run)
    log(f'DATASET {json.dumps(agg)}')
    res = train_dataset_h100.remote(run, f'/vol/datasets/{run}', 'smolvla', steps, batch, init, '', save_every, 12)
    log(f'TRAINED returncode {res["returncode"]} checkpoints {res["checkpoints"]} last losses {res["losses"][-5:]}')
    volume.reload()
    dest = Path(f'/vol/runs/policies/{run}')
    (dest / 'demos.json').write_text(json.dumps({'skills': ['grasp', 'release'], 'demos': demos, 'init': init or None,
                                                 'episodes': agg['episodes'], 'frames': agg['frames'], 'steps': steps,
                                                 'batch': batch}))
    volume.commit()
    log('DONE')
    return res


@app.function(image=render_image, cpu=2.0, memory=4096, volumes={'/vol': volume, '/seg': segments}, timeout=1800)
def to_segments(folder: str, name: str):
    """A policy folder of this volume to the grid eval's volume as policies/<name>/, so that
    scripts/modal_skill_segments.py::grid_main --ckpt /vol/policies/<name> evaluates it."""
    import shutil
    volume.reload()
    dest = Path('/seg/policies') / name
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(Path('/vol') / folder, dest, ignore=shutil.ignore_patterns('openvino', 'step_*', 'train_log.txt'))
    segments.commit()
    return sorted(p.name for p in dest.iterdir())


@app.local_entrypoint()
def main(record_skills: str = '', episodes: int = 300, per_worker: int = 10, train_runs: str = '', download: bool = True,
         demos: str = 'demos', init: str = '', steps: int = 0, suffix: str = '', first_seed: int = 60000, focus: bool = False,
         build_train: str = '', batch: int = 64, save_every: int = 1000, segments: str = ''):
    """--record-skills grasp,release,full; --train-runs grasp:act,grasp+release:smolvla (run = skills joined by +).
    --demos names the demonstration folder on the volume (demos_v2: the sorter's scenes with lying bricks);
    --init fine-tunes from an earlier run, --steps overrides the training steps, --suffix is added to the run name.
    --focus: the demos_v5 brick mix and area. All skills record at once (one container per --per-worker demos;
    each skill's seeds start at --first-seed + 50000 * its position in --record-skills).
    --build-train <run>: spawn build_and_train on the folders in --demos (comma-separated; all skills) from --init
    with --steps (default 6000), --batch, --save-every, and return (runs on without the laptop; with --detach).
    --segments <folder>=<name>,...: policy folders to the grid eval's volume (scripts/modal_skill_segments.py)."""
    if build_train:
        call = build_and_train.spawn(build_train, demos.split(','), steps or 6000, batch, init, save_every)
        print(f'spawned build_and_train {build_train}: {call.object_id}; progress: modal volume get {VOLUME} '
              f'datasets/{build_train}.log', flush=True)
        return
    if segments:
        pairs = [tuple(x.split('=')) for x in segments.split(',')]
        for (_, name), files in zip(pairs, to_segments.starmap(pairs)):
            print(name, files, flush=True)
        return
    skills = list(filter(None, record_skills.split(',')))
    jobs = [(skill, first_seed + 50000 * j + 1000 * i, per_worker, demos, focus) for j, skill in enumerate(skills)
            for i in range(episodes // per_worker)]
    got = list(record.starmap(jobs, return_exceptions=True)) if jobs else []
    for skill in skills:
        mine = [g for job, g in zip(jobs, got) if job[0] == skill]
        failed = [g for g in mine if isinstance(g, Exception)]
        mine = [g for g in mine if not isinstance(g, Exception)]
        print(f'{skill}: {sum(g[0] for g in mine)} demonstrations from {sum(g[1] for g in mine)} tries'
              f'{f", {len(failed)} containers failed: {failed[0]!r}" if failed else ""}', flush=True)
        poses = {}
        for _, _, stats in mine:
            for pose, (tried, ok) in stats.items():
                poses[pose] = [poses.get(pose, [0, 0])[0] + tried, poses.get(pose, [0, 0])[1] + ok]
        print('  success per resting pose and kind (tries, kept):', json.dumps(poses), flush=True)
    runs = [r.split(':') for r in filter(None, train_runs.split(','))]
    handles = [train.spawn(f'{skills.replace("+", "_")}_{policy}{suffix}', skills.split('+'), policy, demos, init, steps) for skills, policy in runs]
    for (skills, policy), h in zip(runs, handles):
        print(f'{skills} {policy}: trained on {h.get()} demonstrations', flush=True)
    if download and runs:
        out = LAB / 'runs' / 'policies'
        for entry in volume.listdir('runs/policies', recursive=True):
            if entry.type == modal.types.FileEntryType.FILE:
                target = out / Path(entry.path.lstrip('/')).relative_to('runs/policies')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('wb') as f:
                    for chunk in volume.read_file(entry.path.lstrip('/')):
                        f.write(chunk)
        print(f'downloaded to {out}')
