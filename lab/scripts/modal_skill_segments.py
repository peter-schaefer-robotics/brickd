"""Peter's s4 recipe for our pick-X/put-O task on Modal: record skill segments, build datasets, fine-tune SmolVLA.

    # 1. record N trials on parallel CPU containers (software GL), pickles on the volume
    modal run --detach scripts/modal_skill_segments.py::record_main --trials 6000 --per-worker 20 --tag segs6k
    # 2. LeRobot v3 dataset per variant from one or more tags: parallel parts + aggregate, pushed to HF (private)
    modal run --detach scripts/modal_skill_segments.py::build_main --tags real6k,lab6k --variant hand_gr --name grabplus_v1
    modal run --detach scripts/modal_skill_segments.py::build_main --tags real6k,lab6k --variant all_top --name xo_v1
    # 3. fine-tune from s4 (LeRobot 0.4.4, s4's exact settings) on an H100
    modal run --detach scripts/modal_skill_segments.py::train_main --name grabplus_v1 --variant hand_gr --steps 20000 --batch 64
    # smoke (always first, mistake 10): --tiny on every entry point

Generator: src/data/gen_skill_segments.py. Volume `so101-skill-segments`: /pkl/<tag>/*.pkl, /ds/<tag>_<variant>/,
/runs/<tag>_<variant>/step_<n>/ (pruned checkpoints, every --save-every steps while training).
HF: dataset IntelHack/so101-skill-segments (<tag>_<variant>/ folders), model IntelHack/so101-skill-smolvla (<run>/...).
"""
import json
import os
import pickle
import subprocess
import time
from pathlib import Path

import modal

LAB = Path(__file__).resolve().parents[1]
R = '/root/lab'
app = modal.App('so101-skill-segments')
vol = modal.Volume.from_name('so101-skill-segments', create_if_missing=True)
DATA_REPO, MODEL_REPO = 'IntelHack/so101-skill-segments', 'IntelHack/so101-skill-smolvla'
S4 = ('IntelHack/so101-sorter-policies', 'grasp_release_smolvla_v4')
secrets = [modal.Secret.from_dict({'HF_TOKEN': os.environ['HF_TOKEN']})] if os.environ.get('HF_TOKEN') else []


def lab(image):
    # src/chain is edited live by other sessions (a file changing mid-upload aborts the build) and is not needed here
    return (image.add_local_dir(LAB / 'src', f'{R}/src', ignore=['**/__pycache__', 'chain/**', '**/*.html'])
            .add_local_dir(LAB / 'configs', f'{R}/configs')
            .add_local_dir(LAB / 'assets/so101/menagerie', f'{R}/assets/so101/menagerie'))


render_image = lab(modal.Image.debian_slim(python_version='3.12')
                   .apt_install('libosmesa6', 'libglib2.0-0', 'libgl1')
                   .uv_pip_install('mujoco==3.3.7', 'gymnasium', 'numpy', 'scipy', 'pyyaml', 'opencv-python-headless',
                                   'PyOpenGL', 'pillow')
                   .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa', 'OMP_NUM_THREADS': '1'}))
gpu_render_image = lab(modal.Image.debian_slim(python_version='3.12')
                       .apt_install('libegl1', 'libgl1', 'libglib2.0-0', 'libosmesa6')
                       .uv_pip_install('mujoco==3.3.7', 'gymnasium', 'numpy', 'scipy', 'pyyaml', 'opencv-python-headless',
                                       'PyOpenGL', 'pillow')
                       .env({'MUJOCO_GL': 'egl', 'OMP_NUM_THREADS': '1'}))
train_image = lab(modal.Image.debian_slim(python_version='3.12')
                  .apt_install('libgl1', 'libglib2.0-0', 'ffmpeg', 'procps')
                  .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', 'lerobot[smolvla]==0.4.4',
                                  'opencv-python-headless', 'pyyaml', 'huggingface_hub'))

# closed-loop eval: the lab's PolicyRunner stack (LeRobot 0.7 loads the 0.4.4 checkpoints, as s4 runs in the chain)
eval_image = lab(modal.Image.debian_slim(python_version='3.12')
                 .apt_install('libegl1', 'libgl1', 'libglib2.0-0', 'ffmpeg')
                 .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', 'lerobot[smolvla]==0.7.0', 'transformers==5.22.2',
                                 'av==15.1.0', 'mujoco==3.3.7', 'gymnasium', 'opencv-python-headless', 'scipy', 'pyyaml',
                                 'PyOpenGL', 'num2words', 'accelerate', 'huggingface_hub')
                 .env({'MUJOCO_GL': 'egl'}))

# s4's training settings (train_config.json of grasp_release_smolvla_v4)
COLOR_TRANSFORMS = {
    'brightness': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'brightness': [0.8, 1.2]}},
    'contrast': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'contrast': [0.8, 1.2]}},
    'saturation': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'saturation': [0.6, 1.4]}},
    'hue': {'weight': 1.0, 'type': 'ColorJitter', 'kwargs': {'hue': [-0.04, 0.04]}},
    'sharpness': {'weight': 1.0, 'type': 'SharpnessJitter', 'kwargs': {'sharpness': [0.6, 1.4]}},
}
REPEAT = {'hand_gr': {'release': 2}}   # owner 2026-12-06: releases weighted x2 for GRAB+ (recorded ~2:1 grasp:release)
VARIANTS = {   # skills, cameras in slot order (camera1 = top, camera2 = wrist as s4)
    'hand_gr': (('grasp', 'release'), {'wrist': 'camera2'}),
    'hand_all': (('nav_pick', 'grasp', 'nav_place', 'release'), {'wrist': 'camera2'}),
    'all_top': (('nav_pick', 'grasp', 'nav_place', 'release'), {'top': 'camera1', 'wrist': 'camera2'}),
}


# ------------------------------------------------------------------------------------------------------- record
@app.function(image=render_image, cpu=2.0, memory=3072, volumes={'/vol': vol}, timeout=3600, retries=1)
def record(tag: str, first_seed: int, trials: int, scene: str = 'lab'):
    import sys
    sys.path.insert(0, R)
    os.chdir(R)
    from src.data.gen_skill_segments import record_range
    out = Path(f'/vol/pkl/{tag}/{first_seed:08d}.pkl')
    if out.exists():                       # a retried or repeated shard is not recorded twice
        d = pickle.loads(out.read_bytes())
        return {'seed': first_seed, 'cached': True, 'infos': d['infos'], 'frames': sum(len(s['frames']) for s in d['segments'])}
    t0 = time.time()
    segs, infos = record_range(first_seed, trials, out, log=lambda *_: None, scene=scene)
    vol.commit()
    return {'seed': first_seed, 'infos': infos, 'frames': sum(len(s['frames']) for s in segs), 'seconds': time.time() - t0}


def _egl_icd():
    """Point libglvnd at the NVIDIA EGL driver Modal mounts (as scripts/modal_v2.py configure_renderer)."""
    from ctypes.util import find_library
    drv = find_library('EGL_nvidia')
    if drv:
        Path('/tmp/nvidia-egl.json').write_text(json.dumps({'file_format_version': '1.0.0', 'ICD': {'library_path': drv}}))
        os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'] = '/tmp/nvidia-egl.json'
    return drv


def _shard(args):
    tag, first_seed, trials, scene = args
    import sys
    sys.path.insert(0, R)
    os.chdir(R)
    from src.data.gen_skill_segments import record_range
    out = Path(f'/vol/pkl/{tag}/{first_seed:08d}.pkl')
    t0 = time.time()
    segs, infos = record_range(first_seed, trials, out, log=lambda *_: None, scene=scene)
    return {'seed': first_seed, 'infos': infos, 'frames': sum(len(s['frames']) for s in segs), 'seconds': time.time() - t0}


@app.function(image=gpu_render_image, gpu='L4', cpu=8.0, memory=16384, volumes={'/vol': vol}, timeout=3 * 3600, retries=1)
def record_gpu(tag: str, shards: list, scene: str = 'lab', procs: int = 8, grasp_mode: str = 'teacher', calm: bool = False):
    """Several shards on one L4: `procs` worker processes, each with its own MuJoCo EGL context."""
    import multiprocessing as mp
    print('EGL driver:', _egl_icd(), flush=True)
    os.environ['SO101_GRASP_MODE'] = grasp_mode          # read by gen_skill_segments at import in the workers
    if calm:                                             # calm teacher, grasp + release pieces only
        os.environ.update(SO101_CALM='1', SO101_SKILLS='grasp,release')
    vol.reload()
    todo, out = [], []
    for fs, n in shards:
        f = Path(f'/vol/pkl/{tag}/{fs:08d}.pkl')
        if f.exists():       # done before a preemption/retry: report it, don't record it twice
            d = pickle.loads(f.read_bytes())
            out.append({'seed': fs, 'cached': True, 'infos': d['infos'], 'frames': sum(len(x['frames']) for x in d['segments'])})
        else:
            todo.append((tag, fs, n, scene))
    if not todo:
        return out
    with mp.get_context('spawn').Pool(min(procs, max(1, len(todo)))) as pool:
        for res in pool.imap_unordered(_shard, todo):
            out.append(res)
            vol.commit()
    return out


@app.local_entrypoint()
def record_main(trials: int = 6000, per_worker: int = 20, tag: str = 'segs6k', first_seed: int = 7_100_000,
                tiny: bool = False, backend: str = 'gpu', scene: str = 'lab', procs: int = 8, grasp_mode: str = 'teacher',
                calm: bool = False):
    from collections import Counter
    if tiny:
        trials, per_worker, tag = 16, 2, tag + '_tiny'
    shards = [(first_seed + i * per_worker, per_worker) for i in range(trials // per_worker)]
    if backend == 'gpu':   # procs shards per L4 container
        groups = [shards[i:i + procs] for i in range(0, len(shards), procs)]
        calls = record_gpu.starmap([(tag, g, scene, procs, grasp_mode, calm) for g in groups], order_outputs=False,
                                   return_exceptions=True)
        results = (r for batch in calls for r in (batch if isinstance(batch, list) else [batch]))
    else:
        results = record.starmap([(tag, fs, n, scene) for fs, n in shards], order_outputs=False, return_exceptions=True)
    jobs = shards
    done, skills, fails, frames, secs, t0 = 0, Counter(), Counter(), 0, [], time.time()
    log = LAB / 'runs' / 'skill_segments' / f'{tag}_record.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as fh:
        for res in results:
            if isinstance(res, Exception):
                fh.write(f'SHARD FAILED {res!r}\n'); fh.flush()
                continue
            done += 1
            frames += res['frames']
            secs += [res.get('seconds', 0) / max(1, len(res['infos']))]
            for i in res['infos']:
                skills.update(i.get('segments', []))
                fails[i.get('fail', 'ok').split(':')[0]] += 1
            line = (f'{time.strftime("%H:%M:%S")} shards {done}/{len(jobs)} trials {sum(fails.values())} frames {frames} '
                    f'segments {dict(skills)} outcome {dict(fails)} s/trial {sum(secs) / len(secs):.1f} wall {time.time() - t0:.0f}s')
            fh.write(line + '\n'); fh.flush()
            print(line, flush=True)
    print(f'RECORD DONE {tag}: {dict(skills)}', flush=True)


# -------------------------------------------------------------------------------------------------------- build
# LeRobot encodes each episode's videos on save (~1.3 s per segment per camera), so a 6k-trial build is done in
# parallel parts (one container each) and joined with lerobot.datasets.aggregate.aggregate_datasets (no re-encode).
@app.function(image=train_image, cpu=4.0, memory=16384, volumes={'/vol': vol}, timeout=4 * 3600, retries=1)
def build_part(name: str, variant: str, files: list, k: int):
    import shutil
    import sys
    sys.path.insert(0, R)
    from src.data.gen_skill_segments import to_lerobot
    skills, cams = VARIANTS[variant]
    dest = Path(f'/vol/ds_parts/{name}/part_{k:03d}')
    if (dest / 'meta/info.json').exists():
        return {'k': k, 'cached': True}
    repeat = REPEAT.get(variant, {})          # e.g. GRAB+ sees every release twice (s4 trained grasp:release 1:1)
    segs = [x for f in files for x in pickle.loads(Path(f).read_bytes())['segments'] if x['skill'] in skills
            for _ in range(repeat.get(x['skill'], 1))]
    root = Path(f'/tmp/part_{k:03d}')
    shutil.rmtree(root, ignore_errors=True)
    t0 = time.time()
    to_lerobot(segs, root, f'local/{name}_part{k:03d}', tuple(cams))
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest)
    vol.commit()
    return {'k': k, 'segments': len(segs), 'frames': sum(len(x['frames']) for x in segs), 'seconds': round(time.time() - t0)}


@app.function(image=train_image, cpu=8.0, memory=32768, volumes={'/vol': vol}, timeout=4 * 3600, secrets=secrets)
def aggregate(name: str, variant: str, tags: list, push: bool = True):
    import shutil
    from lerobot.datasets.aggregate import aggregate_datasets
    vol.reload()
    parts = sorted(p for p in Path(f'/vol/ds_parts/{name}').glob('part_*') if (p / 'meta/info.json').exists())
    local = [Path('/tmp/parts') / p.name for p in parts]
    for p, l in zip(parts, local):
        shutil.copytree(p, l, dirs_exist_ok=True)
    out = Path(f'/tmp/ds/{name}')
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    aggregate_datasets([f'local/{name}_{p.name}' for p in parts], f'local/{name}', roots=local, aggr_root=out)
    info = json.loads((out / 'meta/info.json').read_text())
    skills, cams = VARIANTS[variant]
    meta = {'name': name, 'tags': tags, 'variant': variant, 'skills': skills, 'cameras': cams, 'parts': len(parts),
            'episodes': info.get('total_episodes'), 'frames': info.get('total_frames'), 'aggregate_s': round(time.time() - t0)}
    (out / 'build.json').write_text(json.dumps(meta))
    dest = Path(f'/vol/ds/{name}')
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(out, dest)
    vol.commit()
    if push and os.environ.get('HF_TOKEN'):
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(DATA_REPO, repo_type='dataset', private=True, exist_ok=True)
            api.upload_folder(repo_id=DATA_REPO, repo_type='dataset', folder_path=str(dest), path_in_repo=name,
                              commit_message=f'{name}: {meta["episodes"]} segments, {meta["frames"]} frames')
            meta['hf'] = f'{DATA_REPO}/{name}'
        except Exception as exc:              # quota etc.: the volume copy stays (mistake 18)
            meta['hf_error'] = repr(exc)[:300]
    return meta


@app.local_entrypoint()
def build_main(tags: str = 'segs6k', variant: str = 'hand_gr', name: str = '', parts: int = 60, tiny: bool = False,
               push: bool = True):
    tags_l = [t + ('_tiny' if tiny else '') for t in tags.split(',')]
    name = name or f'{"+".join(tags_l)}_{variant}'
    files = sorted(f'/vol/pkl/{t}/{e.path.split("/")[-1]}' for t in tags_l
                   for e in vol.listdir(f'pkl/{t}') if e.path.endswith('.pkl'))
    parts = max(1, min(parts, len(files)))
    groups = [files[i::parts] for i in range(parts)]
    print(f'{name}: {len(files)} shard files -> {parts} parts', flush=True)
    t0 = time.time()
    for res in build_part.starmap([(name, variant, g, k) for k, g in enumerate(groups)], order_outputs=False):
        print(f'{time.strftime("%H:%M:%S")} part {res} ({time.time() - t0:.0f}s)', flush=True)
    print('BUILD DONE', aggregate.remote(name, variant, tags_l, push and not tiny), flush=True)


# -------------------------------------------------------------------------------------------------------- train
def prune_cameras(ckpt: Path):
    """Keep only the trained camera slots in config/preprocessor (as Peter's prune_cameras)."""
    pre = json.loads((ckpt / 'policy_preprocessor.json').read_text())
    used = {v for st in pre['steps'] if st.get('registry_name') == 'rename_observations_processor'
            for v in st['config']['rename_map'].values()}
    drop = lambda feats: {k: v for k, v in feats.items() if not k.startswith('observation.images.') or k in used}
    cfg = json.loads((ckpt / 'config.json').read_text())
    cfg['input_features'] = drop(cfg['input_features'])
    (ckpt / 'config.json').write_text(json.dumps(cfg, indent=4))
    for st in pre['steps']:
        if st.get('registry_name') == 'normalizer_processor':
            st['config']['features'] = drop(st['config']['features'])
    (ckpt / 'policy_preprocessor.json').write_text(json.dumps(pre, indent=2))


def train_args(root: Path, out: str, variant: str, steps: int, batch: int, init: str, workers: int, save_every: int,
               lr: float = 1e-4):
    _, cams = VARIANTS[variant]
    feats = json.loads((root / 'meta/info.json').read_text())['features']
    keys = {f'observation.images.{c}': f'observation.images.{slot}' for c, slot in cams.items()}
    ins = {'observation.state': {'type': 'STATE', 'shape': [6]}}
    ins.update({v: {'type': 'VISUAL', 'shape': feats[k]['shape']} for k, v in keys.items()})
    args = {'policy.path': init, 'policy.chunk_size': 50, 'policy.n_action_steps': 20, 'policy.max_state_dim': 32,
            'policy.max_action_dim': 32, 'policy.train_expert_only': True, 'policy.train_state_proj': True,
            'policy.freeze_vision_encoder': True, 'policy.optimizer_lr': lr, 'policy.use_amp': True,
            'policy.scheduler_decay_steps': steps, 'policy.scheduler_warmup_steps': min(500, steps),
            'policy.input_features': ins, 'rename_map': keys, 'policy.device': 'cuda', 'policy.push_to_hub': False,
            'dataset.repo_id': f'local/{root.name}', 'dataset.root': str(root), 'dataset.video_backend': 'pyav',
            'dataset.image_transforms.enable': True, 'dataset.image_transforms.max_num_transforms': 2,
            'dataset.image_transforms.tfs': COLOR_TRANSFORMS, 'output_dir': out, 'steps': steps, 'batch_size': batch,
            'num_workers': workers, 'save_freq': save_every, 'log_freq': 200, 'seed': 1000, 'wandb.enable': False}
    val = lambda v: json.dumps(v, separators=(',', ':')) if isinstance(v, (dict, list, bool)) else str(v)
    return [f'--{k}={val(v)}' for k, v in args.items()]


def fetch_s4() -> str:
    from huggingface_hub import snapshot_download
    p = snapshot_download(S4[0], allow_patterns=[f'{S4[1]}/*'], ignore_patterns=[f'{S4[1]}/openvino/*'])
    return str(Path(p) / S4[1])


@app.function(image=train_image, gpu='H100', cpu=16.0, memory=65536, volumes={'/vol': vol}, timeout=8 * 3600,
              secrets=secrets, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def train(name: str, variant: str, steps: int, batch: int, save_every: int, run: str, workers: int = 12,
          push: bool = True, hf_every: int = 10000, init: str = '', lr: float = 1e-4):
    """Fine-tune from s4. Every save_every steps: the policy to /vol/runs/<run>/step_<n>/ and the full checkpoint
    (with optimizer state) to /vol/runs/<run>/resume/, so a preempted container resumes where it stopped (retries).
    HF gets every hf_every-th checkpoint and the last one (the org's storage cap, mistake 18)."""
    import re
    import shutil
    import threading
    vol.reload()
    root = Path(f'/vol/ds/{name}')
    local = Path(f'/tmp/ds/{root.name}')
    shutil.copytree(root, local, dirs_exist_ok=True)       # local disk: the volume is slow for video decoding
    init = init or fetch_s4()          # post-train: a policy dir on the volume, e.g. /vol/runs/<run>/step_<n>
    out = f'/tmp/out_{run}'
    shutil.rmtree(out, ignore_errors=True)
    args = train_args(local, out, variant, steps, batch, init, workers, save_every, lr)
    dest = Path(f'/vol/runs/{run}')
    dest.mkdir(parents=True, exist_ok=True)
    resume = sorted((dest / 'resume').glob('[0-9]*')) if (dest / 'resume').is_dir() else []
    if resume and int(resume[-1].name) < steps:     # a retry after preemption: continue from the last full checkpoint
        ck = Path(out, 'checkpoints', resume[-1].name)
        shutil.copytree(resume[-1], ck)
        os.symlink(ck.name, Path(out, 'checkpoints', 'last'))
        args = [f'--config_path={ck}/pretrained_model/train_config.json', '--resume=true']
        print(f'RESUMING {run} from step {int(resume[-1].name)}', flush=True)
    else:
        (dest / 'args.json').write_text(json.dumps(args, indent=1))
    copied, stop = set(), threading.Event()
    api = None
    if push and os.environ.get('HF_TOKEN'):
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(MODEL_REPO, private=True, exist_ok=True)

    def sync(final=False):
        new = []
        for d in sorted(Path(out, 'checkpoints').glob('[0-9]*')):
            m = d / 'pretrained_model'
            fs = [f for f in m.rglob('*') if f.is_file()] if m.is_dir() else []
            if d.name in copied or not any(f.name == 'model.safetensors' for f in fs) or \
                    (not final and time.time() - max(f.stat().st_mtime for f in fs) < 60):
                continue
            tgt = dest / f'step_{int(d.name)}'
            shutil.copytree(m, tgt, dirs_exist_ok=True)
            prune_cameras(tgt)
            full = dest / 'resume' / d.name               # newest full checkpoint only (optimizer state ~2x the model)
            shutil.rmtree(dest / 'resume', ignore_errors=True)
            shutil.copytree(d, full, symlinks=True)
            copied.add(d.name)
            new.append(tgt)
        if Path(out).parent.joinpath(f'{run}.log').exists():   # the running log, for the watchdog
            shutil.copy2(Path(out).parent / f'{run}.log', dest / 'train.log')
        vol.commit()
        if new:
            for tgt in [x for x in new if final and x == new[-1] or int(x.name.split('_')[1]) % hf_every == 0] if api else []:
                try:
                    api.upload_folder(repo_id=MODEL_REPO, folder_path=str(tgt), path_in_repo=f'{run}/{tgt.name}',
                                      commit_message=f'{run} {tgt.name}')
                except Exception as exc:          # HF quota etc.: the volume copy is the safe one (mistake 18)
                    print(f'HF UPLOAD FAILED {tgt.name}: {exc!r}', flush=True)
        return new

    def loop():
        while not stop.wait(90):
            sync()

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    with open(Path(out).parent / f'{run}.log', 'a') as fh:
        proc = subprocess.Popen(['lerobot-train', *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            fh.write(line); fh.flush()
            if 'loss' in line or 'Error' in line or 'Traceback' in line or 'step' in line[:40]:
                print(line.rstrip()[:300], flush=True)
        code = proc.wait()
    shutil.copy2(Path(out).parent / f'{run}.log', dest / 'train.log')
    stop.set()
    th.join(timeout=600)
    sync(final=True)
    log = (dest / 'train.log').read_text(errors='replace')
    losses = [float(x) for x in re.findall(r'loss:([0-9.]+)', log)]
    res = {'run': run, 'returncode': code, 'losses': losses[-20:], 'checkpoints': sorted(int(s) for s in copied)}
    (dest / 'result.json').write_text(json.dumps(res))
    vol.commit()
    print(f'TRAIN DONE {json.dumps(res)}', flush=True)
    return res


# ---------------------------------------------------------------------------------------------------- coverage
@app.function(image=render_image, cpu=2.0, memory=8192, volumes={'/vol': vol}, timeout=3600)
def positions(files: list):
    """Where the recorded pieces happen, from their joint states by FK (gripper frame): grasp = where the jaws were
    first commanded shut, release = where they were first opened, nav_pick = end, nav_place = end."""
    import mujoco as mj
    import numpy as np
    m = mj.MjModel.from_xml_path(f'{R}/assets/so101/menagerie/so101.xml')
    d = mj.MjData(m)
    joints = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
    adr = [m.jnt_qposadr[m.joint(j).id] for j in joints]
    site = m.site('gripperframe').id

    def fk(q):
        d.qpos[adr] = q
        mj.mj_kinematics(m, d)
        return d.site_xpos[site].copy()
    out = []
    for f in files:
        for sg in pickle.loads(Path(f).read_bytes())['segments']:
            st = np.asarray([fr['state'] for fr in sg['frames']]); a = np.asarray(sg['actions'])
            if sg['skill'] == 'grasp':
                k = next((i for i in range(len(a)) if a[i, 5] < .25), len(a) - 1)
            elif sg['skill'] == 'release':
                k = next((i for i in range(len(a)) if a[i, 5] > .3), len(a) - 1)
            else:
                k = len(st) - 1
            p = fk(st[k])
            out.append([sg['skill'], sg.get('scene', ''), sg.get('kind', ''), sg.get('pose', ''), round(float(p[0]), 4),
                        round(float(p[1]), 4), round(float(p[2]), 4), bool(sg.get('wide_start', False)), Path(f).parent.name])
    return out


@app.local_entrypoint()
def coverage_main(tags: str = 'sk1_real,sk1_real2,sk1_lab', per: int = 8):
    files = sorted(f'/vol/pkl/{t}/{e.path.split("/")[-1]}' for t in tags.split(',') for e in vol.listdir(f'pkl/{t}')
                   if e.path.endswith('.pkl'))
    rows = [r for chunk in positions.map([files[i:i + per] for i in range(0, len(files), per)]) for r in chunk]
    out = LAB / 'runs' / 'skill_segments' / 'coverage.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))
    print(f'COVERAGE DONE {len(rows)} rows -> {out}', flush=True)


@app.function(image=render_image, cpu=1.0, memory=8192, volumes={'/vol': vol}, timeout=1800)
def trial_infos(tag: str):
    vol.reload()
    return [i for f in sorted(Path(f'/vol/pkl/{tag}').glob('*.pkl')) for i in pickle.loads(f.read_bytes())['infos']]


@app.local_entrypoint()
def infos_main(tags: str = 'ab_teacher,ab_low'):
    out = {t: trial_infos.remote(t) for t in tags.split(',')}
    p = LAB / 'runs' / 'skill_segments' / f'infos_{"_".join(tags.split(","))}.json'
    p.write_text(json.dumps(out, default=str))
    print('INFOS DONE', p, {t: len(v) for t, v in out.items()}, flush=True)


# --------------------------------------------------------------------------------------------------------- eval
@app.function(image=eval_image, gpu='L4', cpu=4.0, memory=16384, volumes={'/vol': vol}, timeout=3 * 3600, secrets=secrets,
              retries=1)
def evaluate(ckpt: str, mode: str, scene: str, first_seed: int, trials: int, tag: str):
    """Closed-loop sim eval (src/data/skill_eval.py) of one checkpoint on held-out seeds. ckpt: 's4' or a volume path."""
    import sys
    sys.path.insert(0, R)
    os.chdir(R)
    print('EGL driver:', _egl_icd(), flush=True)
    from src.data.skill_eval import evaluate as run_eval
    path = fetch_s4() if ckpt == 's4' else ckpt
    out = Path(f'/vol/evals/{tag}/{first_seed}.json')
    if out.exists():
        return json.loads(out.read_text())
    rows, summ = run_eval(path, mode, scene, first_seed, trials, device='cuda', log=lambda m: print(m, flush=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summ, 'rows': rows}, default=str))
    vol.commit()
    return {'summary': summ, 'rows': rows}


@app.function(image=eval_image, gpu='L4', cpu=4.0, memory=16384, volumes={'/vol': vol}, timeout=3 * 3600, secrets=secrets,
              retries=1)
def evaluate_grid(ckpt: str, mode: str, cells: list, tag: str, k: int, plates: bool = True):
    import sys
    sys.path.insert(0, R)
    os.chdir(R)
    _egl_icd()
    from src.data.skill_eval import evaluate_grid as run_grid
    out = Path(f'/vol/evals/{tag}/grid_{k:02d}.json')
    if out.exists():
        return json.loads(out.read_text())
    rows, summ = run_grid(fetch_s4() if ckpt == 's4' else ckpt, mode, [tuple(c) for c in cells], device='cuda',
                          log=lambda m: print(m, flush=True), plates_on=plates)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summ, 'rows': rows}, default=str))
    vol.commit()
    return {'summary': summ, 'rows': rows}


@app.local_entrypoint()
def grid_main(ckpt: str = 's4', mode: str = 'ik', shards: int = 8, tag: str = '', reps: int = 2, no_plates: bool = False,
              shift: float = 0.0, every: int = 1):
    """Brick-position grid eval (src/data/skill_eval.py grid_cells / prepare_grid): one upright brick per trial.
    --no-plates: plates become invisible drop spots, so the cells under them are evaluated too.
    Eval Budget Ban (AGENTS.md): > ~$0.50 or > 2 containers needs the owner's OK; the cheap form is
    --shards 2 --every 2 (93 trials of which ~54 run, ~$0.45 on 2 L4s, ~15 min), comparable trial-for-trial with
    the even-indexed trials of the existing full-grid results."""
    import sys
    sys.path.insert(0, str(LAB))
    from src.data.skill_eval import grid_cells, summarize
    cells = grid_cells(reps=reps, shift=shift)[::every]   # --every 2: half the trials, identical to the full grid's
    tag = tag or ('s4' if ckpt == 's4' else f'{Path(ckpt).parent.name}_{Path(ckpt).name}') + f'_grid_{mode}' + \
        ('_noplates' if no_plates else '') + (f'_shift{round(shift * 100)}' if shift else '') + (f'_every{every}' if every > 1 else '')
    rows = []
    for res in evaluate_grid.starmap([(ckpt, mode, cells[i::shards], tag, i, not no_plates) for i in range(shards)], order_outputs=False):
        rows += res['rows']
    out = LAB / 'runs' / 'skill_segments' / 'evals' / f'{tag}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'ckpt': ckpt, 'mode': mode, 'summary': summarize(rows), 'rows': rows}, indent=1, default=str))
    print('GRID DONE', tag, json.dumps(summarize(rows)), flush=True)


@app.local_entrypoint()
def eval_main(ckpt: str = 's4', mode: str = 'ik', scene: str = 'real', trials: int = 40, shards: int = 4, tag: str = '',
              first_seed: int = 0):
    """ckpt: 's4' or a volume path such as /vol/runs/sk1_grabplus_all_s4init_26k/step_26000."""
    import sys
    sys.path.insert(0, str(LAB))
    from src.data.skill_eval import SEED_EVAL, summarize
    first_seed = first_seed or SEED_EVAL[scene]
    tag = tag or f'{Path(ckpt).parent.name + "_" + Path(ckpt).name if ckpt != "s4" else "s4"}_{mode}_{scene}_{trials}'
    per = -(-trials // shards)
    rows = []
    for res in evaluate.starmap([(ckpt, mode, scene, first_seed + k * per, min(per, trials - k * per), tag)
                                 for k in range(shards) if trials - k * per > 0], order_outputs=False):
        rows += res['rows']
    summ = summarize(rows)
    out = LAB / 'runs' / 'skill_segments' / 'evals' / f'{tag}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'ckpt': ckpt, 'mode': mode, 'scene': scene, 'summary': summ, 'rows': rows}, indent=1,
                              default=str))
    print('EVAL DONE', tag, json.dumps(summ), flush=True)


# ----------------------------------------------------------------------------------------------------- pipeline
@app.function(image=train_image, cpu=1.0, memory=4096, volumes={'/vol': vol}, timeout=24 * 3600, secrets=secrets)
def pipeline(cfg: dict):
    """The whole run inside Modal (survives the laptop): record -> build both datasets -> train both. Progress lines
    go to the app log and /vol/pipeline/<name>.log; each stage is skipped when its output already exists."""
    name = cfg['name']
    logf = Path(f'/vol/pipeline/{name}.log')
    logf.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
        print(line, flush=True)
        with logf.open('a') as fh:
            fh.write(line + '\n')
        vol.commit()
    log(f'PIPELINE START {json.dumps(cfg)}')
    from collections import Counter
    # recordings: (tag suffix, scene, trials, first seed); shards already on the volume are reused (record_gpu)
    recs = cfg.get('recordings') or [('real', 'real', cfg['real_trials'], cfg['real_seed']),
                                     ('lab', 'lab', cfg['lab_trials'], cfg['lab_seed'])]
    for suffix, scene, trials, seed in recs:
        tag = f'{name}_{suffix}'
        shards = [(seed + i * cfg['per_worker'], cfg['per_worker']) for i in range(trials // cfg['per_worker'])]
        groups = [shards[i:i + cfg['procs']] for i in range(0, len(shards), cfg['procs'])]
        skills, fails, t0, done = Counter(), Counter(), time.time(), 0
        for batch in record_gpu.starmap([(tag, g, scene, cfg['procs']) for g in groups], order_outputs=False,
                                        return_exceptions=True):
            if isinstance(batch, Exception):
                log(f'RECORD SHARD FAILED {scene}: {batch!r}'[:400])
                continue
            for res in batch:
                done += 1
                for i in res['infos']:
                    skills.update(i.get('segments', []))
                    fails[i.get('fail', 'ok').split(':')[0]] += 1
            log(f'record {scene}: shards {done}/{len(shards)} trials {sum(fails.values())} segments {dict(skills)} '
                f'outcome {dict(fails)} wall {time.time() - t0:.0f}s')
        log(f'RECORD DONE {scene}: {dict(skills)}')
    vol.reload()
    # XO sees the top view, so only scenes rendered with the real rig's top camera go in (the lab scene's top camera is
    # the real kit's camera pose on the other side of the table); GRAB+ is hand-only and takes every scene.
    sets = cfg.get('datasets') or [('all_top', f'{name}_xo', ['real', 'lab'], cfg['xo_steps']),
                                   ('hand_gr', f'{name}_grabplus', ['real', 'lab'], cfg['gr_steps'])]
    builds, tagmap = {}, {}
    for variant, ds, suffixes, _ in sets:
        tags = [f'{name}_{x}' for x in suffixes]
        tagmap[ds] = tags
        files = sorted(f'/vol/pkl/{t}/{e.path.split("/")[-1]}' for t in tags for e in vol.listdir(f'pkl/{t}')
                       if e.path.endswith('.pkl'))
        if Path(f'/vol/ds/{ds}/meta/info.json').exists():
            log(f'build {ds}: exists, skipped')
            continue
        log(f'build {ds}: {len(files)} shard files from {tags}')
        parts = max(1, min(cfg['parts'], len(files)))
        groups = [files[i::parts] for i in range(parts)]
        builds[ds] = (variant, build_part.starmap([(ds, variant, g, k) for k, g in enumerate(groups)],
                                                  order_outputs=False, return_exceptions=True))
    for ds, (variant, it) in builds.items():
        n = sum(1 for r in it if not isinstance(r, Exception) or log(f'BUILD PART FAILED {ds}: {r!r}'[:300]))
        meta = aggregate.remote(ds, variant, tagmap[ds], cfg.get('push', True))
        log(f'BUILD DONE {ds}: {n} parts {json.dumps(meta)}')
    runs = []
    for variant, ds, _, steps in sets:
        run = f'{ds}_s4init_{steps // 1000}k'
        log(f'TRAIN START {run} ({steps} steps, batch {cfg["batch"]})')
        runs.append((run, train.spawn(ds, variant, steps, cfg['batch'], cfg['save_every'], run, 12, cfg.get('push', True), cfg['hf_every'])))
    for run, call in runs:
        try:
            log(f'TRAIN DONE {run}: {json.dumps(call.get())}')
        except Exception as exc:
            log(f'TRAIN FAILED {run}: {exc!r}'[:400])
    log('PIPELINE DONE')


@app.local_entrypoint()
def pipeline_main(name: str = 'sk1', real_trials: int = 2750, lab_trials: int = 1250, xo_steps: int = 30000,
                  gr_steps: int = 26000, batch: int = 64, save_every: int = 2000, hf_every: int = 10000,
                  per_worker: int = 25, procs: int = 8, parts: int = 60, tiny: bool = False):
    cfg = dict(name=name, real_trials=real_trials, lab_trials=lab_trials, real_seed=8_100_000, lab_seed=8_600_000,
               xo_steps=xo_steps, gr_steps=gr_steps, batch=batch, save_every=save_every, hf_every=hf_every,
               per_worker=per_worker, procs=procs, parts=parts)
    if tiny:
        cfg.update(name=name + '_tiny', real_trials=16, lab_trials=16, per_worker=2, parts=2, xo_steps=6, gr_steps=6,
                   batch=4, save_every=2, hf_every=4, push=False)
    elif name == 'sk1':
        # sk1 restart (owner 01:35): the lab scene's top camera is not the real one -> XO only from real-rig scenes,
        # +1,500 real-rig trials to keep ~10k XO pieces; GRAB+ (hand only) from all three tags, 26k steps (~3 passes)
        cfg['recordings'] = [('real', 'real', 2750, 8_100_000), ('lab', 'lab', 1250, 8_600_000),
                             ('real2', 'real', 1500, 8_300_000)]
        cfg['datasets'] = [('all_top', 'sk1_xo_realcam', ['real', 'real2'], xo_steps),
                           ('hand_gr', 'sk1_grabplus_all', ['real', 'real2', 'lab'], gr_steps)]
    call = pipeline.spawn(cfg)
    print(f'PIPELINE SPAWNED {cfg["name"]}: {call.object_id}', flush=True)
    if tiny:
        call.get()


@app.local_entrypoint()
def train_main(name: str = '', variant: str = 'hand_gr', steps: int = 20000, batch: int = 64,
               save_every: int = 2000, tiny: bool = False, run: str = '', push: bool = True, init: str = '',
               lr: float = 1e-4, spawn: bool = False):
    """--init /vol/runs/<run>/step_<n>: post-train from that policy instead of s4 (e.g. --lr 3e-5).
    --spawn: start the training and return (with `modal run --detach` it then survives the laptop; a blocking
    .remote() from the local entrypoint died with the laptop at step 5000 on 2026-12-06 05:41)."""
    if tiny:
        steps, batch, save_every = 4, 4, 2
    tag = 's4init' if not init else f'from_{Path(init).parent.name}_{Path(init).name}'
    run = run or f'{name}_{tag}_{steps // 1000}k' + ('_tiny' if tiny else '')
    if spawn:
        call = train.spawn(name, variant, steps, batch, save_every, run, push=push and not tiny, init=init, lr=lr)
        print(f'TRAIN SPAWNED {run}: {call.object_id}', flush=True)
        return
    print(train.remote(name, variant, steps, batch, save_every, run, push=push and not tiny, init=init, lr=lr), flush=True)
