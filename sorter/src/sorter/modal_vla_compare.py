"""Which VLA follows the orchestrator's words best? SmolVLA, Pi0.5 and MolmoAct2, each lightly fine-tuned with Physical
AI Studio's library on the same simulated, prompted demonstrations, then tested in the simulation in closed loop.

The end-to-end split it tests: the VLA picks the brick the prompt names, starting from the parked pose ("pick up the
blue 2x4 brick"), and after the scripted inspection it puts the brick into the bin the prompt names, starting from the
station pose ("put the brick in the red bin"). The target is in the words alone: no marker, no target in the state.

    modal run --detach src/sorter/modal_vla_compare.py::record_main --pick 300 --place 150   # /vol/demos_lang
    modal run --detach src/sorter/modal_vla_compare.py::convert_main                          # /vol/datasets/sorter_lang
    modal run --detach src/sorter/modal_vla_compare.py::train_main --policy smolvla           # also pi05, molmoact2
    modal run --detach src/sorter/modal_vla_compare.py::eval_main --policy smolvla

Results go to /vol/vla_compare/<policy>/ (checkpoint, train.json, eval.json).
"""
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import modal

LAB = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/lab')
app = modal.App('so101-vla-compare')
volume = modal.Volume.from_name('so101-vision')
STUDIO = 'd5700783f671fcb82958e52e36611203949de418'   # physical-ai-studio main, 4 Dec 2026
RUNTIME = '9cc1c8754ee9fa53db0f3851f6ebf74ac4cd8449'  # the runtime revision that Studio's library pins
DATA = '/vol/datasets/sorter_lang'


def with_lab(image):
    return (image.add_local_dir(LAB / 'src', '/root/lab/src', ignore=['**/__pycache__'])
            .add_local_dir(LAB / 'configs', '/root/lab/configs')
            .add_local_dir(LAB / 'assets/so101/menagerie', '/root/lab/assets/so101/menagerie'))


# the sorter's evaluation image (src/sorter/modal_eval.py), for recording in the simulation
sim_image = with_lab(modal.Image.debian_slim(python_version='3.12')
                     .apt_install('libosmesa6', 'libglib2.0-0', 'libgl1', 'ffmpeg')
                     .uv_pip_install('mujoco==3.3.7', 'gymnasium', 'numpy', 'scipy', 'pyyaml', 'opencv-python-headless',
                                     'PyOpenGL', 'pillow', 'ultralytics==8.4.220', 'openvino==2026.3.1', 'torch==2.10.0',
                                     'torchvision==0.25.0', 'lerobot[smolvla]==0.4.4')
                     .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa'}))
# Physical AI Studio's library with the three policies, plus the simulation for the closed-loop test
studio_image = with_lab(modal.Image.debian_slim(python_version='3.12')
                        .apt_install('git', 'ffmpeg', 'libgl1', 'libglib2.0-0', 'libosmesa6')
                        .run_commands('git clone https://github.com/open-edge-platform/physical-ai-studio.git /pas',
                                      f'cd /pas && git checkout {STUDIO}',
                                      f'pip install "physicalai @ git+https://github.com/openvinotoolkit/physicalai.git@{RUNTIME}"',
                                      'pip install -e /pas/plugins/policies/lerobot',
                                      'pip install "/pas/library[cu132,pi05,smolvla,molmoact2]"',
                                      'pip install mujoco==3.3.7 gymnasium scipy pyyaml opencv-python-headless PyOpenGL '
                                      'ultralytics==8.4.220')
                        .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa', 'HF_HOME': '/vol/hf'}))

# Light fine-tunes from each policy's pretrained base, after Studio's own SO-101 configs
# (library/configs/physicalai/{pi05/so101,molmoact2/so101}; SmolVLA from its default).
POLICIES = {
    'smolvla': {'gpu': 'L4', 'steps': 3000, 'batch': 32,
                'model': {'class_path': 'physicalai.policies.SmolVLA',
                          'init_args': {'pretrained_name_or_path': 'lerobot/smolvla_base', 'image_key_reorder_map': {},
                                        'num_cameras': 0}}},
    'pi05': {'gpu': 'H100', 'steps': 3000, 'batch': 16,
             'model': {'class_path': 'physicalai.policies.Pi05',
                       'init_args': {'pretrained_name_or_path': 'lerobot/pi05_base', 'paligemma_variant': 'gemma_2b',
                                     'action_expert_variant': 'gemma_300m', 'dtype': 'bfloat16', 'n_obs_steps': 1,
                                     'chunk_size': 50, 'n_action_steps': 50, 'max_state_dim': 32, 'max_action_dim': 32,
                                     'image_resolution': [224, 224], 'num_inference_steps': 10,
                                     'freeze_vision_encoder': False, 'train_expert_only': False,
                                     'gradient_checkpointing': True, 'compile_model': False, 'optimizer_lr': 2.5e-5,
                                     'optimizer_weight_decay': 0.01, 'optimizer_grad_clip_norm': 1.0,
                                     'scheduler_warmup_steps': 100, 'scheduler_decay_lr': 2.5e-6}}},
    'molmoact2': {'gpu': 'H100', 'steps': 3000, 'batch': 16,
                  'model': {'class_path': 'physicalai.policies.MolmoAct2',
                            'init_args': {'pretrained_name_or_path': 'allenai/MolmoAct2-SO100_101', 'n_obs_steps': 1,
                                          'chunk_size': 30, 'n_action_steps': 30, 'use_random_input_noise': True,
                                          'lora_enabled': True, 'gradient_checkpointing': True, 'adapt_to_so101': True,
                                          'preserve_pretrained_normalization_in_training': False,
                                          'setup_type': 'single so100/so101 robotic arm in molmoact2',
                                          'control_mode': 'absolute joint pose', 'optimizer_lr': 1e-5,
                                          'optimizer_vit_lr': 5e-6, 'optimizer_connector_lr': 5e-6,
                                          'optimizer_action_expert_lr': 5e-5, 'scheduler_warmup_steps': 200,
                                          'scheduler_decay_lr': 1e-6}}},
}


def lab():
    import os
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')


@app.function(image=sim_image, cpu=2.0, memory=4096, volumes={'/vol': volume}, timeout=3600, retries=1)
def record(skill: str, first_seed: int, count: int):
    lab()
    from src.sorter.demos import record_episode
    out = Path(f'/vol/demos_lang/{skill}') / f'{first_seed:06d}.pkl'
    if out.exists():  # recorded by an earlier, interrupted run
        return skill, len(pickle.loads(out.read_bytes())), 0
    eps, tried = [], 0
    while len(eps) < count and tried < 4 * count:
        ep = record_episode(skill, first_seed + tried)
        tried += 1
        if ep:
            eps.append(ep)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(eps))
    volume.commit()
    return skill, len(eps), tried


@app.local_entrypoint()
def record_main(pick: int = 300, place: int = 150, per_worker: int = 10, first_seed: int = 80000):
    jobs = [('pick', first_seed + i * 1000, per_worker) for i in range(pick // per_worker)]
    jobs += [('place', first_seed + 500 + i * 1000, per_worker) for i in range(place // per_worker)]
    done = {}
    for skill, n, tried in record.starmap(jobs, order_outputs=False):
        d = done.setdefault(skill, [0, 0])
        d[0], d[1] = d[0] + n, d[1] + tried
    print(json.dumps({k: f'{n} demonstrations from {t} tries' for k, (n, t) in done.items()}))


@app.function(image=studio_image, cpu=8.0, memory=32768, volumes={'/vol': volume}, timeout=2 * 3600)
def convert():
    """The prompted demonstrations as one LeRobot v3 dataset, written with Studio's LeRobot, plus a probe of how
    Studio's data module hands a batch to a policy (the closed-loop test builds its observations the same way)."""
    lab()
    import shutil
    from src.sorter.demos import to_lerobot
    volume.reload()
    eps = [e for skill in ('pick', 'place') for f in sorted(Path(f'/vol/demos_lang/{skill}').glob('*.pkl'))
           for e in pickle.loads(f.read_bytes())]
    if Path(DATA).exists():
        shutil.rmtree(DATA)
    to_lerobot(eps, DATA, 'local/sorter_lang', 'lang')
    volume.commit()
    probe = describe_batch()
    report = {'episodes': len(eps), 'frames': sum(len(e['frames']) for e in eps),
              'by_skill': {s: sum(e['skill'] == s for e in eps) for s in ('pick', 'place')},
              'prompts': sorted({e['prompt'] for e in eps})[:40], 'batch': probe}
    Path('/vol/vla_compare').mkdir(parents=True, exist_ok=True)
    Path('/vol/vla_compare/dataset.json').write_text(json.dumps(report, indent=1, default=str))
    volume.commit()
    return report


def data_module(batch):
    from physicalai.data.lerobot import LeRobotDataModule
    return LeRobotDataModule(repo_id='local/sorter_lang', root=DATA, train_batch_size=batch, data_format='physicalai',
                             val_gym=None)


def describe_batch():
    dm = data_module(1)
    dm.setup('fit')
    b = next(iter(dm.train_dataloader()))

    def desc(v):
        if isinstance(v, dict):
            return {k: desc(x) for k, x in v.items()}
        if hasattr(v, 'shape'):
            return f'{type(v).__name__} {tuple(v.shape)} {getattr(v, "dtype", "")} [{float(v.min()):.3g}, {float(v.max()):.3g}]'
        return repr(v)[:200]
    return {k: desc(getattr(b, k)) for k in ('images', 'state', 'task', 'action', 'task_index') if getattr(b, k, None) is not None}


def train_impl(policy: str, steps: int):
    lab()
    import yaml
    volume.reload()
    spec = POLICIES[policy]
    steps = steps or spec['steps']
    out = Path(f'/vol/vla_compare/{policy}')
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads(json.dumps(spec['model']))
    if policy != 'smolvla':
        model['init_args']['scheduler_decay_steps'] = steps
    config = {'model': model,
              'data': {'class_path': 'physicalai.data.lerobot.LeRobotDataModule',
                       'init_args': {'repo_id': 'local/sorter_lang', 'root': DATA, 'train_batch_size': spec['batch'],
                                     'data_format': 'physicalai', 'val_gym': None, 'num_workers': 8}},
              'trainer': {'max_steps': steps, 'accelerator': 'gpu', 'devices': 1, 'precision': 'bf16-mixed',
                          'log_every_n_steps': 50, 'default_root_dir': str(out / 'run'), 'limit_val_batches': 0,
                          'enable_checkpointing': True}}
    (out / 'config.yaml').write_text(yaml.safe_dump(config))
    t0 = time.time()
    fit = subprocess.run(['physicalai', 'fit', '--config', str(out / 'config.yaml')], capture_output=True, text=True)
    ckpts = sorted((out / 'run').rglob('*.ckpt'), key=lambda p: p.stat().st_mtime)
    report = {'policy': policy, 'steps': steps, 'batch': spec['batch'], 'gpu': spec['gpu'], 'returncode': fit.returncode,
              'minutes': round((time.time() - t0) / 60, 1), 'checkpoint': str(ckpts[-1]) if ckpts else None,
              'log_tail': (fit.stdout + fit.stderr)[-4000:]}
    (out / 'train.json').write_text(json.dumps(report, indent=1))
    volume.commit()
    return report


@app.function(image=studio_image, gpu='L4', cpu=8.0, memory=49152, volumes={'/vol': volume}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name('huggingface')])
def train_l4(policy: str, steps: int = 0):
    return train_impl(policy, steps)


@app.function(image=studio_image, gpu='H100', cpu=8.0, memory=98304, volumes={'/vol': volume}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name('huggingface')])
def train_h100(policy: str, steps: int = 0):
    return train_impl(policy, steps)


@app.function(image=studio_image, cpu=1.0, memory=2048, volumes={'/vol': volume}, timeout=12 * 3600)
def chain(policies: list, scenes: int = 15, workers: int = 5, skip_convert: bool = False):
    """Everything on Modal, so a dropped laptop connection stops nothing: convert, then each policy's training and
    its closed-loop test in parallel. Reports land in /vol/vla_compare/<policy>/."""
    if not skip_convert:
        print(json.dumps(convert.remote(), default=str)[:3000], flush=True)
    runs = [(p, (train_l4 if POLICIES[p]['gpu'] == 'L4' else train_h100).spawn(p, 0)) for p in policies]
    evals = []
    for policy, call in runs:
        report = call.get()
        print(policy, {k: v for k, v in report.items() if k != 'log_tail'}, flush=True)
        if report['returncode'] == 0 and report['checkpoint']:
            evals.append(evaluate.spawn(policy, scenes, workers))
    for call in evals:  # the chain stays alive until every test is written (a detached run keeps only this call)
        call.get()


@app.function(image=studio_image, cpu=1.0, memory=2048, volumes={'/vol': volume}, timeout=6 * 3600)
def evaluate(policy: str, scenes: int = 15, workers: int = 5, first_seed: int = 95000):
    seeds = list(range(first_seed, first_seed + scenes))
    fn = eval_l4 if policy == 'smolvla' else eval_a100
    rows, clip = [], None
    for got in fn.starmap([(policy, seeds[i::workers], i == 0) for i in range(workers)], order_outputs=False,
                          return_exceptions=True):
        if isinstance(got, BaseException):
            print(f'a worker failed: {got!r}'[:800], flush=True)
            continue
        rows += got[0]
        clip = clip or got[1]
    out = Path(f'/vol/vla_compare/{policy}')
    if clip:
        (out / 'pick_example.mp4').write_bytes(clip)
    (out / 'eval.json').write_text(json.dumps({'summary': summarize(rows), 'rows': rows}, indent=1, default=str))
    volume.commit()


def summarize(rows):
    summary = {}
    for skill in ('pick', 'place'):
        rs = [r for r in rows if r['skill'] == skill]
        ms = sorted(r['chunk_ms'] for r in rs if r['chunk_ms'])
        summary[skill] = {'trials': len(rs), **{o: sum(r['outcome'] == o for r in rs) for o in sorted({r['outcome'] for r in rs})},
                          'chunk_ms_median': ms[len(ms) // 2] if ms else None}
    pairs = {}
    for r in rows:
        if r['skill'] == 'pick':
            pairs.setdefault(r['seed'], []).append(r)
    both = [p for p in pairs.values() if len(p) == 2]
    summary['pick_pairs'] = {'pairs': len(both), 'both_right': sum(all(r['outcome'] == 'right' for r in p) for p in both),
                             'same_brick_for_both_prompts': sum(bool(p[0]['lifted']) and p[0]['lifted'] == p[1]['lifted'] for p in both)}
    return summary


@app.local_entrypoint()
def chain_main(policies: str = 'smolvla,pi05,molmoact2', skip_convert: bool = False):
    call = chain.spawn(policies.split(','), skip_convert=skip_convert)
    print('chain started on Modal:', call.object_id)


@app.local_entrypoint()
def convert_main():
    print(json.dumps(convert.remote(), indent=1, default=str))


@app.local_entrypoint()
def train_main(policy: str = 'smolvla', steps: int = 0):
    fn = train_l4 if POLICIES[policy]['gpu'] == 'L4' else train_h100
    report = fn.remote(policy, steps)
    print(json.dumps({k: v for k, v in report.items() if k != 'log_tail'}, indent=1))
    print(report['log_tail'][-2500:])


def policy_class(path):
    import importlib
    module, name = path.rsplit('.', 1)
    return getattr(importlib.import_module(module), name)


class Live:
    """Observations in the format Studio's data module hands the policy in training (a one-sample batch from the
    dataset as the template), filled with the simulation's cameras, joints and the prompt."""

    def __init__(self, template, tasks):
        self.t, self.tasks = template, tasks

    def __call__(self, env, prompt, device):
        import dataclasses
        import cv2
        import numpy as np
        import torch
        from src.sorter.demos import SIZE
        frames = {'top': env.camera('top', noise=False)[0], 'wrist': env.camera('wrist', noise=False)[0]}
        images = {}
        for key, ref in self.t.images.items():
            img = frames['wrist' if 'wrist' in key else 'top']
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)  # as recorded (src/sorter/demos.py jpeg())
            img = cv2.imdecode(cv2.imencode('.jpg', img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)[..., ::-1]
            h, w = ref.shape[-2:]
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
            x = x.float() / 255 if ref.dtype.is_floating_point else x.to(ref.dtype)
            images[key] = x.reshape(ref.shape)
        state = torch.as_tensor(env.q, dtype=self.t.state.dtype).reshape(self.t.state.shape)
        task = self.t.task
        task = [prompt] if isinstance(task, (list, tuple)) else prompt if isinstance(task, str) else task
        extra = {}
        if getattr(self.t, 'task_index', None) is not None and prompt in self.tasks:
            extra['task_index'] = torch.full_like(self.t.task_index, self.tasks.index(prompt))
        obs = dataclasses.replace(self.t, images=images, state=state, task=task, action=None, **extra)
        return obs.to(device)


def scene(seed, skill):
    """The recorder's scene (src/sorter/demos.py record_lang_episode): sorter, unambiguous targets, parked pose."""
    import numpy as np
    from src.sorter.demos import BOXES, SHAPES, brick_color
    from src.sorter.pipeline import Sorter
    from src.sorter.run import make_env, paint_special_box
    r = np.random.default_rng(seed)
    env = make_env('nominal')
    env.reset(seed=seed, options={'task': 0, 'brick_count': int(r.integers(3, 6))})
    paint_special_box(env)
    sorter = Sorter(env, insp=None, log=lambda *_: None)
    sorter.arm.obs = env.observe()
    sorter.calibrate_gripper()
    bricks = [b for b in env.rnd.bricks if b.kind in SHAPES]
    names = {b.name: (brick_color(env, b), SHAPES[b.kind]) for b in bricks}
    unique = [b for b in bricks if list(names.values()).count(names[b.name]) == 1]
    sorter.arm.move_joints(np.asarray(env.cfg['robot']['home'], float) + np.r_[r.normal(0, .04, 5), 0])
    return env, sorter, unique, names, r, [k for k in BOXES if k in env.rnd.bins]


def run_policy(model, live, env, sorter, prompt, done, limit, video=None):
    """Closed loop: one action per control tick, a new chunk whenever the policy's queue is empty."""
    import time
    import numpy as np
    import torch
    model.reset()
    times, ticks = [], 0
    while ticks < limit:
        queue = getattr(model, '_action_queue', None)
        with torch.no_grad():
            if queue is None or len(queue) == 0:
                obs = live(env, prompt, 'cuda')
                t0 = time.time()
                action = model.select_action(obs)
                torch.cuda.synchronize()
                times.append(time.time() - t0)
                if video is not None:
                    video.append(np.concatenate([env.camera('top', noise=False)[0], env.camera('wrist', noise=False)[0]], axis=1))
            else:
                action = model.select_action(None)
        a = action.float().cpu().numpy().reshape(-1)[:6]
        sorter.arm.tick(a.astype(float), True)
        ticks += 1
        if done():
            break
    return ticks, times


def eval_impl(policy: str, seeds: list, video: bool):
    lab()
    import numpy as np
    import torch
    from src.sorter.demos import BOXES
    from src.sorter.scenes import STATION
    from src.sorter.pipeline import CARRY_HEIGHT
    from src.sorter.demos import true_node
    volume.reload()
    train = json.loads(Path(f'/vol/vla_compare/{policy}/train.json').read_text())
    model = policy_class(POLICIES[policy]['model']['class_path']).load_from_checkpoint(train['checkpoint'])
    model = model.to('cuda').eval()
    dm = data_module(1)
    dm.setup('fit')
    template = next(iter(dm.train_dataloader()))
    tasks = sorted(json.loads(Path('/vol/vla_compare/dataset.json').read_text())['prompts'])
    live = Live(template, tasks)
    rows, clip = [], [] if video else None
    for seed in seeds:
        # PICK: two different targets in the same scene, from the same start, to see whether the words steer it
        for k in range(2):
            env, sorter, unique, names, r, bins = scene(seed, 'pick')
            if len(unique) < 2:
                env.close()
                break
            target = unique[k]
            rest = {b.name: env.brick_position(b.name)[2] for b in unique}
            prompt = 'pick up the {} {}'.format(*names[target.name])
            up = {'n': 0}

            def lifted():
                return [n for n, z in rest.items() if env.brick_position(n)[2] > z + .04]

            def done():
                up['n'] = up['n'] + 1 if lifted() and sorter.holding() else 0
                return up['n'] >= 10
            ticks, times = run_policy(model, live, env, sorter, prompt, done, 450, clip if (clip is not None and not rows) else None)
            got = lifted()
            rows.append({'skill': 'pick', 'seed': seed, 'k': k, 'prompt': prompt, 'target': target.name,
                         'lifted': got, 'outcome': 'right' if got == [target.name] else 'wrong' if got else 'none',
                         'ticks': ticks, 'chunk_ms': round(1000 * float(np.median(times)), 1) if times else None})
            env.close()
        # PLACE: from the station pose with a brick in the jaws, to the named bin
        env, sorter, unique, names, r, bins = scene(seed + 100000, 'place')
        if not unique or not sorter.grasp(true_node(env, unique[0])):
            env.close()
            continue
        brick = unique[0]
        cam = env.data.cam_xpos[env.model.camera('inspect').id]
        toward = (cam - STATION)[:2] / np.linalg.norm((cam - STATION)[:2])
        q0, _ = sorter.arm.solve(STATION, float(np.arctan2(toward[1], toward[0])), vertical_weight=.3)
        q0[-1] = sorter.closed
        sorter.arm.follow_path([[*env.xyz[:2], CARRY_HEIGHT], [*STATION[:2], CARRY_HEIGHT]], None, sorter.closed,
                               vertical_weight=.008, speed=.2)
        sorter.arm.move_joints(q0, speed=.6)
        role = bins[int(r.integers(len(bins)))]
        prompt = f'put the brick in the {BOXES[role]}'
        opened = {'n': 0}

        def released():
            opened['n'] = opened['n'] + 1 if env.q[5] > sorter.grasp_open - .1 and env.xyz[2] > .1 else 0
            return opened['n'] >= 20
        ticks, times = run_policy(model, live, env, sorter, prompt, released, 450)
        for _ in range(40):
            env.step(sorter.arm.command(), observe=False)
        where = next((b for b in env.rnd.bins if env.in_bin(brick.name, b)), 'table' if not sorter.holding() else 'held')
        rows.append({'skill': 'place', 'seed': seed, 'prompt': prompt, 'target': role, 'ended': where,
                     'outcome': 'right' if where == role else 'wrong' if where in env.rnd.bins else where,
                     'ticks': ticks, 'chunk_ms': round(1000 * float(np.median(times)), 1) if times else None})
        env.close()
    mp4 = None
    if clip:
        import cv2
        path = Path(f'/tmp/{policy}_pick.mp4')
        h, w = clip[0].shape[:2]
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 4, (w, h))
        for f in clip:
            vw.write(f[..., ::-1])
        vw.release()
        mp4 = path.read_bytes()
    return rows, mp4


@app.function(image=studio_image, gpu='L4', cpu=4.0, memory=32768, volumes={'/vol': volume}, timeout=3 * 3600,
              secrets=[modal.Secret.from_name('huggingface')])
def eval_l4(policy: str, seeds: list, video: bool = False):
    return eval_impl(policy, seeds, video)


@app.function(image=studio_image, gpu='A100-80GB', cpu=4.0, memory=65536, volumes={'/vol': volume}, timeout=3 * 3600,
              secrets=[modal.Secret.from_name('huggingface')])
def eval_a100(policy: str, seeds: list, video: bool = False):
    return eval_impl(policy, seeds, video)


@app.local_entrypoint()
def eval_main(policy: str = 'smolvla', scenes: int = 15, first_seed: int = 95000, workers: int = 5):
    seeds = list(range(first_seed, first_seed + scenes))
    fn = eval_l4 if policy == 'smolvla' else eval_a100
    jobs = [(policy, seeds[i::workers], i == 0) for i in range(workers)]
    rows = []
    out = LAB / 'runs' / 'vla_compare' / policy
    out.mkdir(parents=True, exist_ok=True)
    for got in fn.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(got, BaseException):
            print(f'a worker failed: {got!r}'[:600])
            continue
        part, mp4 = got
        rows += part
        if mp4:
            (out / 'pick_example.mp4').write_bytes(mp4)
    summary = {}
    for skill in ('pick', 'place'):
        rs = [r for r in rows if r['skill'] == skill]
        summary[skill] = {'trials': len(rs), **{o: sum(r['outcome'] == o for r in rs) for o in sorted({r['outcome'] for r in rs})},
                          'chunk_ms_median': sorted(r['chunk_ms'] for r in rs if r['chunk_ms'])[len(rs) // 2] if rs else None}
    pairs = {}
    for r in rows:
        if r['skill'] == 'pick':
            pairs.setdefault(r['seed'], []).append(r)
    both = [p for p in pairs.values() if len(p) == 2]
    summary['pick_pairs'] = {'pairs': len(both), 'both_right': sum(all(r['outcome'] == 'right' for r in p) for p in both),
                             'same_brick_for_both_prompts': sum(p[0]['lifted'] and p[0]['lifted'] == p[1]['lifted'] for p in both)}
    (out / 'eval.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
