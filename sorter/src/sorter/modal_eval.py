"""Run the sorter's evaluation scenes on Modal, one scene per container, so the laptop stays free.

    modal run src/sorter/modal_eval.py::main --models vision_v5 --out runs/sorter_v5
    modal run src/sorter/modal_eval.py::main --models vision_v5 --first-seed 94000 --scenes 6 --disturb pull --out runs/sorter_v5_pull
    modal run src/sorter/modal_eval.py::main --models vision_v5 --variant A --policy grasp_release_smolvla_v2 --out runs/sorter_v5_A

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


@app.function(image=image, cpu=4.0, memory=6144, volumes={'/vol': volume}, timeout=3 * 3600, max_containers=12)
def scene(seed: int, models: str, bricks: int, disturb: str, station: bool, variant: str, policy: str, video: bool,
          extra_marks: float = 0., tag: str = ''):
    """One scene; returns (result, latency samples per model, video bytes or None)."""
    import os
    os.chdir('/root/lab')
    sys.path.insert(0, '/root/lab')
    from src.sorter.run import load_skills, run_scene
    from src.vision.train import Inspector
    insp = Inspector(Path(f'/vol/runs/{models}'), 'CPU')
    skills = load_skills(variant, '/vol/runs/policies', 'cpu', policy)
    path = Path(f'/tmp/seed{seed}.mp4') if video else None
    result = run_scene(seed, insp, skills, bricks, 'nominal', disturb.split(',') if disturb else None, station, path,
                       log=lambda *m: print(*m, flush=True), extra_marks=extra_marks)
    clip = path.read_bytes() if path and path.exists() else None
    if tag:  # kept on the volume too: a dropped laptop connection cancels the scenes still running, not finished ones
        keep = Path(f'/vol/evals/{tag}')
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f'seed{seed}.json').write_text(json.dumps({'result': result, 'ms': insp.ms}, default=str))
        if clip:
            (keep / f'seed{seed}.mp4').write_bytes(clip)
        volume.commit()
    return result, insp.ms, clip


@app.local_entrypoint()
def main(models: str = 'vision_v5', out: str = 'runs/sorter', scenes: int = 10, first_seed: int = 93000, bricks: int = 4,
         disturb: str = '', station: bool = True, variant: str = 'scripted', policy: str = 'grasp_release_smolvla',
         extra_marks: float = 0., video: bool = True):
    sys.path.insert(0, str(LAB))
    from src.sorter.run import summarize
    out_dir = LAB / out
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(first_seed, first_seed + scenes))
    tag = Path(out).name
    jobs = [(s, models, bricks, disturb, station, variant, policy, video and k == 0, extra_marks, tag) for k, s in enumerate(seeds)]
    results, ms = [], {}
    for result, latency, clip in scene.starmap(jobs, order_outputs=False):
        results.append(result)
        for k, v in latency.items():
            ms.setdefault(k, []).extend(v)
        if clip:
            (out_dir / f'seed{result["seed"]}.mp4').write_bytes(clip)
        ok = sum(b['expected'] == b['ended'] for b in result['bricks'])
        print(f'seed {result["seed"]}: {ok}/{len(result["bricks"])} in the right box', flush=True)
        summarize(sorted(results, key=lambda r: r['seed']), ms, out_dir)
    print(json.dumps(summarize(sorted(results, key=lambda r: r['seed']), ms, out_dir), indent=1))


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
