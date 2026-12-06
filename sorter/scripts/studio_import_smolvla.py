"""Turn a LeRobot SmolVLA checkpoint (a pretrained_model folder) into a Physical AI Studio model and register it.

Studio imports only its own model format (`model.ckpt` + `exports/<backend>/manifest.json`, see
`physicalai-studio models import-dir`), not LeRobot folders, and its runtime feeds a model the cameras its export
names (`images.top` -> camera "top"). This runs inside Studio's container, which has physicalai and LeRobot 0.7, on
the CPU only, so a policy that runs on the laptop's GPU at the same time is not disturbed (studio_import_models.sh
copies the checkpoint and the follower calibration in and calls it).

Two layouts:
- path A (real data): camera1 = top, camera2 = hand, joints in Studio's m100 units. Loaded as Studio's SmolVLA with
  top/hand on the trained slots.
- simulation (s4 and the checkpoints trained on from it: GRAB+, s4-low, xo): the hand camera only (256x192) and the
  joints in the simulator's radians. The unit change of smolvla_grasp_test.py (m100_to_sim with the joint zero at
  tick 2047 and the follower calibration; the gripper laid linearly onto -0.17..1.745 rad) is affine per joint,
  s = a*m + b, so it is folded exactly into the normalisation (mean' = (mean - b) / a, std' = std / a, for the state
  and the action): the Studio model takes and returns m100 like everything else in Studio.

Steps: load; name the image features after Studio's cameras with the real resolutions (top 3x720x1280, hand
3x480x640: what the runtime delivers, the model resizes itself); compare a chunk with LeRobot on a real frame of the
path A data (same zero start noise; for a simulation checkpoint LeRobot gets the radians and the 256x192 picture as
in ~/grasp), refuse if they differ; write model.ckpt and the torch export, reload the checkpoint, check the export's
camera inputs; with --register, `physicalai-studio models import-dir --move` into the SO 101 project, tied to the
path A dataset's environment (Hand, Top, SideD; Hand first, which a one-camera export reads).
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = '76f16744-544b-4bf2-8e39-edb9d00c30f4'          # Studio project "SO 101"
DATASET = '9bf26d70-327f-47f0-b2c5-ade4e28f0ea8'          # NoDepth_1705_pathA_filtered (environment: Hand, Top, SideD)
DATASET_DIR = Path('/app/storage/datasets') / DATASET
STUDIO_CLI = '/app/application/backend/.venv/bin/physicalai-studio'
CAMERA_HW = {'top': (720, 1280), 'hand': (480, 640)}      # Studio's cameras as recorded
PATH_A = {'camera1': 'top', 'camera2': 'hand'}            # rename_map of the path A training
SIM = {'camera2': 'hand'}                                 # rename_map of the simulation training (wrist -> camera2)
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
SIM_ZERO, SIM_GRIP = 2047.0, (-0.17, 1.745)               # as in smolvla_grasp_test.py


def sim_affine(cal):
    """(a, b) with radians = a * m100 + b per joint: m100_to_sim of smolvla_grasp_test.py."""
    k = 2 * np.pi / 4096
    a, b = np.zeros(6), np.zeros(6)
    for i, j in enumerate(JOINTS):
        lo, hi = float(cal[j]['range_min']), float(cal[j]['range_max'])
        a[i], b[i] = (hi - lo) / 200 * k, ((hi - lo) / 2 + lo - SIM_ZERO) * k
    a[5], b[5] = (SIM_GRIP[1] - SIM_GRIP[0]) / 100, SIM_GRIP[0]
    return a, b


def real_sample(offset=10):
    """Frame pair, state, prompt and the recorded 50 actions, `offset` frames into episode 0 of the path A data."""
    import av
    import pandas as pd
    info = json.loads((DATASET_DIR / 'meta/info.json').read_text())
    episodes = pd.read_parquet(next((DATASET_DIR / 'meta/episodes').rglob('*.parquet')))
    row = episodes[episodes.episode_index == 0].iloc[0]
    images = {}
    for cam in ('top', 'hand'):
        key = f'observation.images.{cam}'
        video = DATASET_DIR / info['video_path'].format(video_key=key, chunk_index=int(row[f'videos/{key}/chunk_index']),
                                                        file_index=int(row[f'videos/{key}/file_index']))
        target = round(float(row[f'videos/{key}/from_timestamp']) * info['fps']) + offset
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == target:
                    images[cam] = torch.as_tensor(frame.to_ndarray(format='rgb24')).permute(2, 0, 1).float() / 255.0
                    break
    data = pd.read_parquet(next((DATASET_DIR / 'data').rglob('*.parquet')))
    ep0 = data[data.episode_index == 0].sort_values('frame_index')
    state = np.asarray(ep0.iloc[offset]['observation.state'], np.float32)
    actions = np.stack(ep0['action'].values[offset:offset + 50]).astype(np.float32)
    return images, state, str(row['tasks'][0]), actions


def lerobot_chunk(src, images, state, prompt, chunk, max_action_dim):
    """LeRobot's own prediction; images keyed by the checkpoint's camera names, state in its own units."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(src))
    cfg.device = 'cpu'
    policy = get_policy_class(cfg.type).from_pretrained(str(src), config=cfg).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(src),
                                         preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    batch = {'observation.state': torch.as_tensor(np.asarray(state, np.float32)), 'task': prompt}
    batch.update({f'observation.images.{slot}': img for slot, img in images.items()})
    with torch.inference_mode():
        out = post(policy.predict_action_chunk(pre(batch), noise=torch.zeros(1, chunk, max_action_dim)))
    return np.asarray(out.float().cpu()).reshape(-1, out.shape[-1])[:, :6]


def studio_chunk(policy, images, state, prompt):
    from physicalai.data.observation import Observation
    obs = Observation(state=torch.as_tensor(np.asarray(state, np.float32))[None],
                      images={cam: img[None] for cam, img in images.items()}, task=[prompt])
    with torch.inference_mode():
        out = policy.predict_action_chunk(obs)
    return np.asarray(out.float().cpu()).reshape(-1, out.shape[-1])[:, :6]


def studio_stats(stats, layout, affine):
    """Image features named after Studio's cameras at their real resolution; state/action folded into m100."""
    out = {}
    for key, entry in copy.deepcopy(stats).items():
        if 'VISUAL' in str(entry.get('type', '')).upper():
            cam = layout[key.split('.')[-1]]
            entry['name'], entry['shape'] = cam, [3, *CAMERA_HW[cam]]
            key = f'observation.images.{cam}'
        elif affine is not None and ('state' in key or 'action' in key):
            a, b = (np.asarray(x)[:len(np.asarray(entry['mean']))] for x in affine)
            for field in ('mean', 'min', 'max', 'q01', 'q99'):
                if entry.get(field) is not None:
                    entry[field] = ((np.asarray(entry[field], np.float64) - b) / a).tolist()
            if entry.get('std') is not None:
                entry['std'] = (np.asarray(entry['std'], np.float64) / a).tolist()
        out[key] = entry
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', type=Path, help='LeRobot SmolVLA folder (config.json, model.safetensors, processors)')
    p.add_argument('name', help='model name in Studio')
    p.add_argument('--register', action='store_true', help='import into Studio (moves the written folder)')
    p.add_argument('--calib', type=Path, help="the follower's calibration json (simulation checkpoints only)")
    p.add_argument('--sim-prompt', default='grasp the brick below the gripper', help='prompt for the simulation check')
    p.add_argument('--out', type=Path, default=Path('/tmp/studio_import/out'))
    p.add_argument('--tolerance', type=float, default=2.0, help='largest allowed difference to LeRobot (m100 units)')
    a = p.parse_args()
    t0 = time.time()
    cfg = json.loads((a.src / 'config.json').read_text())
    cams = {k.split('.')[-1]: v['shape'] for k, v in cfg['input_features'].items() if k.startswith('observation.images.')}
    if cfg.get('type') == 'smolvla' and set(cams) == set(PATH_A):
        layout, affine = PATH_A, None
    elif cfg.get('type') == 'smolvla' and set(cams) == set(SIM) and sorted(cams['camera2'])[-2:] == [192, 256]:
        if a.calib is None:
            sys.exit('refused: a simulation checkpoint needs --calib (the follower calibration) for the units')
        layout, affine = SIM, sim_affine(json.loads(a.calib.read_text()))
    else:
        sys.exit(f"refused: type {cfg.get('type')}, cameras {cams}: neither path A nor the simulation layout")
    order = sorted(layout)                                    # camera1, camera2 -> slots 0, 1
    reorder = {layout[slot]: i for i, slot in enumerate(order)}

    from physicalai.policies import SmolVLA
    policy = SmolVLA(pretrained_name_or_path=str(a.src), dtype='float32', image_key_reorder_map=reorder,
                     num_cameras=len(order), use_random_input_noise=False).eval()
    lerobot_stats = copy.deepcopy(policy._dataset_stats)
    # The units follow from the statistics, not the cameras: m100 joints spread by tens, the simulator's radians by
    # less than about 1.5 (xo, trained in the simulation with a top camera, has the path A camera names)
    state_std = max(float(np.max(np.asarray(e['std']))) for k, e in lerobot_stats.items() if 'state' in k)
    if (state_std < 5) != (affine is not None):
        sys.exit(f'refused: state std up to {state_std:.2f} ({"radians" if state_std < 5 else "m100"}) does not fit the '
                 f'{"simulation" if affine is not None else "path A"} camera layout {sorted(cams)}: the top picture '
                 'of a simulation model with a top camera is cropped in a way this converter does not know')
    policy._update_preprocessor_stats(studio_stats(policy._dataset_stats, layout, affine))
    policy.eval()
    print(f'loaded as Studio SmolVLA in {time.time() - t0:.0f} s, camera slots {reorder}, '
          f'{"simulation units folded into m100" if affine is not None else "m100 units"}', flush=True)

    images, state, prompt, recorded = real_sample()
    if affine is None:
        studio = studio_chunk(policy, images, state, prompt)
        lerobot = lerobot_chunk(a.src, {slot: images[layout[slot]] for slot in order}, state, prompt,
                                cfg['chunk_size'], cfg.get('max_action_dim', 32))
        note = (f'error to the recorded actions: Studio {np.abs(studio - recorded).mean():.2f}, '
                f'LeRobot {np.abs(lerobot - recorded).mean():.2f}')
    else:
        prompt = a.sim_prompt
        small = torch.nn.functional.interpolate(images['hand'][None], size=(192, 256), mode='area')[0]   # as ~/grasp
        studio = studio_chunk(policy, {'hand': small}, state, prompt)
        sim_state = affine[0] * state + affine[1]
        lerobot = (lerobot_chunk(a.src, {'camera2': small}, sim_state, prompt, cfg['chunk_size'],
                                 cfg.get('max_action_dim', 32)) - affine[1]) / affine[0]
        full = studio_chunk(policy, {'hand': images['hand']}, state, prompt)
        note = (f'Studio with the full 640x480 hand picture vs 256x192: mean diff {np.abs(full - studio).mean():.2f}, '
                f'max {np.abs(full - studio).max():.2f}')
    diff = float(np.abs(studio - lerobot).max())
    print(f'"{prompt}": Studio vs LeRobot max diff {diff:.3f}, mean {np.abs(studio - lerobot).mean():.3f} (m100); '
          f'{note}', flush=True)
    if not diff <= a.tolerance:
        sys.exit(f'refused: the Studio model differs from LeRobot by {diff:.2f} > {a.tolerance} (nothing written)')

    import lightning
    out = a.out / a.name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    hparams = dict(policy.hparams)
    hparams['dataset_stats'] = policy._dataset_stats
    torch.save({'state_dict': policy.state_dict(), 'hyper_parameters': hparams, 'epoch': 0, 'global_step': 0,
                'pytorch-lightning_version': lightning.__version__}, out / 'model.ckpt')
    reloaded = SmolVLA.load_from_checkpoint(str(out / 'model.ckpt'), map_location='cpu').eval()
    check = {'hand': small} if affine is not None else images
    again = float(np.abs(studio_chunk(reloaded, check, state, prompt) - studio).max())
    print(f'model.ckpt reloaded: max diff {again:.4f}', flush=True)
    if again > 1e-3:
        sys.exit('refused: model.ckpt does not reproduce the model')
    backend = next(b for b in policy.get_supported_export_backends() if str(getattr(b, 'value', b)) == 'torch')
    policy.export(out / 'exports' / 'torch', backend=backend)
    manifest = json.loads((out / 'exports/torch/manifest.json').read_text())
    inputs = {f['init_args']['name']: f['init_args']['shape'] for f in manifest['model']['input_features']
              if f['init_args']['ftype'] == 'VISUAL'}
    want = {'images': [3, 480, 640]} if affine is not None else {'images.top': [3, 720, 1280], 'images.hand': [3, 480, 640]}
    print(f'export camera inputs {inputs}', flush=True)
    if inputs != want:
        sys.exit(f'refused: the export reads {inputs}, Studio needs {want}')
    (out / 'source.json').write_text(json.dumps({
        'source': str(a.src), 'converted': time.strftime('%Y-%m-%d %H:%M'), 'camera_slots': reorder,
        'units': 'simulation radians folded into m100 (joint zero tick 2047, follower calibration below)'
                 if affine is not None else 'm100',
        'calibration': json.loads(a.calib.read_text()) if affine is not None else None,
        'check': {'prompt': prompt, 'max_diff_to_lerobot': diff, 'note': note},
        'lerobot_stats': lerobot_stats,
        'train_config': json.loads((a.src / 'train_config.json').read_text()) if (a.src / 'train_config.json').is_file() else None,
    }, indent=1, default=str))
    size = sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e9
    print(f'written {out} ({size:.1f} GB) in {time.time() - t0:.0f} s', flush=True)
    if a.register:
        subprocess.run([STUDIO_CLI, 'models', 'import-dir', '--source-dir', str(out), '--project-id', PROJECT,
                        '--dataset-id', DATASET, '--model-name', a.name, '--move'], check=True)


if __name__ == '__main__':
    main()
