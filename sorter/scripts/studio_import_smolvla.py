"""Turn a LeRobot SmolVLA checkpoint (a pretrained_model folder) into a Physical AI Studio model and register it.

Studio imports only its own model format (`model.ckpt` + `exports/<backend>/manifest.json`, see
`physicalai-studio models import-dir`), not LeRobot folders. This runs inside Studio's container, which has
physicalai and LeRobot 0.7, on the CPU only, so a policy that runs on the laptop's GPU at the same time is not
disturbed:

    docker exec physical-ai-studio-xpu mkdir -p /tmp/studio_import
    docker cp ~/so101-models/<model> physical-ai-studio-xpu:/tmp/studio_import/<model>
    docker exec -i -w /app/application/backend physical-ai-studio-xpu .venv/bin/python - \\
        /tmp/studio_import/<model> <studio name> [--register] < studio_import_smolvla.py

1. Loads the checkpoint as Studio's own SmolVLA (physicalai), float32, with Studio's camera names on the camera
   slots it was trained with (top -> camera1, hand -> camera2, the rename map of our path A training).
2. Checks it against LeRobot on a real frame pair of the path A dataset (same zero start noise): the action chunks
   must agree, else nothing is written.
3. Writes a Studio model folder: model.ckpt (the Lightning checkpoint Studio loads to export or train further) and
   exports/torch (what Studio's runtime runs), plus source.json; reloads model.ckpt and checks it predicts the same.
4. With --register: `physicalai-studio models import-dir --move` into the SO 101 project, tied to the path A
   dataset's environment (cameras hand and top, SO-101 follower).

Only checkpoints in Studio's units (m100 joints) with the top and hand cameras qualify. The simulation-trained ones
(hand camera 256x192 only, joints in radians) would get m100 values from Studio and move the arm wrongly: refused.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = '76f16744-544b-4bf2-8e39-edb9d00c30f4'          # Studio project "SO 101"
DATASET = '9bf26d70-327f-47f0-b2c5-ade4e28f0ea8'          # NoDepth_1705_pathA_filtered (environment: hand + top)
DATASET_DIR = Path('/app/storage/datasets') / DATASET
SLOTS = {'camera1': 'top', 'camera2': 'hand'}             # as trained: rename_map top -> camera1, hand -> camera2
STUDIO_CLI = '/app/application/backend/.venv/bin/physicalai-studio'


def real_sample(offset=10):
    """Frame pair, state, prompt and the recorded 50 actions, `offset` frames into episode 0 of the path A data."""
    import av
    import pandas as pd
    info = json.loads((DATASET_DIR / 'meta/info.json').read_text())
    fps = info['fps']
    episodes = pd.read_parquet(next((DATASET_DIR / 'meta/episodes').rglob('*.parquet')))
    row = episodes[episodes.episode_index == 0].iloc[0]
    images = {}
    for cam in ('top', 'hand'):
        key = f'observation.images.{cam}'
        video = DATASET_DIR / info['video_path'].format(video_key=key, chunk_index=int(row[f'videos/{key}/chunk_index']),
                                                        file_index=int(row[f'videos/{key}/file_index']))
        target = round(float(row[f'videos/{key}/from_timestamp']) * fps) + offset
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == target:
                    images[cam] = frame.to_ndarray(format='rgb24')
                    break
    data = pd.read_parquet(next((DATASET_DIR / 'data').rglob('*.parquet')))
    ep0 = data[data.episode_index == 0].sort_values('frame_index')
    state = np.asarray(ep0.iloc[offset]['observation.state'], np.float32)
    actions = np.stack(ep0['action'].values[offset:offset + 50]).astype(np.float32)
    return images, state, str(row['tasks'][0]), actions


def lerobot_chunk(src, images, state, prompt, keys, chunk, max_action_dim):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(src))
    cfg.device = 'cpu'
    policy = get_policy_class(cfg.type).from_pretrained(str(src), config=cfg).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(src),
                                         preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    batch = {'observation.state': torch.as_tensor(state), 'task': prompt}
    for slot, cam in keys.items():
        batch[f'observation.images.{slot}'] = torch.as_tensor(images[cam]).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        out = policy.predict_action_chunk(pre(batch), noise=torch.zeros(1, chunk, max_action_dim))
    out = post(out)
    return np.asarray(out.float().cpu()).reshape(-1, out.shape[-1])[:, :6]


def studio_chunk(policy, images, state, prompt):
    from physicalai.data.observation import Observation
    obs = Observation(state=torch.as_tensor(state)[None],
                      images={cam: (torch.as_tensor(im).permute(2, 0, 1).float() / 255.0)[None] for cam, im in images.items()},
                      task=[prompt])
    with torch.inference_mode():
        out = policy.predict_action_chunk(obs)
    return np.asarray(out.float().cpu()).reshape(-1, out.shape[-1])[:, :6]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', type=Path, help='LeRobot SmolVLA folder (config.json, model.safetensors, processors)')
    p.add_argument('name', help='model name in Studio')
    p.add_argument('--register', action='store_true', help='import into Studio (moves the written folder)')
    p.add_argument('--out', type=Path, default=Path('/tmp/studio_import/out'))
    p.add_argument('--tolerance', type=float, default=1.0, help='largest allowed difference to LeRobot (m100 units)')
    a = p.parse_args()
    t0 = time.time()
    cfg = json.loads((a.src / 'config.json').read_text())
    cams = {k.split('.')[-1]: v['shape'] for k, v in cfg['input_features'].items() if k.startswith('observation.images.')}
    if cfg.get('type') != 'smolvla' or set(cams) != set(SLOTS):
        sys.exit(f"refused: type {cfg.get('type')}, cameras {sorted(cams)}; only SmolVLA with {sorted(SLOTS)} "
                 '(top and hand, Studio units) is safe to run from Studio')
    order = sorted(cams)                                      # camera1, camera2 -> slots 0, 1
    reorder = {SLOTS[slot]: i for i, slot in enumerate(order)}

    from physicalai.policies import SmolVLA
    policy = SmolVLA(pretrained_name_or_path=str(a.src), dtype='float32', image_key_reorder_map=reorder,
                     num_cameras=len(order), use_random_input_noise=False).eval()
    print(f'loaded as Studio SmolVLA in {time.time() - t0:.0f} s, camera slots {reorder}', flush=True)

    images, state, prompt, recorded = real_sample()
    studio = studio_chunk(policy, images, state, prompt)
    lerobot = lerobot_chunk(a.src, images, state, prompt, {slot: SLOTS[slot] for slot in order},
                            cfg['chunk_size'], cfg.get('max_action_dim', 32))
    diff = float(np.abs(studio - lerobot).max())
    print(f'"{prompt}": Studio vs LeRobot max diff {diff:.3f}; error to the recorded actions: Studio '
          f'{np.abs(studio - recorded).mean():.2f}, LeRobot {np.abs(lerobot - recorded).mean():.2f} (m100)', flush=True)
    if not diff <= a.tolerance:
        sys.exit(f'refused: the Studio model differs from LeRobot by {diff:.2f} > {a.tolerance} (nothing written)')

    import lightning
    out = a.out / a.name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    hparams = dict(policy.hparams)
    if not hparams.get('dataset_stats'):            # eager pretrained path: the stats live on the policy only
        hparams['dataset_stats'] = getattr(policy, '_dataset_stats', None)
    torch.save({'state_dict': policy.state_dict(), 'hyper_parameters': hparams, 'epoch': 0, 'global_step': 0,
                'pytorch-lightning_version': lightning.__version__}, out / 'model.ckpt')
    reloaded = SmolVLA.load_from_checkpoint(str(out / 'model.ckpt'), map_location='cpu').eval()
    again = float(np.abs(studio_chunk(reloaded, images, state, prompt) - studio).max())
    print(f'model.ckpt reloaded: max diff {again:.4f}', flush=True)
    if again > 1e-3:
        sys.exit('refused: model.ckpt does not reproduce the model')
    backend = next(b for b in policy.get_supported_export_backends() if str(getattr(b, 'value', b)) == 'torch')
    policy.export(out / 'exports' / 'torch', backend=backend)
    (out / 'source.json').write_text(json.dumps({
        'source': str(a.src), 'converted': time.strftime('%Y-%m-%d %H:%M'), 'camera_slots': reorder,
        'check': {'prompt': prompt, 'max_diff_to_lerobot': diff, 'mean_error_to_recorded': float(np.abs(studio - recorded).mean())},
        'train_config': json.loads((a.src / 'train_config.json').read_text()) if (a.src / 'train_config.json').is_file() else None,
    }, indent=1, default=str))
    size = sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e9
    print(f'written {out} ({size:.1f} GB) in {time.time() - t0:.0f} s', flush=True)
    if a.register:
        subprocess.run([STUDIO_CLI, 'models', 'import-dir', '--source-dir', str(out), '--project-id', PROJECT,
                        '--dataset-id', DATASET, '--model-name', a.name, '--move'], check=True)


if __name__ == '__main__':
    main()
