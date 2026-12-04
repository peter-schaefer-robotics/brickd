"""Held-out offline action error (degrees) of a LeRobot checkpoint on validation episodes.

Cheap checkpoint gate before simulator rollouts: for sampled frames of held-out scenes
(written by ``train_smolvla --val-fraction``), predict an action chunk and compare its first
``n_action_steps`` actions with the demonstration.

    python -m src.eval.offline_action_error --checkpoint RUN/checkpoints/006000/pretrained_model \
        --root DATA --split RUN.val_episodes.json --frames 200 --device cuda
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.common import CAMERAS, JOINTS


def chunk_errors_deg(predicted: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Per-joint mean absolute error (deg) over valid chunk steps; arrays are (steps, 6) radians."""
    predicted, target = np.asarray(predicted, float), np.asarray(target, float)
    steps = min(len(predicted), len(target))
    err = np.degrees(np.abs(predicted[:steps] - target[:steps]))
    if valid is not None:
        err = err[np.asarray(valid[:steps], bool)]
    if not len(err):
        return {}
    return {'mean_deg': float(err[:, :5].mean()), 'gripper_deg': float(err[:, 5].mean()),
            'first_step_deg': float(err[0, :5].mean()),
            'per_joint_deg': {j: float(v) for j, v in zip(JOINTS, err.mean(axis=0))}}


def evaluate(checkpoint: str, root: str, episodes: list[int], frames: int = 200, device: str = 'cpu',
             repo_id: str = 'local/so101_multitask', seed: int = 0) -> dict:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint); cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
                                         preprocessor_overrides={'device_processor': {'device': device}})
    horizon = int(cfg.n_action_steps)
    ds = LeRobotDataset(repo_id, root=root, episodes=sorted(episodes), video_backend='pyav',
                        delta_timestamps={'action': [i / 30 for i in range(horizon)]})
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(frames, len(ds)), replace=False)
    names = {f'observation.images.{k}': f'observation.images.camera{i + 1}' for i, k in enumerate(CAMERAS)}
    rows = []
    with torch.inference_mode():
        for i in idx:
            item = ds[int(i)]
            batch = {'observation.state': item['observation.state'], 'task': item['task']}
            for k, v in item.items():
                if k in names and names[k] in cfg.image_features:
                    batch[names[k]] = v
            actions = post(policy.predict_action_chunk(pre(batch))).float().cpu().numpy()[0]
            rows.append(chunk_errors_deg(actions[:horizon], item['action'].numpy(),
                                         ~item['action_is_pad'].numpy() if 'action_is_pad' in item else None))
    rows = [r for r in rows if r]
    return {'checkpoint': str(checkpoint), 'frames': len(rows), 'horizon': horizon,
            'mean_deg': float(np.mean([r['mean_deg'] for r in rows])),
            'first_step_deg': float(np.mean([r['first_step_deg'] for r in rows])),
            'gripper_deg': float(np.mean([r['gripper_deg'] for r in rows])),
            'per_joint_deg': {j: float(np.mean([r['per_joint_deg'][j] for r in rows])) for j in JOINTS}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--split', required=True, help='<output>.val_episodes.json from train_smolvla --val-fraction')
    p.add_argument('--frames', type=int, default=200)
    p.add_argument('--device', default='cpu')
    p.add_argument('--repo-id', default='local/so101_multitask')
    p.add_argument('--output')
    a = p.parse_args()
    episodes = json.loads(Path(a.split).read_text())['val']
    report = evaluate(a.checkpoint, a.root, episodes, a.frames, a.device, a.repo_id)
    text = json.dumps(report, indent=2)
    print(text)
    if a.output:
        Path(a.output).write_text(text)


if __name__ == '__main__':
    main()
