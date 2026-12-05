"""Held-out offline action error (degrees + optional MuJoCo FK TCP mm) on validation episodes.

Cheap checkpoint gate before simulator rollouts: for sampled frames of held-out scenes
(written by ``train_smolvla --val-fraction`` or ``generate_bench_dataset``), predict an
action chunk and compare its first ``horizon`` actions with the demonstration.

Works across SmolVLA, NAT VLA, Evo-1 and any LeRobot policy checkpoint.

    python -m src.eval.offline_action_error --checkpoint RUN/checkpoints/last/pretrained_model \
        --root DATA --split DATA.val_episodes.json --frames 250 --fk --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import CAMERAS, JOINTS


def make_so101_fk():
    """Return a fast callable ``fk(q6) -> xyz (3,)`` using the nominal SO-101 MJCF."""
    import mujoco as mj
    from src.sim.env import SO101Env

    env = SO101Env(dr_profile='nominal', render=False)
    env.reset(seed=0, options={'task': 2, 'scenario': 'single'})
    model = env.model
    data = mj.MjData(model)
    qidx = env.qidx.copy()
    site = int(env.site)
    q0 = env.data.qpos.copy()
    env.close()

    def fk(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q0
        data.qpos[qidx] = np.asarray(q, dtype=np.float64)[:6]
        mj.mj_forward(model, data)
        return data.site_xpos[site].copy()

    return fk


def chunk_errors_deg(predicted: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None,
                     fk=None) -> dict:
    """Per-joint MAE (deg) and optional FK TCP position error (mm) over valid chunk steps."""
    predicted, target = np.asarray(predicted, float), np.asarray(target, float)
    steps = min(len(predicted), len(target))
    predicted, target = predicted[:steps, :6], target[:steps, :6]
    if valid is not None:
        mask = np.asarray(valid[:steps], bool)
        predicted, target = predicted[mask], target[mask]
    if not len(predicted):
        return {}
    err = np.degrees(np.abs(predicted - target))
    out = {
        'mean_deg': float(err[:, :5].mean()),
        'gripper_deg': float(err[:, 5].mean()),
        'first_step_deg': float(err[0, :5].mean()),
        'per_joint_deg': {j: float(v) for j, v in zip(JOINTS, err.mean(axis=0))},
    }
    if fk is not None:
        tcp_mm = np.array([np.linalg.norm(fk(p) - fk(t)) * 1000.0 for p, t in zip(predicted, target)], dtype=float)
        out['tcp_mean_mm'] = float(tcp_mm.mean())
        out['tcp_p95_mm'] = float(np.percentile(tcp_mm, 95))
        out['tcp_first_step_mm'] = float(tcp_mm[0])
    return out


def _resolve_camera_key(key: str, image_features: dict) -> str | None:
    if key in image_features:
        return key
    short = key.rsplit('.', 1)[-1]
    if short in CAMERAS:
        mapped = f'observation.images.camera{CAMERAS.index(short) + 1}'
        if mapped in image_features:
            return mapped
    return None


def evaluate(checkpoint: str, root: str, episodes: list[int], frames: int = 200, device: str = 'cpu',
             repo_id: str = 'local/so101_multitask', seed: int = 0, *, horizon: int | None = None,
             compute_fk: bool = False) -> dict:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = device
    if (Path(checkpoint) / 'adapter_config.json').is_file():
        from src.control.policy import load_lora_merged

        policy = load_lora_merged(checkpoint, cfg)
    else:
        policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    policy = policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=checkpoint,
        preprocessor_overrides={'device_processor': {'device': device}},
    )
    eval_horizon = int(horizon or cfg.n_action_steps)
    ds = LeRobotDataset(
        repo_id,
        root=root,
        episodes=sorted(episodes),
        video_backend='pyav',
        delta_timestamps={'action': [i / 30 for i in range(eval_horizon)]},
    )
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(frames, len(ds)), replace=False)
    fk = make_so101_fk() if compute_fk else None
    rows = []
    with torch.inference_mode():
        for i in idx:
            item = ds[int(i)]
            state = item['observation.state']
            expected_dim = cfg.input_features['observation.state'].shape[0]
            if state.shape[-1] == 25 and expected_dim in (13, 19):
                state = torch.cat([state[:expected_dim - 7], state[-7:]], dim=-1)
            elif state.shape[-1] > expected_dim:
                state = state[:expected_dim]
            batch = {'observation.state': state, 'task': item['task']}
            for k, v in item.items():
                if not k.startswith('observation.images.'):
                    continue
                target_key = _resolve_camera_key(k, cfg.image_features)
                if target_key is not None:
                    batch[target_key] = v
            actions = post(policy.predict_action_chunk(pre(batch))).float().cpu().numpy()[0]
            rows.append(
                chunk_errors_deg(
                    actions[:eval_horizon],
                    item['action'].numpy(),
                    ~item['action_is_pad'].numpy() if 'action_is_pad' in item else None,
                    fk=fk,
                )
            )
    rows = [r for r in rows if r]
    report = {
        'checkpoint': str(checkpoint),
        'policy_type': cfg.type,
        'frames': len(rows),
        'horizon': eval_horizon,
        'mean_deg': float(np.mean([r['mean_deg'] for r in rows])),
        'first_step_deg': float(np.mean([r['first_step_deg'] for r in rows])),
        'gripper_deg': float(np.mean([r['gripper_deg'] for r in rows])),
        'per_joint_deg': {j: float(np.mean([r['per_joint_deg'][j] for r in rows])) for j in JOINTS},
    }
    if compute_fk and rows and 'tcp_mean_mm' in rows[0]:
        report['tcp_mean_mm'] = float(np.mean([r['tcp_mean_mm'] for r in rows]))
        report['tcp_p95_mm'] = float(np.percentile([r['tcp_p95_mm'] for r in rows], 95))
        report['tcp_first_step_mm'] = float(np.mean([r['tcp_first_step_mm'] for r in rows]))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--split', required=True, help='<output>.val_episodes.json')
    p.add_argument('--frames', type=int, default=200)
    p.add_argument('--horizon', type=int, help='override evaluated chunk horizon')
    p.add_argument('--fk', action='store_true', help='also compute MuJoCo FK TCP position error (mm)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--repo-id', default='local/so101_multitask')
    p.add_argument('--output')
    a = p.parse_args()
    from src.eval.quick_eval import settings
    if settings().get('offline_frames'): a.frames = min(a.frames, int(settings()['offline_frames']))
    episodes = json.loads(Path(a.split).read_text())['val']
    report = evaluate(a.checkpoint, a.root, episodes, a.frames, a.device, a.repo_id,
                      horizon=a.horizon, compute_fk=a.fk)
    text = json.dumps(report, indent=2)
    print(text)
    if a.output:
        Path(a.output).write_text(text)


if __name__ == '__main__':
    main()
