"""Pre-training NAT VLA action-tokenizer reconstruction gate on ground-truth SO-101 trajectories.

Verifies whether the NAT neural action tokenizer preserves enough manipulation precision
for SO-101 LEGO/Duplo grasping before spending GPU time training NAT VLA.

Gate defaults (from configs/vla_bench.yaml):
  - Mean FK TCP reconstruction error <= 4.0 mm
  - Mean gripper joint MAE           <= 3.0 deg

    python -m src.eval.nat_tokenizer_check --root BENCH_DATA --model ahad-j/nat-vla-450m \
        --device cuda --output reports/nat_tokenizer_gate.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import JOINTS, config
from src.eval.offline_action_error import chunk_errors_deg, make_so101_fk


def _load_nat_tokenizer(model_id: str, device: str):
    """Load the action tokenizer attached to a NAT VLA checkpoint/policy."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class

    cfg = PreTrainedConfig.from_pretrained(model_id)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(model_id, config=cfg).to(device).eval()

    # Locate the NAT action tokenizer attribute across upstream versions.
    candidates = [
        getattr(policy, 'action_tokenizer', None),
        getattr(getattr(policy, 'model', None), 'action_tokenizer', None),
        getattr(policy, 'nat', None),
        getattr(getattr(policy, 'model', None), 'nat', None),
    ]
    tok = next((c for c in candidates if c is not None), None)
    if tok is None:
        raise RuntimeError(
            f'Could not locate action_tokenizer on {type(policy).__name__} loaded from {model_id}. '
            'Verify that the LeRobot nat_vla extra is installed.'
        )

    def roundtrip(chunk_np: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(chunk_np, dtype=torch.float32, device=device)[None]
        with torch.inference_mode():
            if hasattr(tok, 'encode') and hasattr(tok, 'decode'):
                codes = tok.encode(x)
                recon = tok.decode(codes)
            elif hasattr(tok, 'tokenize') and hasattr(tok, 'detokenize'):
                codes = tok.tokenize(x)
                recon = tok.detokenize(codes)
            else:
                raise RuntimeError(f'Unsupported NAT tokenizer interface on {type(tok).__name__}')
        if isinstance(recon, (tuple, list)):
            recon = recon[0]
        arr = recon.detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        return arr[:, :6]

    return roundtrip


def evaluate_tokenizer(
    root: str | Path,
    model_id: str,
    *,
    repo_id: str = 'local/so101_vla_bench',
    chunk_size: int = 32,
    frames: int = 300,
    device: str = 'cpu',
    seed: int = 0,
    max_tcp_mean_mm: float = 4.0,
    max_gripper_deg: float = 3.0,
    roundtrip_fn=None,
) -> dict:
    """Measure joint MAE and MuJoCo FK TCP reconstruction error over sampled GT chunks."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(
        repo_id,
        root=str(root),
        video_backend='pyav',
        delta_timestamps={'action': [i / 30 for i in range(chunk_size)]},
    )
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=min(frames, len(ds)), replace=False)
    roundtrip = roundtrip_fn or _load_nat_tokenizer(model_id, device)
    fk = make_so101_fk()

    rows = []
    for idx in indices:
        item = ds[int(idx)]
        target = item['action'].numpy()[:chunk_size, :6]
        valid = ~item['action_is_pad'].numpy()[:chunk_size] if 'action_is_pad' in item else None
        recon = roundtrip(target)
        res = chunk_errors_deg(recon, target, valid=valid, fk=fk)
        if res:
            rows.append(res)

    if not rows:
        raise RuntimeError('no valid ground-truth action chunks evaluated')

    mean_deg = float(np.mean([r['mean_deg'] for r in rows]))
    gripper_deg = float(np.mean([r['gripper_deg'] for r in rows]))
    tcp_mean_mm = float(np.mean([r['tcp_mean_mm'] for r in rows]))
    tcp_p95_mm = float(np.percentile([r['tcp_p95_mm'] for r in rows], 95))
    passed = bool(tcp_mean_mm <= max_tcp_mean_mm and gripper_deg <= max_gripper_deg)

    return {
        'model': model_id,
        'chunk_size': chunk_size,
        'frames': len(rows),
        'mean_deg': mean_deg,
        'gripper_deg': gripper_deg,
        'per_joint_deg': {j: float(np.mean([r['per_joint_deg'][j] for r in rows])) for j in JOINTS},
        'tcp_mean_mm': tcp_mean_mm,
        'tcp_p95_mm': tcp_p95_mm,
        'gates': {'max_tcp_mean_mm': max_tcp_mean_mm, 'max_gripper_deg': max_gripper_deg},
        'passed': passed,
    }


def main() -> None:
    bcfg = config('vla_bench.yaml')
    nat_cfg = bcfg['models']['nat_vla']
    gate_cfg = nat_cfg['tokenizer_gate']

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True)
    p.add_argument('--repo-id', default=bcfg['dataset']['repo_id'])
    p.add_argument('--model', default=nat_cfg['pretrained_path'])
    p.add_argument('--chunk-size', type=int, default=nat_cfg['chunk_size'])
    p.add_argument('--frames', type=int, default=gate_cfg['frames'])
    p.add_argument('--max-tcp-mean-mm', type=float, default=gate_cfg['max_tcp_mean_mm'])
    p.add_argument('--max-gripper-deg', type=float, default=gate_cfg['max_gripper_deg'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--output')
    a = p.parse_args()

    report = evaluate_tokenizer(
        a.root,
        a.model,
        repo_id=a.repo_id,
        chunk_size=a.chunk_size,
        frames=a.frames,
        device=a.device,
        max_tcp_mean_mm=a.max_tcp_mean_mm,
        max_gripper_deg=a.max_gripper_deg,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(text)
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
