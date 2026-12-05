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


def _load_nat_tokenizer(model_id: str, device: str, action_min: np.ndarray, action_max: np.ndarray):
    """Load the NAT neural action tokenizer with exact MIN_MAX [-1, 1] normalization."""
    import torch
    from safetensors.torch import load_file
    from lerobot.policies.nat_vla.configuration_nat_vla import NATVLAConfig, downloaded
    from lerobot.policies.nat_vla.nat_tokenizer import NATTokenizer

    cfg = NATVLAConfig()
    tok_id = model_id if 'tokenizer' in model_id else cfg.action_tokenizer
    tok_rev = None if 'tokenizer' in model_id else cfg.action_tokenizer_revision
    folder = downloaded(tok_id, ['config.json', 'model.safetensors'], tok_rev)
    tok_cfg = json.loads((folder / 'config.json').read_text())
    tok = NATTokenizer(tok_cfg).float().requires_grad_(False)
    tok.load_state_dict(load_file(folder / 'model.safetensors'))
    tok = tok.to(device).eval()

    lo = np.asarray(action_min, dtype=np.float32)[:6]
    hi = np.asarray(action_max, dtype=np.float32)[:6]
    span = np.maximum(hi - lo, 1e-6)

    def roundtrip(chunk_np: np.ndarray) -> np.ndarray:
        norm = 2.0 * (np.asarray(chunk_np, dtype=np.float32)[:, :6] - lo) / span - 1.0
        x = torch.as_tensor(norm, dtype=torch.float32, device=device)[None]
        with torch.inference_mode():
            codes = tok.encode(x)
            try:
                recon = tok.decode(codes, action_dim=6)
            except TypeError:
                recon = tok.decode(codes)
        if isinstance(recon, (tuple, list)):
            recon = recon[0]
        arr = recon.detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        return (arr[:, :6] + 1.0) * 0.5 * span + lo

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
    stats = ds.meta.stats['action']
    roundtrip = roundtrip_fn or _load_nat_tokenizer(model_id, device, stats['min'], stats['max'])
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
