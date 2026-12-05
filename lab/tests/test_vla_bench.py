"""Unit tests for the 3-way VLA benchmark suite (SmolVLA vs NAT VLA vs Evo-1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.common import config
from src.data.generate_bench_dataset import bench_env_overrides, stratified_scene_split
from src.data.quality import Trace
from src.eval.offline_action_error import chunk_errors_deg
from src.eval.vla_bench_eval import extract_bench_metrics, summarize_bench
from src.eval.vla_bench_report import generate_report
from src.training.train_vla_bench import build_command


def test_bench_config_and_tier1_overrides():
    bcfg = config('vla_bench.yaml')
    assert set(bcfg['models']) == {'smolvla', 'nat_vla', 'evo1'}
    assert bcfg['sim']['telemetry'] == 'full_smoothed_force'
    assert bcfg['sim']['cameras'] == ['top', 'wrist']

    t1 = bench_env_overrides(bcfg, mixed_shapes=False)
    assert set(t1['brick']['kinds']) == {'brick_2x2', 'brick_2x4'}
    assert t1['gripper']['model'] == 'rigid'

    t2 = bench_env_overrides(bcfg, mixed_shapes=True, gripper='flex')
    assert 'brick' not in t2
    assert t2['gripper']['model'] == 'flex'


def test_stratified_scene_split_prevents_scene_leakage():
    rows = []
    idx = 0
    for seed in range(100, 110):
        rows.append({'episode_index': idx, 'seed': seed, 'bench_scenario': 'single'})
        idx += 1
    for seed in range(200, 210):
        for slot in range(6):
            rows.append({'episode_index': idx, 'seed': seed, 'bench_scenario': 'counterfactual', 'slot': slot})
            idx += 1
    train, val = stratified_scene_split(rows, 0.1)
    assert train and val
    train_seeds = {(r['bench_scenario'], r['seed']) for r in rows if r['episode_index'] in train}
    val_seeds = {(r['bench_scenario'], r['seed']) for r in rows if r['episode_index'] in val}
    assert train_seeds.isdisjoint(val_seeds)
    # Every scenario with data contributes at least one held-out scene.
    assert {sc for sc, _ in val_seeds} == {'single', 'counterfactual'}


def test_extract_bench_metrics_and_summary():
    n = 20
    tcp = np.zeros((n, 3))
    tcp[:, 0] = np.linspace(0.10, 0.01, n)  # approaches to 10 mm
    tcp[12:, 2] = 0.035  # lifts with brick
    target = np.zeros((n, 3))
    target[12:, 2] = 0.035  # lifted 35 mm
    jaw = np.zeros(n, dtype=int)
    jaw[10:] = 2
    rf = np.zeros(n)
    jtf = np.zeros(n)
    jtf[5] = 9.5  # triggers collision (> 8 N)

    trace = Trace(
        fps=30.0,
        q=np.zeros((n, 6)),
        action=np.zeros((n, 6)),
        tcp=tcp,
        gripper_open=0.85,
        gripper_closed=-0.13,
        target_pos=target,
        jaw_contacts=jaw,
        robot_force=rf,
        jaw_table_force=jtf,
    )
    m = extract_bench_metrics(trace)
    assert np.isclose(m['min_tcp_to_target_mm'], 10.0, atol=1e-4)
    assert m['approached'] is True
    assert m['grasped_and_lifted'] is True
    assert m['collision'] is True
    assert m['wrong_object_grasp'] is False

    rows = [
        {'scenario': 'single', 'seed': 92000, 'slot': None, 'success': True, 'fault': None,
         'time_to_success_s': 4.5, 'latencies_ms': [25.0, 30.0], 'quality_score': 88.0, **m},
        {'scenario': 'counterfactual', 'seed': 92100, 'slot': 0, 'success': True, 'fault': None,
         'time_to_success_s': 5.0, 'latencies_ms': [28.0], 'quality_score': 85.0, **m},
        {'scenario': 'counterfactual', 'seed': 92100, 'slot': 1, 'success': False, 'fault': 'stall',
         'time_to_success_s': None, 'latencies_ms': [35.0], 'quality_score': 40.0, **m},
    ]
    summary = summarize_bench(rows, model_name='smolvla', checkpoint='/tmp/ck', peak_vram_mb=4096.0)
    assert np.isclose(summary['success_rate'], 2 / 3)
    assert summary['pairs_success'] == 0 and summary['pairs_total'] == 1
    assert set(summary['by_scenario']) == {'single', 'counterfactual'}
    assert summary['peak_vram_mb'] == 4096.0


def test_offline_chunk_errors_with_fk():
    pred = np.zeros((8, 6))
    tgt = np.zeros((8, 6))
    pred[:, 0] = np.deg2rad(2.0)
    pred[:, 5] = np.deg2rad(4.0)
    # Toy linear FK: 1 rad on joint 0 = 10 mm in x.
    res = chunk_errors_deg(pred, tgt, fk=lambda q: np.array([q[0] * 0.01, 0.0, 0.0]))
    assert np.isclose(res['mean_deg'], 2.0 / 5.0, atol=1e-6)
    assert np.isclose(res['gripper_deg'], 4.0, atol=1e-6)
    assert np.isclose(res['tcp_mean_mm'], np.deg2rad(2.0) * 10.0, atol=1e-5)


def test_build_command_all_three_models(tmp_path: Path):
    ds = tmp_path / 'dataset'
    (ds / 'meta').mkdir(parents=True)
    (ds / 'meta/info.json').write_text(json.dumps({
        'features': {
            'observation.state': {'dtype': 'float32', 'shape': [25]},
            'action': {'dtype': 'float32', 'shape': [6]},
            'observation.images.top': {'dtype': 'video', 'shape': [3, 256, 256]},
            'observation.images.wrist': {'dtype': 'video', 'shape': [3, 256, 256]},
        }
    }))
    split = tmp_path / 'dataset.val_episodes.json'
    split.write_text(json.dumps({'train': [0, 1, 2, 3], 'val': [4]}))

    smol = build_command('smolvla', ds, tmp_path / 'out_s', split_path=split)
    assert '--policy.path=lerobot/smolvla_base' in smol
    assert '--batch_size=16' in smol
    assert '--dataset.episodes=[0,1,2,3]' in smol

    nat = build_command('nat_vla', ds, tmp_path / 'out_n', split_path=split)
    assert '--policy.type=nat_vla' in nat
    assert '--policy.pretrained_path=ahad-j/nat-vla-450m' in nat
    assert '--policy.chunk_size=32' in nat

    evo1_s1 = build_command('evo1', ds, tmp_path / 'out_e1', split_path=split, stage=1)
    assert '--policy.type=evo1' in evo1_s1
    assert '--policy.freeze_vlm=true' in evo1_s1
    assert '--gradient_accumulation_steps=4' in evo1_s1

    evo1_s2 = build_command('evo1', ds, tmp_path / 'out_e2', split_path=split, stage=2, init_checkpoint=tmp_path / 's1_ck')
    assert '--policy.freeze_vlm=false' in evo1_s2
    assert f'--policy.pretrained_path={tmp_path / "s1_ck"}' in evo1_s2


def test_report_generation(tmp_path: Path):
    for model, sr in [('smolvla', 0.4), ('nat_vla', 0.55), ('evo1', 0.65)]:
        mdir = tmp_path / 'runs' / model
        mdir.mkdir(parents=True)
        (mdir / 'train_meta.json').write_text(json.dumps({
            'model': model,
            'checkpoints': [{'name': 'ckpt_15m', 'gpu_minutes': 15.0, 'step': 800, 'stage': 1}],
        }))
        (mdir / 'eval_ckpt_15m.json').write_text(json.dumps({
            'model': model,
            'success_rate': sr,
            'grasp_lift_rate': sr + 0.1,
            'approach_rate': 0.9,
            'min_tcp_to_target_mean_mm': 18.0,
            'wrong_object_rate': 0.05,
            'collision_rate': 0.05,
            'median_time_to_success_s': 5.2,
            'pairs_success': 3,
            'pairs_total': 6,
            'by_scenario': {'single': {'success_rate': sr}, 'counterfactual': {'success_rate': sr}},
        }))
        (mdir / 'offline_ckpt_15m.json').write_text(json.dumps({'mean_deg': 2.1, 'tcp_mean_mm': 4.8}))
        (mdir / 'inference.json').write_text(json.dumps({'latency_p50_ms': 42.0, 'latency_p95_ms': 51.0, 'peak_vram_mb': 3200.0}))

    out = generate_report(tmp_path, skip_videos=True)
    md = Path(out['report_md']).read_text()
    assert 'smolvla' in md and 'nat_vla' in md and 'evo1' in md
    assert Path(out['learning_curves_png']).is_file()
