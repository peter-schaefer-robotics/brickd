"""Weighted frame sampling: heavy frames are drawn more often, sampling stays seeded per epoch."""
import numpy as np


def test_weighted_sampler_follows_weights_and_is_deterministic(tmp_path):
    from src.training import weighted_train
    from lerobot.datasets.sampler import EpisodeAwareSampler
    original = EpisodeAwareSampler._iter_epoch
    w = np.ones(300, np.float32); w[100:200] = 4.0   # episode 1 frames 4x heavier
    np.save(tmp_path / 'w.npy', w)
    try:
        weighted_train.patch(str(tmp_path / 'w.npy'))
        s = EpisodeAwareSampler([0, 100, 200], [100, 200, 300], shuffle=True, seed=3)
        first = list(iter(s)); second = list(iter(s))
        assert len(first) == 300 and first != second                      # new draw each epoch
        share = np.mean([(100 <= i < 200) for i in first + second])
        assert 0.55 < share < 0.80                                         # expected 4/6 = 0.67
        s2 = EpisodeAwareSampler([0, 100, 200], [100, 200, 300], shuffle=True, seed=3)
        assert list(iter(s2)) == first                                     # same seed+epoch -> same order
        sub = EpisodeAwareSampler([0, 100, 200], [100, 200, 300], episode_indices_to_use=[0, 2], shuffle=True, seed=1)
        assert all(not (100 <= i < 200) for i in iter(sub))                # held-out episodes never sampled
    finally:
        EpisodeAwareSampler._iter_epoch = original


def test_train_command_uses_wrapper(tmp_path):
    import json, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'checkpoints' / 'test_data'
    data = next((p for p in sorted(root.glob('*')) if (p / 'meta/info.json').exists()), None)
    if data is None:
        import pytest; pytest.skip('no local test dataset')
    np.save(tmp_path / 'w.npy', np.ones(10, np.float32))
    out = subprocess.run([sys.executable, '-m', 'src.training.train_smolvla', '--root', str(data), '--output', str(tmp_path / 'o'),
                          '--frame-weights', str(tmp_path / 'w.npy'), '--lr', '5e-5', '--dry-run', '--allow-unbalanced'],
                         capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr[-2000:]
    assert 'src.training.weighted_train' in out.stdout and '--policy.optimizer_lr=5e-05' in out.stdout
