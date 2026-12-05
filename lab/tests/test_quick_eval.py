import json

from src.eval import quick_eval


def test_subset_keeps_each_case_and_multi(monkeypatch):
    scenes = [(1, 1, 'a'), (2, 1, 'a'), (3, 1, 'b'), (4, 1, 'c'), (5, 1, 'b'), (6, 3, 'x'), (7, 3, 'y')]
    assert quick_eval.subset_scenes(scenes, 1, 1) == [(1, 1, 'a'), (3, 1, 'b'), (4, 1, 'c'), (6, 3, 'x')]


def test_settings_from_root_file_and_skips(tmp_path, monkeypatch):
    monkeypatch.delenv('SO101_EVAL_QUICK', raising=False)
    monkeypatch.setenv('V2_ROOT', str(tmp_path))
    assert quick_eval.settings() == {}
    assert quick_eval.skip_probe('/content/v2_lora/base_ckpt/pretrained_model') is None
    (tmp_path / '.eval_quick').write_text(json.dumps({'skip_base': True, 'skip_full_servo': True, 'pick_n': 5}))
    assert quick_eval.settings()['pick_n'] == 5
    assert quick_eval.skip_probe('/content/v2_lora/base_ckpt/pretrained_model')
    assert quick_eval.skip_probe('/content/v2_lora/train/checkpoints/020800/pretrained_model', servo_full=True)
    assert quick_eval.skip_probe('/content/v2_lora/train/checkpoints/020800/pretrained_model') is None


def test_extend_caps_extra_steps(tmp_path):
    from src.training.extend_run import extend
    (tmp_path / 'training_state').mkdir(); (tmp_path / 'pretrained_model').mkdir()
    (tmp_path / 'training_state/training_step.json').write_text(json.dumps({'step': 20800}))
    (tmp_path / 'pretrained_model/train_config.json').write_text(json.dumps({'steps': 20800, 'policy': {'scheduler_decay_steps': 20800}, 'scheduler': {'num_decay_steps': 20800}}))
    done, old, total = extend(tmp_path, cutoff=10 * 3600, sec_per_step=2.75, accumulation=8, save_freq=100, now=0, max_extra=6600)
    assert (done, old, total) == (20800, 20800, 20800 + 6600 * 8)
    cfg = json.loads((tmp_path / 'pretrained_model/train_config.json').read_text())
    assert cfg['policy']['scheduler_decay_steps'] == cfg['scheduler']['num_decay_steps'] == 73600


def test_skip_sens(tmp_path, monkeypatch):
    monkeypatch.delenv('SO101_EVAL_QUICK', raising=False); monkeypatch.setenv('V2_ROOT', str(tmp_path))
    (tmp_path / '.eval_quick').write_text(json.dumps({'skip_sens': True}))
    assert quick_eval.skip_probe('/x/train/checkpoints/071200/pretrained_model', sens=True)
    assert quick_eval.skip_probe('/x/train/checkpoints/071200/pretrained_model') is None


def test_live_file_overrides_env(tmp_path, monkeypatch):
    monkeypatch.setenv('SO101_EVAL_QUICK', json.dumps({'pick_n': 5})); monkeypatch.setenv('V2_ROOT', str(tmp_path))
    assert quick_eval.settings() == {'pick_n': 5}
    (tmp_path / '.eval_quick').write_text(json.dumps({'pick_n': 3}))
    assert quick_eval.settings() == {'pick_n': 3}
