from src.training.hf_prod_sync import STATE_FILES
from src.training.modal_recovery import mirror


def test_volume_commits_complete_checkpoint_and_retains_two(tmp_path):
    run, volume = tmp_path / 'run', tmp_path / 'volume'
    checkpoints = run / 'train/checkpoints'
    reports = run / 'reports'
    reports.mkdir(parents=True)
    (reports / 'trial.json').write_text('{}')
    commits = []
    for step in ('000800', '001600', '002400'):
        ckpt = checkpoints / step
        model, state = ckpt / 'pretrained_model', ckpt / 'training_state'
        model.mkdir(parents=True)
        state.mkdir()
        (model / 'train_config.json').write_text('{}')
        (model / 'adapter_model.safetensors').write_text('w')
        last = checkpoints / 'last'
        last.unlink(missing_ok=True)
        last.symlink_to(step)
        mirror(run, volume, lambda: commits.append('committed'))
        assert not (volume / 'checkpoints' / step).exists()
        for name in STATE_FILES:
            (state / name).write_text('state')
        mirror(run, volume, lambda: commits.append('committed'))
        assert (volume / 'checkpoints' / step / 'training_state/optimizer_state.safetensors').exists()
    assert sorted(p.name for p in (volume / 'checkpoints').iterdir()) == ['001600', '002400']
    assert (volume / 'reports/trial.json').read_text() == '{}'
    assert len(commits) == 5
