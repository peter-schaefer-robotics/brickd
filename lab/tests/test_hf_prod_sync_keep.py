"""Frequent resume saves: only KEEP_EVERY multiples + the newest checkpoint survive locally and on HF."""
from pathlib import Path

from src.training import hf_prod_sync as sync


class FakeApi:
    def __init__(self):
        self.files = set()
        self.deleted = []

    def upload_folder(self, folder_path, path_in_repo, repo_id):
        for f in Path(folder_path).rglob('*'):
            if f.is_file(): self.files.add(f'{path_in_repo}/{f.relative_to(folder_path)}')

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id): self.files.add(path_in_repo)
    def list_repo_files(self, repo_id): return sorted(self.files)

    def delete_folder(self, path, repo_id, commit_message):
        self.deleted.append(path); self.files = {f for f in self.files if not f.startswith(path + '/')}


def save(ck: Path, step: int):
    d = ck / f'{step:06d}'
    (d / 'pretrained_model').mkdir(parents=True); (d / 'pretrained_model/model.safetensors').write_text('w')
    (d / 'training_state').mkdir(); (d / 'training_state/optimizer_state.safetensors').write_text('s')
    if (ck / 'last').is_symlink(): (ck / 'last').unlink()
    (ck / 'last').symlink_to(d.name)


def remote_steps(api, kind):
    return sorted({f.split('/')[1] for f in api.files if f.startswith('checkpoints/') and f'/{kind}/' in f})


def test_keep_every_prunes_resume_only_saves(tmp_path, monkeypatch):
    api = FakeApi(); monkeypatch.setattr(sync, 'api', lambda: api); monkeypatch.setattr(sync, 'KEEP_EVERY', 8000)
    ck = tmp_path / 'train/checkpoints'
    for step in range(800, 8800 + 1, 800):   # SAVE_FREQ 100 x 8 accumulation, KEEP_FREQ 1000 x 8
        save(ck, step); sync.push(tmp_path)
        assert remote_steps(api, 'training_state') == [f'{step:06d}']   # resume point always on HF
    local = sorted(p.name for p in ck.iterdir() if p.name.isdigit())
    assert local == ['008000', '008800']
    assert remote_steps(api, 'pretrained_model') == ['008000', '008800']
    assert 'checkpoints/000800' in api.deleted


def test_default_keeps_every_checkpoint(tmp_path, monkeypatch):
    api = FakeApi(); monkeypatch.setattr(sync, 'api', lambda: api); monkeypatch.setattr(sync, 'KEEP_EVERY', 0)
    ck = tmp_path / 'train/checkpoints'
    for step in (1000, 2000, 3000):
        save(ck, step); sync.push(tmp_path)
    assert remote_steps(api, 'pretrained_model') == ['001000', '002000', '003000']
    assert sorted(p.name for p in ck.iterdir() if p.name.isdigit()) == ['001000', '002000', '003000']


def test_hf_keep_every_prunes_only_locally(tmp_path, monkeypatch):
    # SAVE 100 x 8 accumulation, local eval candidates every 1000 updates, HF keeps every 500 updates (switched on live).
    api = FakeApi(); monkeypatch.setattr(sync, 'api', lambda: api); monkeypatch.setattr(sync, 'KEEP_EVERY', 8000)
    ck = tmp_path / 'train/checkpoints'
    save(ck, 800); sync.push(tmp_path)
    (tmp_path / '.hf_keep_every').write_text('4000')
    for step in range(1600, 12800 + 1, 800):
        save(ck, step); sync.push(tmp_path)
        assert remote_steps(api, 'training_state') == [f'{step:06d}']
    assert sorted(p.name for p in ck.iterdir() if p.name.isdigit()) == ['008000', '012800']   # eval candidates unchanged
    assert remote_steps(api, 'pretrained_model') == ['004000', '008000', '012000', '012800']


def test_final_push_uploads_reports_and_eval_logs(tmp_path, monkeypatch):
    api = FakeApi(); monkeypatch.setattr(sync, 'api', lambda: api)
    (tmp_path / 'reports/motion_traces/020800').mkdir(parents=True)
    (tmp_path / 'reports/pick40_base_none.json').write_text('{}')
    (tmp_path / 'reports/motion_traces/020800/92001.json.gz').write_text('x')
    for name in sync.LOGS: (tmp_path / name).write_text('log')
    sync.push(tmp_path, final=True)
    assert {'reports/pick40_base_none.json', 'reports/motion_traces/020800/92001.json.gz', *sync.LOGS} <= api.files


def test_continuation_never_prunes_weights_restored_from_hf(tmp_path, monkeypatch):
    # Run 1 left final 020800 (not a keep multiple) on HF; a continuation must not delete it while pruning.
    api = FakeApi(); monkeypatch.setattr(sync, 'api', lambda: api); monkeypatch.setattr(sync, 'KEEP_EVERY', 8000)
    monkeypatch.setattr(sync, 'HF_KEEP_EVERY', 4000)
    prev = tmp_path / 'prev'; ck0 = prev / 'train/checkpoints'
    save(ck0, 20800)
    (ck0 / '020800/pretrained_model/train_config.json').write_text('{}')
    for name in sync.STATE_FILES: (ck0 / f'020800/training_state/{name}').write_text('s')
    sync.push(prev)
    (prev / 'reports').mkdir(); (prev / 'reports/progress.tsv').write_text('step\n016000\n'); sync.push(prev, final=True)
    monkeypatch.setattr('huggingface_hub.snapshot_download', lambda repo, local_dir, allow_patterns: fake_snapshot(api, prev, local_dir, allow_patterns))
    root = tmp_path / 'next'; root.mkdir()
    assert sync.pull(root) == '020800'
    assert (root / 'reports/progress.tsv').exists()
    ck = root / 'train/checkpoints'
    for step in range(21600, 24000 + 1, 800):
        save(ck, step); sync.push(root)
    assert '020800' in remote_steps(api, 'pretrained_model')
    assert '024000' in remote_steps(api, 'pretrained_model') and '021600' not in remote_steps(api, 'pretrained_model')


def fake_snapshot(api, prev, local_dir, allow_patterns):
    import fnmatch, shutil
    for f in sorted(api.files):
        if any(fnmatch.fnmatch(f, pat) for pat in allow_patterns):
            src = prev / f if (prev / f).exists() else prev / 'train' / f
            dst = Path(local_dir) / f; dst.parent.mkdir(parents=True, exist_ok=True)
            if src.exists(): shutil.copy(src, dst)
            else: dst.write_text('x')


def test_archive_copies_previous_logs_once(tmp_path, monkeypatch):
    api = FakeApi(); monkeypatch.setattr(sync, 'api', lambda: api)
    api.files |= {'prod.log', 'README.md', 'reports/progress.tsv'}
    src = tmp_path / 'f'; src.write_text('x')
    monkeypatch.setattr('huggingface_hub.hf_hub_download', lambda repo, name: str(src))
    sync.archive('run2'); sync.archive('run2')
    assert {'archive/run2/prod.log', 'archive/run2/README.md'} <= api.files
    assert not any(f.startswith('archive/run2/reports') for f in api.files)


def test_pull_reads_source_repo(tmp_path, monkeypatch):
    seen = []
    class A(FakeApi):
        def list_repo_files(self, repo_id): seen.append(repo_id); return []
    monkeypatch.setattr(sync, 'api', lambda: A()); monkeypatch.setenv('SO101_PULL_REPO', 'IntelHack/so101-vla-v2-lora')
    assert sync.pull(tmp_path) is None and seen == ['IntelHack/so101-vla-v2-lora']


def test_final_only_keeps_intermediate_weights_off_hub(tmp_path, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(sync, 'api', lambda: api)
    monkeypatch.setenv('SO101_HF_FINAL_ONLY', '1')
    checkpoints = tmp_path / 'train/checkpoints'
    for step in (800, 1600, 2400):
        save(checkpoints, step)
        sync.push(tmp_path)
        assert not remote_steps(api, 'pretrained_model')
    sync.push(tmp_path, final=True)
    assert remote_steps(api, 'pretrained_model') == ['002400']
    assert remote_steps(api, 'training_state') == ['002400']
    assert (checkpoints / '000800').exists()
