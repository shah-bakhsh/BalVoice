import pytest

from balvoice.asr.state import TrainingState, epoch_order, verify_snapshot


def test_resume_cursor_starts_at_next_batch_without_replaying_examples():
    original = epoch_order(['a', 'b', 'c', 'd', 'e'], epoch=0, seed=42)
    assert original == epoch_order(['e', 'd', 'c', 'b', 'a'], epoch=0, seed=42)
    state = TrainingState(epoch=0, cursor=0, optimizer_updates=0, examples_seen=0)
    state = state.advance(2, 5)
    assert (state.epoch, state.cursor, state.optimizer_updates, state.examples_seen) == (0, 2, 1, 2)
    assert original[state.cursor:] == original[2:]
    state = state.advance(3, 5)
    assert (state.epoch, state.cursor, state.optimizer_updates, state.examples_seen) == (1, 0, 2, 5)


def test_snapshot_hashes_and_config_binding_are_checked_before_resume(tmp_path):
    import hashlib
    import json
    path = tmp_path / 'state.json'
    path.write_text('{}')
    manifest = {'config_sha256': 'owned', 'files': {'state.json': hashlib.sha256(path.read_bytes()).hexdigest()}}
    (tmp_path / 'snapshot.json').write_text(json.dumps(manifest))
    verify_snapshot(tmp_path, 'owned')
    with pytest.raises(ValueError, match='configuration'):
        verify_snapshot(tmp_path, 'other')
    path.write_text('changed')
    with pytest.raises(ValueError, match='integrity'):
        verify_snapshot(tmp_path, 'owned')


def test_snapshot_cannot_reference_a_file_outside_checkpoint(tmp_path):
    import json
    (tmp_path / 'snapshot.json').write_text(json.dumps({'config_sha256': 'owned', 'files': {'../secret': 'bad'}}))
    with pytest.raises(ValueError, match='path'):
        verify_snapshot(tmp_path, 'owned')
