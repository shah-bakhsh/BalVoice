from dataclasses import asdict
import hashlib
import json

import pytest

from balvoice.asr.state import TrainingState
from balvoice.tts.state import discover_tts_checkpoints


def test_tts_snapshot_requires_model_and_voice_parameters_and_recovers_best(tmp_path):
    for step, loss in [(1, None), (20, 2.), (40, 1.8)]:
        path = tmp_path / f'step_{step:07d}'
        path.mkdir()
        contents = {'state.json': json.dumps(asdict(TrainingState(optimizer_updates=step))),
                    'adapter_model.safetensors': 'test-tensor-fixture',
                    'speaker_vectors.safetensors': 'test-voice-fixture', 'optimizer.pt': 'test-optimizer-fixture'}
        for name, content in contents.items():
            (path / name).write_text(content)
        files = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in contents}
        (path / 'snapshot.json').write_text(json.dumps({'config_sha256': 'owned', 'files': files, 'validation_loss': loss}))
    latest, best = discover_tts_checkpoints(tmp_path, 'owned')
    assert latest.name == 'step_0000040' and best == latest
    (latest / 'speaker_vectors.safetensors').write_text('changed')
    with pytest.raises(ValueError, match='integrity'):
        discover_tts_checkpoints(tmp_path, 'owned')


def test_tts_snapshot_cannot_omit_voices_from_integrity_manifest(tmp_path):
    path = tmp_path / 'step_0000001'
    path.mkdir()
    (path / 'state.json').write_text(json.dumps(asdict(TrainingState(optimizer_updates=1))))
    (path / 'snapshot.json').write_text(json.dumps({'config_sha256': 'owned', 'files': {}}))
    with pytest.raises(ValueError, match='incomplete'):
        discover_tts_checkpoints(tmp_path, 'owned')
