import hashlib
import json

import pytest

from balvoice.release.artifacts import export_release, verify_release


def make_run(tmp_path):
    run = tmp_path / 'run'
    checkpoint = run / 'checkpoints/step_0000002'
    checkpoint.mkdir(parents=True)
    config = {'asr': {'base_model': 'openai/whisper-small', 'revision': 'a' * 40,
                     'language': 'ur', 'device': 'cpu', 'max_new_tokens': 440, 'cpu_threads': 4},
              'epochs': 2, 'lora_rank': 16}
    (run / 'run_config.json').write_text(json.dumps(config))
    for name, value in {'adapter_model.safetensors': b'trained-test-fixture',
                        'adapter_config.json': b'{}', 'optimizer.pt': b'private',
                        'generation_config.json': b'{}'}.items():
        (checkpoint / name).write_bytes(value)
    (checkpoint / 'state.json').write_text(json.dumps({'optimizer_updates': 2, 'epoch': 2, 'cursor': 0}))
    from balvoice.asr.state import config_digest
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoint.iterdir()}
    (checkpoint / 'snapshot.json').write_text(json.dumps({'files': files, 'config_sha256': config_digest(config), 'validation_loss': 1.}))
    processor = run / 'processor'
    processor.mkdir()
    for name in ['processor_config.json', 'tokenizer_config.json', 'tokenizer.json']:
        (processor / name).write_text('{}')
    (processor / 'private.txt').write_text('source identity')
    metrics = {'records': 3, 'coverage': 1., 'cer': .3, 'wer': .6}
    evaluation = {'training_complete': True, 'optimizer_updates': 2, 'examples_seen': 8,
                  'eligible_training_records': 4, 'best_checkpoint': checkpoint.name,
                  'test': metrics, 'validation': metrics, 'baseline_test': dict(metrics, cer=.5, wer=.8)}
    (run / 'evaluation.json').write_text(json.dumps(evaluation))
    return run


def test_export_is_allowlisted_immutable_and_requires_inference_before_publication(tmp_path):
    run = make_run(tmp_path)
    destination = tmp_path / 'release'
    result = export_release(run, destination, 'asr')
    assert result['training_complete'] and not result['inference_verified']
    assert not (destination / 'optimizer.pt').exists()
    assert not (destination / 'private.txt').exists()
    assert not (destination / 'state.json').exists()
    assert verify_release(destination)['kind'] == 'asr'
    with pytest.raises(ValueError, match='inference'):
        verify_release(destination, require_inference=True)
    with pytest.raises(ValueError, match='exists'):
        export_release(run, destination, 'asr')
    (destination / 'adapter_model.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError, match='integrity'):
        verify_release(destination)


def test_export_rejects_incomplete_training_and_diagnostic_runs(tmp_path):
    run = make_run(tmp_path)
    evaluation = json.loads((run / 'evaluation.json').read_text())
    evaluation['training_complete'] = False
    (run / 'evaluation.json').write_text(json.dumps(evaluation))
    with pytest.raises(ValueError, match='complete'):
        export_release(run, tmp_path / 'release', 'asr')
    evaluation['training_complete'] = True
    (run / 'evaluation.json').write_text(json.dumps(evaluation))
    config = json.loads((run / 'run_config.json').read_text())
    config['purpose'] = 'six_real_pairs_not_full_training'
    (run / 'run_config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='diagnostic'):
        export_release(run, tmp_path / 'release', 'asr')


def test_verifier_rejects_extra_private_files_and_traversal(tmp_path):
    run = make_run(tmp_path)
    destination = tmp_path / 'release'
    export_release(run, destination, 'asr')
    (destination / 'private.wav').write_bytes(b'private')
    with pytest.raises(ValueError, match='inventory'):
        verify_release(destination)
    (destination / 'private.wav').unlink()
    manifest = json.loads((destination / 'release.json').read_text())
    manifest['files']['../outside'] = 'a' * 64
    (destination / 'release.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='path'):
        verify_release(destination)
