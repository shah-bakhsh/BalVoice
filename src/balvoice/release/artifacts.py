"""Export selected trained adapters without optimizer, audio or source identities."""
import json
import math
from pathlib import Path
import re
import shutil

from balvoice.asr.state import config_digest, discover_checkpoints, verify_snapshot
from balvoice.datasets.intake import digest_file, write_json


PROCESSORS = {
    'asr': {'processor_config.json', 'tokenizer_config.json', 'tokenizer.json'},
    'tts': {'processor_config.json', 'tokenizer_config.json', 'added_tokens.json', 'spm_char.model'},
}
COMMON = {'adapter_config.json', 'adapter_model.safetensors', 'evaluation.json', 'training.json'}
DOCUMENTS = {'README.md', 'LICENSE', 'SOURCE_CREDITS.md', 'inference.py', 'requirements.txt', 'verification.json'}


def inventory(kind):
    if kind not in PROCESSORS:
        raise ValueError('Unsupported release kind')
    return COMMON | PROCESSORS[kind] | DOCUMENTS | ({'generation_config.json'} if kind == 'asr' else {'speaker_vectors.safetensors'})


def _safe_file(root, name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in {'.', '..'}:
        raise ValueError('Unsafe release path')
    path = Path(root) / name
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Unsafe release path')
    return path


def _metric_checks(evaluation, kind):
    for partition in ['test', 'validation', 'baseline_test']:
        metrics = evaluation.get(partition, {})
        if metrics.get('coverage') != 1 or not isinstance(metrics.get('records'), int) or metrics['records'] <= 0:
            raise ValueError('Incomplete held-out evaluation coverage')
        for name in (['cer', 'wer'] if kind == 'asr' else ['frame_weighted_loss']):
            value = metrics.get(name)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid measured release metric')
    if evaluation['test']['records'] != evaluation['baseline_test']['records']:
        raise ValueError('Baseline/adapted coverage differs')


def export_release(run, destination, kind):
    inventory(kind)
    run, destination = Path(run).resolve(), Path(destination)
    if destination.exists():
        raise ValueError('Release destination already exists; preserve immutable exports')
    evaluation = json.loads((run / 'evaluation.json').read_text())
    config = json.loads((run / 'run_config.json').read_text())
    if not evaluation.get('training_complete') or evaluation.get('optimizer_updates', 0) <= 0:
        raise ValueError('Training/evaluation must be complete before export')
    if config.get('purpose', 'full_dataset') != 'full_dataset' or evaluation.get('purpose', 'full_dataset') != 'full_dataset':
        raise ValueError('A diagnostic is not a full-data release')
    _metric_checks(evaluation, kind)
    selected = evaluation.get('best_checkpoint', '')
    if not re.fullmatch(r'step_\d{7}', selected):
        raise ValueError('Invalid selected checkpoint')
    checkpoint = run / 'checkpoints' / selected
    if checkpoint.is_symlink():
        raise ValueError('Unsafe selected checkpoint path')
    identity = config_digest(config)
    _, best = discover_checkpoints(run / 'checkpoints', identity)
    if best is None or best.resolve() != checkpoint.resolve():
        raise ValueError('Export must use the validation-selected checkpoint')
    snapshot = verify_snapshot(checkpoint, identity)
    adapter_files = {'adapter_model.safetensors', 'adapter_config.json'}
    adapter_files |= {'generation_config.json'} if kind == 'asr' else {'speaker_vectors.safetensors'}
    if not adapter_files.issubset(snapshot['files']):
        raise ValueError('Required adapter/voice/generation artifact is missing')
    destination.mkdir(parents=True, mode=0o700)
    for name in sorted(adapter_files):
        shutil.copyfile(_safe_file(checkpoint, name), destination / name)
    processor = run / 'processor' if kind == 'asr' else checkpoint
    for name in sorted(PROCESSORS[kind]):
        shutil.copyfile(_safe_file(processor, name), destination / name)
    write_json(destination / 'evaluation.json', evaluation)
    write_json(destination / 'training.json', config)
    release = {'schema_version': 1, 'kind': kind, 'model_config': config[kind],
               'voice_ids': config.get('voice_ids', []), 'mode': config.get('mode'),
               'training_complete': True, 'inference_verified': False, 'public_release_ready': False,
               'checkpoint': selected, 'training_config_sha256': identity,
               'quality_status': 'experimental_asr' if kind == 'asr' else 'private_research_intelligibility_failed',
               'latin_speech_validated': False, 'native_reviewed_records': 0,
               'files': {path.name: digest_file(path) for path in sorted(destination.iterdir())}}
    write_json(destination / 'release.json', release)
    return release


def seal_release(folder, verification=None):
    """Bind reviewed docs/inference evidence before any upload; retain strict inventory."""
    folder = Path(folder)
    release = verify_release(folder, allow_documents=True)
    if verification is not None:
        if verification.get('passed') is not True or verification.get('training_config_sha256') != release['training_config_sha256']:
            raise ValueError('Inference evidence does not bind this trained release')
        write_json(folder / 'verification.json', verification)
        release['inference_verified'] = True
    release['files'] = {path.name: digest_file(path) for path in sorted(folder.iterdir()) if path.name != 'release.json'}
    write_json(folder / 'release.json', release)
    return verify_release(folder)


def verify_release(folder, require_inference=False, allow_documents=False):
    folder = Path(folder).resolve()
    if (folder / 'release.json').is_symlink():
        raise ValueError('Unsafe release manifest path')
    release = json.loads((folder / 'release.json').read_text())
    allowed = inventory(release['kind'])
    files = release.get('files', {})
    for name in files:
        path = _safe_file(folder, name)
        if name not in allowed or not path.is_file() or digest_file(path) != files[name]:
            raise ValueError('Release file integrity check failed')
    required = COMMON | PROCESSORS[release['kind']] | ({'generation_config.json'} if release['kind'] == 'asr' else {'speaker_vectors.safetensors'})
    if not required.issubset(files):
        raise ValueError('Incomplete release inventory')
    expected = set(files) | {'release.json'}
    actual = {path.name for path in folder.iterdir()}
    extras = actual - expected
    if (extras and not (allow_documents and extras.issubset(DOCUMENTS))) or expected - actual:
        raise ValueError('Unexpected release inventory')
    for name in actual - {'release.json'}:
        if not _safe_file(folder, name).is_file():
            raise ValueError('Unsafe release path')
    if require_inference:
        proof = json.loads((folder / 'verification.json').read_text()) if 'verification.json' in files else {}
        if not release.get('inference_verified') or proof.get('passed') is not True or proof.get('training_config_sha256') != release['training_config_sha256']:
            raise ValueError('Release inference has not been verified')
    return release
