"""Atomic TTS checkpoints include learned voice vectors and optimizer/RNG state."""
from dataclasses import asdict
import json
from pathlib import Path
import uuid

from balvoice.asr.state import TrainingState, discover_checkpoints, verify_snapshot
from balvoice.datasets.intake import digest_file, write_json
from balvoice.tts.model import save_tts_adapter


def discover_tts_checkpoints(directory, config_sha256):
    required = {'state.json', 'adapter_model.safetensors', 'speaker_vectors.safetensors', 'optimizer.pt'}
    for path in Path(directory).glob('step_*'):
        manifest = json.loads((path / 'snapshot.json').read_text())
        if not required.issubset(manifest['files']):
            raise ValueError('TTS checkpoint is incomplete; voice/model/optimizer state is required')
    return discover_checkpoints(directory, config_sha256)


def save_tts_checkpoint(model, processor, speaker_vectors, optimizer, state,
                        config_sha256, directory, validation_loss=None):
    import torch
    from safetensors.torch import save_file
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'step_{state.optimizer_updates:07d}'
    if target.exists():
        raise ValueError('Existing immutable TTS checkpoint was preserved')
    temporary = directory / ('.snapshot_' + uuid.uuid4().hex)
    temporary.mkdir(mode=0o700)
    save_tts_adapter(model, temporary)
    processor.save_pretrained(temporary)
    save_file({'speaker_vectors': speaker_vectors.detach().cpu().contiguous()},
              temporary / 'speaker_vectors.safetensors')
    write_json(temporary / 'state.json', asdict(state))
    torch.save({'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state()}, temporary / 'optimizer.pt')
    files = {path.name: digest_file(path) for path in sorted(temporary.iterdir()) if path.is_file()}
    write_json(temporary / 'snapshot.json', {'config_sha256': config_sha256,
                                           'files': files, 'validation_loss': validation_loss})
    temporary.replace(target)
    write_json(directory / 'latest.json', {'checkpoint': target.name, 'optimizer_updates': state.optimizer_updates})
    return target


def restore_tts_optimizer(optimizer, speaker_vectors, checkpoint, config_sha256):
    import torch
    from safetensors.torch import load_file
    checkpoint = Path(checkpoint)
    verify_snapshot(checkpoint, config_sha256)
    vectors = load_file(checkpoint / 'speaker_vectors.safetensors')['speaker_vectors']
    if vectors.shape != speaker_vectors.shape:
        raise ValueError('Checkpoint voice inventory differs from this run')
    with torch.no_grad():
        speaker_vectors.copy_(vectors)
    saved = torch.load(checkpoint / 'optimizer.pt', weights_only=True, map_location='cpu')
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    return TrainingState(**json.loads((checkpoint / 'state.json').read_text()))
