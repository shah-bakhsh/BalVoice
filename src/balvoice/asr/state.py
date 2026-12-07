"""Optimizer-boundary state and integrity-checked local checkpoints."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import uuid

from balvoice.datasets.intake import digest_file, write_json


@dataclass(frozen=True)
class TrainingState:
    epoch: int = 0
    cursor: int = 0
    optimizer_updates: int = 0
    examples_seen: int = 0
    best_validation_loss: float | None = None
    bad_validations: int = 0

    def advance(self, examples, epoch_size):
        if examples <= 0 or epoch_size <= 0 or self.cursor + examples > epoch_size:
            raise ValueError('Invalid optimizer-boundary cursor advance')
        cursor = self.cursor + examples
        return replace(self, epoch=self.epoch + (cursor == epoch_size),
                       cursor=0 if cursor == epoch_size else cursor,
                       optimizer_updates=self.optimizer_updates + 1,
                       examples_seen=self.examples_seen + examples)


def epoch_order(ids, epoch, seed):
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate training IDs')
    return sorted(ids, key=lambda value: hashlib.sha256(f'{seed}:{epoch}:{value}'.encode()).hexdigest())


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def verify_snapshot(path, config_sha256):
    path = Path(path).resolve()
    manifest = json.loads((path / 'snapshot.json').read_text())
    if manifest['config_sha256'] != config_sha256:
        raise ValueError('Checkpoint configuration differs from this run')
    for name, expected in manifest['files'].items():
        member = path / name
        if Path(name).is_absolute() or '..' in Path(name).parts or member.is_symlink() or not member.resolve().is_relative_to(path):
            raise ValueError('Unsafe checkpoint path')
        if not member.is_file() or digest_file(member) != expected:
            raise ValueError('Checkpoint integrity check failed')
    return manifest


def discover_checkpoints(directory, config_sha256):
    snapshots = []
    for path in Path(directory).glob('step_*'):
        if not re.fullmatch(r'step_\d{7}', path.name) or not path.is_dir() or path.is_symlink():
            raise ValueError('Unsafe checkpoint path')
        manifest = verify_snapshot(path, config_sha256)
        state = TrainingState(**json.loads((path / 'state.json').read_text()))
        if state.optimizer_updates != int(path.name[5:]):
            raise ValueError('Checkpoint step identity mismatch')
        snapshots.append((state.optimizer_updates, path, manifest.get('validation_loss')))
    if not snapshots:
        return None, None
    latest = max(snapshots, key=lambda item: item[0])[1]
    measured = [item for item in snapshots if item[2] is not None]
    best = min(measured, key=lambda item: (item[2], item[0]))[1] if measured else None
    return latest, best


def save_checkpoint(model, optimizer, state, config_sha256, directory, validation_loss=None):
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'step_{state.optimizer_updates:07d}'
    if target.exists():
        raise ValueError('Existing immutable checkpoint was preserved')
    temporary = directory / ('.snapshot_' + uuid.uuid4().hex)
    temporary.mkdir(mode=0o700)
    model.save_pretrained(temporary, safe_serialization=True)
    write_json(temporary / 'state.json', asdict(state))
    # Only this project's integrity-verified optimizer/RNG file may be reloaded,
    # using torch's restricted weights_only loader. Public weights use safetensors.
    torch.save({'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state()},
               temporary / 'optimizer.pt')
    files = {path.name: digest_file(path) for path in sorted(temporary.iterdir()) if path.is_file()}
    write_json(temporary / 'snapshot.json', {'config_sha256': config_sha256, 'files': files,
                                           'validation_loss': validation_loss})
    temporary.replace(target)
    write_json(directory / 'latest.json', {'checkpoint': target.name, 'optimizer_updates': state.optimizer_updates})
    return target


def restore_optimizer(optimizer, checkpoint, config_sha256):
    import torch
    verify_snapshot(checkpoint, config_sha256)
    state = TrainingState(**json.loads((Path(checkpoint) / 'state.json').read_text()))
    tensors = torch.load(Path(checkpoint) / 'optimizer.pt', map_location='cpu', weights_only=True)
    optimizer.load_state_dict(tensors['optimizer'])
    torch.set_rng_state(tensors['torch_rng'])
    return state
