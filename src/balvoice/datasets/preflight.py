"""Verify all frozen training/evaluation inputs before any model reads them."""
import math
from pathlib import Path

from balvoice.datasets.intake import digest_file
from balvoice.text.normalize import normalize_text


def validate_partitions(rows, root, source_sha256, exposed_texts=()):
    root = Path(root).resolve()
    exposed = {normalize_text(text) for text in exposed_texts}
    ownership = {}
    ids = set()
    partitions = set()
    for row in rows:
        if row['id'] in ids:
            raise ValueError('Duplicate frozen record ID')
        ids.add(row['id'])
        partition = row['partition']
        partitions.add(partition)
        if partition not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown frozen partition')
        if row['source_archive_sha256'] != source_sha256:
            raise ValueError('Frozen row source identity differs from experiment')
        if (not row['audio_verified'] or row['sampling_rate'] != 16000
                or not math.isfinite(row['duration_seconds']) or not .25 <= row['duration_seconds'] <= 30):
            raise ValueError('Unverified canonical audio')
        relative = Path(row['audio_path'])
        path = root / relative
        if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Unsafe canonical audio path')
        if not path.is_file() or digest_file(path) != row['canonical_file_sha256']:
            raise ValueError('Canonical audio integrity failure')
        text = normalize_text(row['text_original'])
        if not text:
            raise ValueError('Empty frozen transcription')
        if partition != 'train' and text in exposed:
            raise ValueError('Holdout contains a development-exposed reference')
        keys = [('text', text), ('speaker', row['speaker_id'])]
        keys.extend(('speaker', speaker) for speaker in row.get('linked_speaker_ids', []))
        keys.extend((field, row[field]) for field in ['split_group', 'pcm_sha256', 'original_audio_sha256', 'audio_group'] if row.get(field))
        for key in keys:
            if key in ownership and ownership[key] != partition:
                raise ValueError('Cross-partition speaker/text/audio overlap')
            ownership[key] = partition
    if partitions != {'train', 'validation', 'test'}:
        raise ValueError('All three nonempty frozen partitions are required')
    return {'records': len(rows), 'source_sha256': source_sha256, 'checks': 'canonical bytes, containment, durations, source and speaker/audio/text/development separation'}
