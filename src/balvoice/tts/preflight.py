"""Bind synthesis experiments to the consent-scoped canonical ASR training data."""
import re
from pathlib import Path

from balvoice.text.normalize import normalize_text
from balvoice.tts.data import tts_exclusion_reason


def validate_tts_rows(rows, asr_rows, source_sha256):
    asr = {row['id']: row for row in asr_rows if row['partition'] == 'train'}
    seen = set()
    ownership = {}
    voices = {}
    provider_voices = {}
    partitions = {}
    for row in rows:
        if row['id'] in seen:
            raise ValueError('Duplicate synthesis record ID')
        seen.add(row['id'])
        if not re.fullmatch(r'bal_[a-f0-9]{24}', row['id']):
            raise ValueError('Invalid canonical synthesis identifier')
        original = asr.get(row['id'])
        if original is None or row['partition'] != 'train':
            raise ValueError('Synthesis record is outside frozen ASR training data')
        if row['source_archive_sha256'] != source_sha256 or original['source_archive_sha256'] != source_sha256:
            raise ValueError('Synthesis source identity differs from permission source')
        if row['tts_consent_status'] != 'user_attested' or original['tts_consent_status'] != 'user_attested':
            raise ValueError('Synthesis permission is not established')
        if tts_exclusion_reason(original) is not None or tts_exclusion_reason(row) is not None:
            raise ValueError('Canonical synthesis eligibility rejected this row')
        for field in ['speaker_id', 'canonical_file_sha256', 'pcm_sha256', 'audio_path', 'text_original',
                      'speaker_group_type', 'script', 'duration_seconds', 'quality']:
            if not row.get(field) or row[field] != original.get(field):
                raise ValueError('Synthesis row differs from canonical paired data')
        voice = row['voice_id']
        if not re.fullmatch(r'voice_\d{2}', voice):
            raise ValueError('Expected pseudonymous voice identifiers')
        if voice in voices and voices[voice] != row['speaker_id']:
            raise ValueError('One voice ID maps to multiple provider speaker groups')
        voices[voice] = row['speaker_id']
        if row['speaker_id'] in provider_voices and provider_voices[row['speaker_id']] != voice:
            raise ValueError('One provider group cannot have multiple voice IDs')
        provider_voices[row['speaker_id']] = voice
        partition = row['tts_partition']
        if partition not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown synthesis partition')
        partitions.setdefault(voice, set()).add(partition)
        for field, value in [('text', normalize_text(row['text_original'])), ('audio', row['pcm_sha256'])]:
            key = (field, value)
            if key in ownership and ownership[key] != partition:
                raise ValueError('Cross-partition synthesis text/audio overlap')
            ownership[key] = partition
    if not rows or any(value != {'train', 'validation', 'test'} for value in partitions.values()):
        raise ValueError('Every selected voice needs nonempty train/validation/test partitions')
    return {'records': len(rows), 'voices': len(voices), 'source_sha256': source_sha256,
            'checks': 'canonical paired records, source/permission, ASR holdouts, voice groups and prompt/audio separation'}


def validate_warmstart_parent(parent, *, source, asr_manifest, tts_manifest, tts_config, all_voice_ids, purpose):
    expected = {'mode': 'multi', 'purpose': purpose, 'initialization': None,
                'source_archive_sha256': source, 'asr_manifest_sha256': asr_manifest,
                'tts_manifest_sha256': tts_manifest, 'tts': tts_config, 'voice_ids': all_voice_ids}
    if any(parent.get(key) != value for key, value in expected.items()) or len(set(all_voice_ids)) != len(all_voice_ids):
        raise ValueError('Incompatible warm-start source, splits, base model, voice mapping or parent lineage')


def synthesis_path(root, identifier):
    if not re.fullmatch(r'bal_[a-f0-9]{24}', identifier):
        raise ValueError('Invalid canonical synthesis identifier')
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Unsafe synthesis directory')
    path = root / (identifier + '.wav')
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Unsafe synthesis output path')
    return path
