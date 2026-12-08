"""Bind synthesis experiments to the consent-scoped canonical ASR training data."""
import re

from balvoice.text.normalize import normalize_text


def validate_tts_rows(rows, asr_rows, source_sha256):
    asr = {row['id']: row for row in asr_rows if row['partition'] == 'train'}
    seen = set()
    ownership = {}
    voices = {}
    partitions = {}
    for row in rows:
        if row['id'] in seen:
            raise ValueError('Duplicate synthesis record ID')
        seen.add(row['id'])
        original = asr.get(row['id'])
        if original is None or row['partition'] != 'train':
            raise ValueError('Synthesis record is outside frozen ASR training data')
        if row['source_archive_sha256'] != source_sha256 or original['source_archive_sha256'] != source_sha256:
            raise ValueError('Synthesis source identity differs from permission source')
        if row['tts_consent_status'] != 'user_attested' or original['tts_consent_status'] != 'user_attested':
            raise ValueError('Synthesis permission is not established')
        if row['speaker_group_type'] == 'source_aggregate_candidate' or not row['audio_verified']:
            raise ValueError('Unverified or aggregate synthesis voice')
        for field in ['speaker_id', 'canonical_file_sha256', 'pcm_sha256', 'audio_path', 'text_original']:
            if not row.get(field) or row[field] != original.get(field):
                raise ValueError('Synthesis row differs from canonical paired data')
        voice = row['voice_id']
        if not re.fullmatch(r'voice_\d{2}', voice):
            raise ValueError('Expected pseudonymous voice identifiers')
        if voice in voices and voices[voice] != row['speaker_id']:
            raise ValueError('One voice ID maps to multiple provider speaker groups')
        voices[voice] = row['speaker_id']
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
