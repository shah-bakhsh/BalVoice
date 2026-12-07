from collections import Counter
import hashlib

from balvoice.text.normalize import normalize_text


def build_tts_partitions(rows, source_sha256, min_per_voice=100, max_voices=2, seed=42):
    if min_per_voice < 1 or max_voices < 1:
        raise ValueError('Invalid voice selection limits')
    eligible, excluded = [], []
    for source_row in sorted(rows, key=lambda row: row['id']):
        row = dict(source_row)
        if row['source_archive_sha256'] != source_sha256:
            raise ValueError('TTS source differs from scoped permission source')
        reason = None
        if row['partition'] != 'train':
            reason = 'asr_holdout'
        elif row['speaker_group_type'] == 'source_aggregate_candidate':
            reason = 'aggregate_not_individual_voice'
        elif row['tts_consent_status'] != 'user_attested':
            reason = 'synthesis_permission_not_established'
        elif not row['audio_verified']:
            reason = 'unverified_audio'
        elif row['script'] != 'arabic':
            reason = 'outside_current_arabic_tts_profile'
        else:
            quality = row['quality']
            text = normalize_text(row['text_original'])
            if (not 1 <= row['duration_seconds'] <= 15 or not 2 <= len(text) <= 300
                    or quality['quality_flags'] or not .008 <= quality['rms'] <= .5
                    or quality['clipping_fraction'] > .005 or quality['silence_fraction'] > .6):
                reason = 'tts_quality_or_length_screen'
            else:
                row['text_normalized'] = text
        if reason:
            excluded.append({'id': row['id'], 'reason': reason})
        else:
            eligible.append(row)
    counts = Counter(row['speaker_id'] for row in eligible)
    ordered = sorted((speaker for speaker in counts if counts[speaker] >= min_per_voice),
                     key=lambda speaker: (-counts[speaker], speaker))[:max_voices]
    voices = {speaker: f'voice_{index:02d}' for index, speaker in enumerate(ordered, 1)}
    result = []
    for row in eligible:
        if row['speaker_id'] not in voices:
            excluded.append({'id': row['id'], 'reason': 'voice_group_not_selected'})
            continue
        # Assign all occurrences of a prompt, including other voices, together.
        number = int(hashlib.sha256(f'{seed}:{row["text_normalized"]}'.encode()).hexdigest()[:8], 16) / 2 ** 32
        partition = 'train' if number < .8 else 'validation' if number < .9 else 'test'
        row.update(voice_id=voices[row['speaker_id']], tts_partition=partition,
                   alignment_verified=False, speaker_person_identity_verified=False)
        result.append(row)
    for voice in voices.values():
        if {row['tts_partition'] for row in result if row['voice_id'] == voice} != {'train', 'validation', 'test'}:
            raise ValueError('Insufficient prompt diversity for every selected voice partition')
    report = {'source_archive_sha256': source_sha256, 'records': len(result), 'voices': len(voices),
              'partitions': dict(Counter(row['tts_partition'] for row in result)),
              'hours': sum(row['duration_seconds'] for row in result) / 3600,
              'excluded_by_reason': dict(Counter(row['reason'] for row in excluded)),
              'speaker_person_identity_verified': False, 'speaker_consistency_human_checked': False,
              'native_reviewed_records': 0, 'alignment_human_verified': False,
              'synthesis_permission': 'user_attested_for_supplied_source', 'latin_speech_validated': False,
              'protocol': 'Known provider voice-group, unseen normalized prompt; all ASR validation/test excluded. Not unseen-speaker TTS evaluation.'}
    return result, excluded, report
