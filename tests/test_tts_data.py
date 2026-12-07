import pytest

from balvoice.tts.data import build_tts_partitions


def candidate(i, speaker='s0', partition='train'):
    return dict(id=f'{speaker}-{i}', speaker_id=speaker, partition=partition,
                speaker_group_type='provided_label_unverified', tts_consent_status='user_attested',
                source_archive_sha256='owned', audio_verified=True, duration_seconds=3.,
                text_original=f'بلوچی ءِ {i}', script='arabic', audio_group=f'{speaker}-{i}',
                quality={'quality_flags': [], 'rms': .08, 'clipping_fraction': 0., 'silence_fraction': .2})


def test_tts_uses_only_consent_scoped_clean_training_speaker_groups():
    rows = [candidate(i, speaker) for speaker in ['s0', 's1'] for i in range(200)]
    holdout = candidate(999, 's2', 'test')
    aggregate = candidate(998, 's3')
    aggregate['speaker_group_type'] = 'source_aggregate_candidate'
    no_consent = candidate(997, 's4')
    no_consent['tts_consent_status'] = 'not_established'
    selected, excluded, report = build_tts_partitions(rows + [holdout, aggregate, no_consent], 'owned', min_per_voice=100)
    assert report['voices'] == 2 and report['speaker_person_identity_verified'] is False
    assert all(row['speaker_id'] in {'s0', 's1'} for row in selected)
    assert {row['reason'] for row in excluded} >= {'asr_holdout', 'aggregate_not_individual_voice', 'synthesis_permission_not_established'}
    sets = {name: {row['text_normalized'] for row in selected if row['tts_partition'] == name}
            for name in ['train', 'validation', 'test']}
    assert all(sets.values())
    assert not (sets['train'] & sets['validation'] or sets['train'] & sets['test'] or sets['test'] & sets['validation'])


def test_unpaired_latin_or_changed_source_is_not_a_synthesis_pair():
    with pytest.raises(ValueError, match='source'):
        build_tts_partitions([candidate(0)], 'different', min_per_voice=1)
    row = candidate(1)
    row['script'] = 'latin'
    _, excluded, report = build_tts_partitions([row], 'owned', min_per_voice=100)
    assert excluded[0]['reason'] == 'outside_current_arabic_tts_profile'
    assert report['voices'] == 0 and report['latin_speech_validated'] is False
