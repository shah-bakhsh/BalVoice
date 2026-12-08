import copy

import pytest

from balvoice.tts.preflight import validate_tts_rows


def records():
    asr, tts = [], []
    for index, partition in enumerate(['train', 'validation', 'test']):
        row = dict(id=f'bal_{index:024x}', partition='train', speaker_id='s0', source_archive_sha256='owned',
                   tts_consent_status='user_attested', speaker_group_type='provided_label_unverified',
                   audio_verified=True, audio_path=f'audio/{index}.wav', canonical_file_sha256=f'file-{index}',
                   pcm_sha256=f'pcm-{index}', text_original=f'بلوچی {index}', script='arabic', duration_seconds=3.,
                   quality={'quality_flags': [], 'rms': .08, 'clipping_fraction': 0., 'silence_fraction': .2})
        asr.append(row)
        tts.append(dict(row, tts_partition=partition, voice_id='voice_01'))
    asr.append(dict(asr[0], id='bal_ffffffffffffffffffffffff', partition='test', audio_path='audio/heldout.wav'))
    return asr, tts


def test_tts_manifest_is_bound_to_original_training_audio_and_permission():
    asr, tts = records()
    assert validate_tts_rows(tts, asr, 'owned')['voices'] == 1
    changed = copy.deepcopy(tts)
    changed[1]['canonical_file_sha256'] = 'other-audio'
    with pytest.raises(ValueError, match='canonical'):
        validate_tts_rows(changed, asr, 'owned')
    changed = copy.deepcopy(tts)
    changed[1]['tts_consent_status'] = 'not_established'
    with pytest.raises(ValueError, match='permission'):
        validate_tts_rows(changed, asr, 'owned')


def test_tts_holdout_prompts_do_not_leak_into_training_and_asr_holdouts_stay_out():
    asr, tts = records()
    changed = copy.deepcopy(tts)
    asr[1]['text_original'] = asr[0]['text_original']
    changed[1]['text_original'] = asr[0]['text_original']
    with pytest.raises(ValueError, match='overlap'):
        validate_tts_rows(changed, asr, 'owned')
    asr, tts = records()
    tts[1]['id'] = 'bal_ffffffffffffffffffffffff'
    with pytest.raises(ValueError, match='ASR'):
        validate_tts_rows(tts, asr, 'owned')


def test_a_modified_copy_cannot_upgrade_an_excluded_canonical_speaker_or_script():
    asr, tts = records()
    asr[0]['speaker_group_type'] = 'source_aggregate_candidate'
    with pytest.raises(ValueError, match='canonical|Canonical'):
        validate_tts_rows(tts, asr, 'owned')
    asr, tts = records()
    asr[0]['script'] = 'latin'
    with pytest.raises(ValueError, match='canonical|Canonical'):
        validate_tts_rows(tts, asr, 'owned')


def test_one_provider_group_cannot_be_rebranded_as_two_voices():
    asr, tts = records()
    for index, original in enumerate(list(asr[:3]), 3):
        row = dict(original, id=f'bal_{index:024x}', audio_path=f'audio/{index}.wav',
                   canonical_file_sha256=f'file-{index}', pcm_sha256=f'pcm-{index}', text_original=f'بلوچی {index}')
        asr.append(row)
        tts.append(dict(row, tts_partition=['train', 'validation', 'test'][index - 3], voice_id='voice_02'))
    with pytest.raises(ValueError, match='multiple voice'):
        validate_tts_rows(tts, asr, 'owned')


def test_warmstart_cannot_reuse_other_splits_or_an_unrelated_base():
    from balvoice.tts.preflight import validate_warmstart_parent
    config = {'base_model': 'base', 'revision': 'fixed'}
    parent = dict(mode='multi', purpose='full_dataset', initialization=None, source_archive_sha256='owned',
                  asr_manifest_sha256='asr', tts_manifest_sha256='tts', tts=config, voice_ids=['voice_01', 'voice_02'])
    validate_warmstart_parent(parent, source='owned', asr_manifest='asr', tts_manifest='tts',
                             tts_config=config, all_voice_ids=['voice_01', 'voice_02'], purpose='full_dataset')
    for field, value in [('tts_manifest_sha256', 'different'), ('source_archive_sha256', 'other'),
                         ('mode', 'single'), ('initialization', {'unrelated': True}),
                         ('tts', {'base_model': 'other'}), ('voice_ids', ['voice_01', 'voice_01'])]:
        with pytest.raises(ValueError, match='warm-start'):
            validate_warmstart_parent(dict(parent, **{field: value}), source='owned', asr_manifest='asr',
                tts_manifest='tts', tts_config=config, all_voice_ids=['voice_01', 'voice_02'], purpose='full_dataset')


def test_synthesis_output_accepts_only_canonical_ids(tmp_path):
    from balvoice.tts.preflight import synthesis_path
    assert synthesis_path(tmp_path, 'bal_000000000000000000000000').parent == tmp_path
    for identifier in ['../outside', '/outside', 'C:/outside', 'not-canonical']:
        with pytest.raises(ValueError, match='identifier'):
            synthesis_path(tmp_path, identifier)
