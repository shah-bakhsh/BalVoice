from collections import defaultdict

import pytest

from balvoice.datasets.splits import assign_splits


def rows_for_groups(sizes):
    return [dict(id=f'{g}-{i}', speaker_id=f's{g}', duration_seconds=1,
                 text_original=f'text {g} {i}', pcm_sha256=f'a{g}-{i}')
            for g, size in enumerate(sizes) for i in range(size)]


def assert_disjoint(rows, field):
    values = defaultdict(set)
    for row in rows:
        values[row['partition']].add(row[field])
    assert set(values) == {'train', 'validation', 'test'}
    assert not (values['train'] & values['validation'] or values['train'] & values['test']
                or values['validation'] & values['test'])


def test_skewed_groups_stay_whole_and_repeatable():
    source = rows_for_groups([80, 60, 20, 5, 2, 1])
    first, _ = assign_splits(source, seed=42)
    second, _ = assign_splits(list(reversed(source)), seed=42)
    assert first == second
    assert_disjoint(first, 'speaker_id')
    assert_disjoint(first, 'pcm_sha256')
    assert all('partition' not in row for row in source)


def test_shared_audio_connects_speaker_labels():
    source = rows_for_groups([30, 20, 10, 5, 3])
    source[30]['pcm_sha256'] = source[0]['pcm_sha256']
    first, _ = assign_splits(source)
    groups = {r['speaker_id']: r['partition'] for r in first}
    assert groups['s0'] == groups['s1']
    assert_disjoint(first, 'pcm_sha256')


def test_repeated_holdout_text_is_excluded_from_training():
    source = rows_for_groups([30, 20, 10, 5, 3])
    partitions, _ = assign_splits(source)
    holdout = next(r for r in partitions if r['partition'] == 'test')
    train = next(r for r in source if r['speaker_id'] == 's0')
    train['text_original'] = holdout['text_original']
    result, exclusions = assign_splits(source)
    assert train['id'] not in {r['id'] for r in result}
    assert any(r['id'] == train['id'] and r['reason'] == 'cross_partition_text_overlap'
               for r in exclusions)
    for row in result:
        row['text_key'] = row['text_original']
    assert_disjoint(result, 'text_key')


def test_fewer_than_three_independent_groups_fails():
    with pytest.raises(ValueError, match='three'):
        assign_splits(rows_for_groups([4, 2]))


def test_degenerate_repeated_text_does_not_fake_a_benchmark():
    source = rows_for_groups([10, 4, 2])
    for row in source:
        row['text_original'] = 'same prompt'
    with pytest.raises(ValueError, match='empty'):
        assign_splits(source)


def test_development_exposed_speakers_and_audio_links_cannot_be_holdouts():
    source = rows_for_groups([30, 20, 10, 5, 3])
    source[0]['linked_speaker_ids'] = ['s4']
    result, _ = assign_splits(source, must_train_speakers=['s0', 's2'])
    assert all(row['partition'] == 'train' for row in result if row['speaker_id'] in {'s0', 's2', 's4'})
    assert_disjoint(result, 'speaker_id')


def test_pilot_references_cannot_survive_in_validation_or_test():
    source = rows_for_groups([30, 20, 10, 5, 3])
    preliminary, _ = assign_splits(source)
    exposed = next(row['text_original'] for row in preliminary if row['partition'] == 'test')
    result, exclusions = assign_splits(source, exposed_texts=[exposed])
    assert not any(row['partition'] != 'train' and row['text_normalized'] == exposed for row in result)
    assert any(row['reason'] == 'development_text_exposure' for row in exclusions)
