import hashlib
import pytest

from balvoice.datasets.preflight import validate_partitions


def fixture(tmp_path):
    rows = []
    for index, partition in enumerate(['train', 'validation', 'test']):
        data = f'canonical-{index}'.encode()
        (tmp_path / f'{index}.wav').write_bytes(data)
        rows.append(dict(id=str(index), partition=partition, speaker_id=str(index),
                         audio_path=f'{index}.wav', canonical_file_sha256=hashlib.sha256(data).hexdigest(),
                         pcm_sha256=f'pcm-{index}', original_audio_sha256=f'original-{index}',
                         text_original=f'words {index}', source_archive_sha256='source', audio_verified=True,
                         sampling_rate=16000, duration_seconds=1.))
    return rows


def test_preflight_checks_all_audio_bytes_and_split_keys(tmp_path):
    rows = fixture(tmp_path)
    assert validate_partitions(rows, tmp_path, 'source')['records'] == 3
    rows[1]['text_original'] = rows[0]['text_original']
    with pytest.raises(ValueError, match='overlap'):
        validate_partitions(rows, tmp_path, 'source')


def test_preflight_rejects_corrupt_or_escaped_evaluation_audio(tmp_path):
    rows = fixture(tmp_path)
    (tmp_path / '2.wav').write_bytes(b'changed')
    with pytest.raises(ValueError, match='integrity'):
        validate_partitions(rows, tmp_path, 'source')
    rows[2]['audio_path'] = '../outside.wav'
    with pytest.raises(ValueError, match='path'):
        validate_partitions(rows, tmp_path, 'source')


def test_preflight_binds_source_and_development_references(tmp_path):
    rows = fixture(tmp_path)
    with pytest.raises(ValueError, match='source'):
        validate_partitions(rows, tmp_path, 'other-source')
    with pytest.raises(ValueError, match='development'):
        validate_partitions(rows, tmp_path, 'source', exposed_texts=['words 2'])
