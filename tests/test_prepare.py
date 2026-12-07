import csv
import io
import json
import wave
import zipfile

import numpy as np

from balvoice.datasets.intake import audit_archive
from balvoice.datasets.prepare import prepare_archive


def make_source(path):
    rows = []
    audio = {}
    for i in range(9):
        name = f'audio/s{i // 3}/{i}.wav'
        rows.append(dict(id=str(i), file_name=name, split='asr', sentence=f'word {i}',
                         speaker_id=f'person {i // 3}', duration_ms='1000', dialect='southern', format='wav'))
        values = np.sin(np.arange(16000) * 2 * np.pi * (200 + i * 31) / 16000) * .2
        if i == 7:
            values[:] = 0
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes((values * 32767).astype('<i2').tobytes())
        audio[name] = buffer.getvalue()
    audio[rows[1]['file_name']] = audio[rows[0]['file_name']]
    rows[1]['sentence'] = rows[0]['sentence']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('corpus/asr/metadata.csv', stream.getvalue())
        for name, data in audio.items():
            archive.writestr('corpus/' + name, data)
    return path


def test_real_decode_dedup_silence_quarantine_and_repeatable_resume(tmp_path):
    source = make_source(tmp_path / 'source.zip')
    private = tmp_path / 'private'
    audit_archive(source, private, tmp_path / 'intake.json')
    output = tmp_path / 'processed'
    report = prepare_archive(source, private, output, workers=2)
    assert report['decoded_records'] == 9
    assert report['retained_records'] == 7
    assert report['quarantine_by_reason']['silent_audio'] == 1
    assert report['quarantine_by_reason']['duplicate_audio_same_text'] == 1
    assert report['measured_decoded_hours'] == 9 / 3600
    manifest = (output / 'manifest.jsonl').read_bytes()
    records = [json.loads(line) for line in manifest.splitlines()]
    assert all(r['audio_verified'] and not r['human_verified'] for r in records)
    assert all(r['sampling_rate'] == 16000 for r in records)
    assert all(r['duration_seconds'] == 1 for r in records)
    audio_paths = [output / r['audio_path'] for r in records]
    times = [p.stat().st_mtime_ns for p in audio_paths]
    second = prepare_archive(source, private, output, workers=2)
    assert second == report
    assert (output / 'manifest.jsonl').read_bytes() == manifest
    assert [p.stat().st_mtime_ns for p in audio_paths] == times
    assert 'person ' not in (output / 'report.json').read_text()


def test_changed_consent_cannot_reuse_stale_policy_receipts(tmp_path):
    import pytest
    source = make_source(tmp_path / 'source.zip')
    private = tmp_path / 'private'
    audit = audit_archive(source, private, tmp_path / 'intake.json')
    output = tmp_path / 'processed'
    prepare_archive(source, private, output, workers=1)
    (private / 'consent_assertion.json').write_text(json.dumps({
        'source_archive_sha256': audit['source_archive_sha256'], 'status': 'user_attested',
        'scope': ['speech_synthesis_training', 'synthetic_voice_publication']}))
    with pytest.raises(ValueError, match='inputs/code changed'):
        prepare_archive(source, private, output, workers=1)
