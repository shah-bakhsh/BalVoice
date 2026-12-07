import csv
import io
import json
import zipfile

import pytest

from balvoice.datasets.intake import audit_archive


def record(identifier='one', path='audio/asr/private-name/one.wav', sentence='آب'):
    return dict(id=identifier,file_name=path,split='asr',sentence=sentence,
                speaker_id='private-name',duration_ms='1000',dialect='southern',format='wav')


def make_archive(path, rows, *, root_rows=None, extra=None):
    def encode(records):
        stream=io.StringIO(newline='')
        writer=csv.DictWriter(stream,fieldnames=list(record()))
        writer.writeheader(); writer.writerows(records)
        return stream.getvalue()
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('corpus/asr/metadata.csv',encode(rows))
        archive.writestr('corpus/metadata.csv',encode(rows if root_rows is None else root_rows))
        archive.writestr('corpus/dataset_info.json',json.dumps({'license':'cc-by-4.0'}))
        archive.writestr('corpus/README.txt','Provider declares approved ASR recordings. TTS: 0.')
        for row in rows:
            if 'missing' not in row['file_name']:
                archive.writestr('corpus/'+row['file_name'],b'fixture bytes; decoding is a later gate')
        if extra: archive.writestr(extra,b'unsafe')
    return path


def test_missing_audio_is_quarantined_without_inventing_a_pair(tmp_path):
    source=make_archive(tmp_path/'source.zip',[record(),record('two','audio/asr/private-name/missing.webm')])
    result=audit_archive(source,tmp_path/'private',tmp_path/'report.json')
    assert result['metadata_records']==2
    assert result['available_audio_records']==1
    assert result['quarantine_by_reason']=={'missing_audio':1}
    assert result['measured_audio_hours'] is None
    assert result['tts_records']==0
    assert 'private-name' not in json.dumps(result)
    assert 'آب' not in json.dumps(result,ensure_ascii=False)
    accepted=[json.loads(line) for line in (tmp_path/'private/accepted.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(accepted)==1 and accepted[0]['original_task']=='asr'
    assert accepted[0]['speaker_id'].startswith('spk_')
    assert accepted[0]['text_original']=='آب'


@pytest.mark.parametrize('unsafe',['../outside','/absolute','C:/outside','folder\\..\\outside'])
def test_unsafe_archive_paths_are_rejected(tmp_path,unsafe):
    source=make_archive(tmp_path/'source.zip',[record()],extra=unsafe)
    with pytest.raises(ValueError,match='archive path'):
        audit_archive(source,tmp_path/'private',tmp_path/'report.json')


def test_duplicate_record_ids_are_rejected(tmp_path):
    source=make_archive(tmp_path/'source.zip',[record(),record(path='audio/asr/private-name/two.wav')])
    with pytest.raises(ValueError,match='Duplicate record ID'):
        audit_archive(source,tmp_path/'private',tmp_path/'report.json')


def test_disagreeing_metadata_copies_are_rejected(tmp_path):
    source=make_archive(tmp_path/'source.zip',[record()],root_rows=[record(sentence='different')])
    with pytest.raises(ValueError,match='metadata copies'):
        audit_archive(source,tmp_path/'private',tmp_path/'report.json')


def test_empty_transcription_is_quarantined(tmp_path):
    source=make_archive(tmp_path/'source.zip',[record(sentence='   ')])
    result=audit_archive(source,tmp_path/'private',tmp_path/'report.json')
    assert result['available_audio_records']==0
    assert result['quarantine_by_reason']=={'empty_transcript':1}


def test_repeated_audit_preserves_pseudonyms_and_source_bytes(tmp_path):
    source=make_archive(tmp_path/'source.zip',[record()])
    before=source.read_bytes()
    first=audit_archive(source,tmp_path/'private',tmp_path/'report.json')
    manifest=(tmp_path/'private/accepted.jsonl').read_bytes()
    second=audit_archive(source,tmp_path/'private',tmp_path/'report.json')
    assert source.read_bytes()==before and first==second
    assert (tmp_path/'private/accepted.jsonl').read_bytes()==manifest
