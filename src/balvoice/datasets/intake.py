"""Inspect the supplied archive without executing or changing source contents."""
from collections import Counter
import csv
import hashlib
import hmac
import io
import json
import math
import ntpath
import os
from pathlib import Path,PurePosixPath
import stat
import zipfile

AUDIO_EXTENSIONS={'.wav','.webm','.mp3','.flac','.ogg','.m4a','.mp4','.opus'}
FIELDS={'id','file_name','split','sentence','speaker_id','duration_ms','dialect','format'}


def digest_file(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):result.update(block)
    return result.hexdigest()


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    temporary.replace(path)


def write_rows(path,rows):
    temporary=path.with_suffix('.tmp')
    with temporary.open('w',encoding='utf8',newline='\n') as handle:
        for row in rows:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    temporary.replace(path)


def safe_member(name):
    normalized=name.replace('\\','/')
    path=PurePosixPath(normalized)
    if not normalized or path.is_absolute() or '..' in path.parts or ntpath.splitdrive(normalized)[0]:
        raise ValueError('Unsafe archive path')
    return normalized


def _read_csv(archive,name):
    reader=csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'),newline=''))
    if not FIELDS.issubset(reader.fieldnames or []):raise ValueError('Required metadata columns are missing')
    return list(reader)


def _declared_duration(row):
    try:value=float(row.get('duration_ms') or '')/1000
    except (ValueError,TypeError):return None
    return value if math.isfinite(value) and value>0 else None


def audit_archive(path,private_output,report_path):
    path=Path(path); private=Path(private_output)
    private.mkdir(parents=True,exist_ok=True)
    key_path=private/'speaker_key.hex'
    if not key_path.exists():
        descriptor=os.open(key_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(descriptor,'w') as handle:handle.write(os.urandom(32).hex())
    key=bytes.fromhex(key_path.read_text())
    if len(key)!=32:raise ValueError('Invalid private pseudonym key')
    archive_sha=digest_file(path)
    accepted=[]; quarantine=[]; identities={}; seen_ids=set(); seen_paths=set()
    speaker_counts=Counter(); dialect_counts=Counter(); available_dialects=Counter()
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist(); names=[item.filename for item in infos]
        if len(set(names))!=len(names):raise ValueError('Duplicate archive member paths')
        for item in infos:
            safe_member(item.filename)
            if stat.S_IFMT(item.external_attr>>16)==stat.S_IFLNK:raise ValueError('Symlink archive path')
        bad=archive.testzip()
        if bad is not None:raise ValueError('Archive CRC integrity failure')
        members=set(names)
        candidates=[name for name in names if name.endswith('/asr/metadata.csv')]
        if len(candidates)!=1:raise ValueError('Expected one ASR metadata file')
        metadata_path=candidates[0]
        prefix=metadata_path[:-len('asr/metadata.csv')]
        rows=_read_csv(archive,metadata_path)
        if prefix+'metadata.csv' in members:
            combined=_read_csv(archive,prefix+'metadata.csv')
            if [row for row in combined if row['split']=='asr']!=rows:
                raise ValueError('ASR and combined metadata copies disagree')
        tts=[]
        if prefix+'tts/metadata.csv' in members:tts=_read_csv(archive,prefix+'tts/metadata.csv')
        info=json.loads(archive.read(prefix+'dataset_info.json')) if prefix+'dataset_info.json' in members else {}
        license_name=str(info.get('license','unspecified')).lower()
        readme=archive.read(prefix+'README.txt').decode('utf8',errors='replace') if prefix+'README.txt' in members else ''
        evidence=private/'source_evidence'; evidence.mkdir(exist_ok=True)
        for name in ['dataset_info.json','README.txt','asr/metadata.csv','asr/metadata.jsonl','tts/metadata.csv','tts/metadata.jsonl']:
            if prefix+name in members:(evidence/name.replace('/','__')).write_bytes(archive.read(prefix+name))
        physical_audio={name for name in members if not name.endswith('/') and PurePosixPath(name).suffix.lower() in AUDIO_EXTENSIONS}
        referenced=set()
        for row in rows:
            source_id=str(row['id'])
            if source_id in seen_ids:raise ValueError('Duplicate record ID')
            seen_ids.add(source_id)
            relative=safe_member(row['file_name'])
            if relative in seen_paths:raise ValueError('Duplicate metadata audio path')
            seen_paths.add(relative)
            if not relative.startswith('audio/'):raise ValueError('Metadata audio path outside expected archive audio folder')
            member=prefix+relative; referenced.add(member)
            raw_speaker=row.get('speaker_id') or '<unknown>'
            speaker='spk_'+hmac.new(key,(archive_sha+'\0'+raw_speaker).encode(),hashlib.sha256).hexdigest()[:16]
            identifier='bal_'+hmac.new(key,(archive_sha+'\0'+source_id).encode(),hashlib.sha256).hexdigest()[:24]
            identities[speaker]=raw_speaker
            raw_dialect=row.get('dialect') or 'unknown'
            dialect=raw_dialect.lower() if raw_dialect.lower() in {'southern','western','eastern'} else 'unknown'
            dialect_counts[raw_dialect]+=1
            reason=None
            if member not in members:reason='missing_audio'
            elif not str(row['sentence']).strip():reason='empty_transcript'
            elif row['split']!='asr':reason='unexpected_task'
            elif PurePosixPath(member).suffix.lower() not in AUDIO_EXTENSIONS:reason='unsupported_container'
            record={'id':identifier,'source_record_id':source_id,'audio_member':member,'original_task':row['split'],
                'text_original':row['sentence'],'speaker_id':speaker,'language':'bal','dialect':dialect,
                'dialect_original':raw_dialect,'dialect_confidence':'provider_declared_unverified',
                'declared_duration_seconds':_declared_duration(row),'source_id':'balochi_academy_speech_v1',
                'source_archive_sha256':archive_sha,'license':license_name,'recording_type':'unspecified',
                'transcription_method':'provider_transcription','human_verified':False,
                'provider_human_verification_claimed':'human-verified' in readme.lower(),
                'speaker_identity_verified':False,'audio_verified':False,'redistribution_allowed':False,
                'consent_status':'provider_asr_approval_declared','tts_consent_status':'requires_project_consent_registry'}
            if reason:quarantine.append({'id':identifier,'reason':reason,'source_record_id':source_id})
            else:
                accepted.append(record);speaker_counts[speaker]+=1;available_dialects[dialect]+=1
        report={'source_archive_sha256':archive_sha,'archive_bytes':path.stat().st_size,
            'archive_crc':'PASS','metadata_records':len(rows),'physical_audio_files':len(physical_audio),
            'available_audio_records':len(accepted),'quarantined_records':len(quarantine),
            'quarantine_by_reason':dict(Counter(row['reason'] for row in quarantine)),
            'unreferenced_audio_files':len(physical_audio-referenced),'tts_records':len(tts),
            'provided_speaker_labels':len(identities),'available_speaker_label_counts':dict(speaker_counts),
            'speaker_person_identity_verified':False,'dialect_original_counts':dict(dialect_counts),
            'available_dialect_counts':dict(available_dialects),
            'declared_audio_hours':sum(_declared_duration(row) or 0 for row in rows)/3600,
            'available_declared_audio_hours':sum(row['declared_duration_seconds'] or 0 for row in accepted)/3600,
            'measured_audio_hours':None,'license':license_name,'license_evidence':'source archive dataset_info.json',
            'license_independently_verified':False,'audio_decoding_checked':False,
            'native_project_reviewed_records':0,'ready_for_training':False}
    write_rows(private/'accepted.jsonl',accepted)
    write_rows(private/'quarantine.jsonl',quarantine)
    write_json(private/'speaker_mapping.json',identities)
    write_json(private/'intake_report.json',report)
    write_json(report_path,report)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--private-output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    report=audit_archive(args.archive,args.private_output,args.report)
    print(json.dumps({key:value for key,value in report.items() if key!='available_speaker_label_counts'},indent=2))
