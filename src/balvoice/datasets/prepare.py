"""Private, restartable canonical audio preparation with evidence receipts."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import wave
import zipfile

import numpy as np

from balvoice.audio.decode import AudioDecodeError, decode_audio
from balvoice.audio.quality import acoustic_fingerprint, analyze_audio, near_duplicate, pcm_digest
from balvoice.datasets.intake import digest_file, safe_member, write_json, write_rows
from balvoice.text.normalize import inspect_script, normalize_text


def _read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]


def prepare_archive(source, private, output, workers=4):
    source, private, output = Path(source), Path(private), Path(output)
    if not 1 <= workers <= 8:
        raise ValueError('Expected one to eight decoder workers')
    rows = _read_rows(private / 'accepted.jsonl')
    source_sha = digest_file(source)
    if any(row['source_archive_sha256'] != source_sha for row in rows):
        raise ValueError('Source archive hash differs from intake')
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate input IDs')
    for row in rows:
        if not re.fullmatch(r'bal_[a-f0-9]{24}', row['id']):
            raise ValueError('Unsafe canonical record ID')
        safe_member(row['audio_member'])
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in ['audio', 'records', 'temporary']:
        (output / name).mkdir(exist_ok=True, mode=0o700)
    package = Path(__file__).parents[1]
    modules = ['audio/decode.py', 'audio/quality.py', 'audio/vad.py',
               'text/normalize.py', 'datasets/prepare.py']
    signature = {'source_sha256': source_sha, 'input_sha256': digest_file(private / 'accepted.jsonl'),
                 'rate': 16000, 'format': 'PCM_16_WAV', 'max_seconds': 30,
                 'code': {name: digest_file(package / name) for name in modules}}
    signature['policy_inputs'] = {name: digest_file(private / name) if (private / name).exists() else None
                                  for name in ['consent_assertion.json', 'speaker_group_types.json']}
    marker = output / 'preparation.json'
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError('Preparation inputs/code changed; preserve this run and use a new output directory')
    write_json(marker, signature)
    group_types = json.loads((private / 'speaker_group_types.json').read_text()) if (private / 'speaker_group_types.json').exists() else {}
    consent = json.loads((private / 'consent_assertion.json').read_text()) if (private / 'consent_assertion.json').exists() else {}
    synthesis_attested = (consent.get('source_archive_sha256') == source_sha
                         and consent.get('status') == 'user_attested'
                         and {'speech_synthesis_training', 'synthetic_voice_publication'}.issubset(consent.get('scope', [])))
    local = threading.local()
    archives = []
    archive_lock = threading.Lock()

    def process(row):
        receipt = output / 'records' / (row['id'] + '.json')
        target = output / 'audio' / (row['id'] + '.wav')
        if receipt.exists():
            cached = json.loads(receipt.read_text(encoding='utf8'))
            if not cached.get('audio_verified') or (target.is_file() and digest_file(target) == cached['canonical_file_sha256']):
                return cached
        result = dict(row)
        result.update(audio_verified=False, speaker_group_type=group_types.get(row['speaker_id'], 'provided_label_unverified'),
                      tts_consent_status='user_attested' if synthesis_attested else 'not_established')
        if not hasattr(local, 'archive'):
            local.archive = zipfile.ZipFile(source)
            with archive_lock:
                archives.append(local.archive)
        try:
            member = local.archive.getinfo(row['audio_member'])
            if member.file_size > 64 * 1024 * 1024:
                raise AudioDecodeError('Oversized source member')
            data = local.archive.read(member)
            result['original_audio_sha256'] = hashlib.sha256(data).hexdigest()
            suffix = Path(row['audio_member']).suffix.lower()
            with tempfile.TemporaryDirectory(dir=output / 'temporary') as folder:
                path = Path(folder) / ('input' + suffix)
                path.write_bytes(data)
                decoded = decode_audio(path)
            quality = analyze_audio(decoded.samples, 16000)
            result.update(quality=quality, decoder=decoded.backend, decoded_seconds_bounded=decoded.duration_seconds,
                          decode_capped=decoded.capped)
            if decoded.capped or not quality['eligible']:
                result['quarantine_reason'] = 'decode_duration_capped' if decoded.capped else next(
                    flag for flag in quality['quality_flags'] if flag != 'almost_all_low_energy')
            else:
                # Hash the actual reloaded PCM representation, not pre-quantization floats.
                pcm = np.clip(np.rint(decoded.samples * 32768), -32768, 32767).astype('<i2')
                canonical = pcm.astype(np.float32) / 32768
                temporary = target.with_suffix('.wav.tmp')
                with wave.open(str(temporary), 'wb') as handle:
                    handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    handle.writeframes(pcm.tobytes())
                temporary.replace(target)
                result.update(audio_verified=True, audio_path=target.relative_to(output).as_posix(),
                              sampling_rate=16000, duration_seconds=len(pcm) / 16000,
                              pcm_sha256=pcm_digest(canonical, 16000), canonical_file_sha256=digest_file(target),
                              acoustic_fingerprint=acoustic_fingerprint(canonical, 16000),
                              text_normalized=normalize_text(row['text_original']),
                              script=inspect_script(row['text_original'])['script'])
        except (AudioDecodeError, OSError, zipfile.BadZipFile, KeyError) as exc:
            result['quarantine_reason'] = 'audio_decode_failure'
            result['error_type'] = type(exc).__name__
        write_json(receipt, result)
        return result

    results = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count, result in enumerate(pool.map(process, rows), 1):
                results.append(result)
                if count % 100 == 0 or count == len(rows):
                    write_json(output / 'status.json', {'phase': 'decoding', 'complete': count, 'total': len(rows)})
    finally:
        for archive in archives:
            archive.close()
    quarantine = [{'id': row['id'], 'reason': row['quarantine_reason']} for row in results if not row['audio_verified']]
    eligible = sorted((row for row in results if row['audio_verified']), key=lambda row: row['id'])
    by_id = {row['id']: row for row in eligible}
    parent = {row['id']: row['id'] for row in eligible}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    exact = {}
    for row in eligible:
        for field in ['pcm_sha256', 'original_audio_sha256']:
            key = (field, row[field])
            if key in exact:
                union(row['id'], exact[key])
            exact[key] = row['id']
    # SimHash band candidates + bounded waveform correlation. This is a
    # conservative duplicate screen, not complete perceptual/audio identity.
    bands = defaultdict(list)
    comparisons = 0
    near_edges = 0
    for row in eligible:
        fingerprint = int(row['acoustic_fingerprint'], 16)
        bucket = round(row['duration_seconds'] / .1)
        candidates = set()
        for band in range(4):
            bits = (fingerprint >> (16 * band)) & 65535
            for neighbor in range(bucket - 1, bucket + 2):
                candidates.update(bands[(neighbor, band, bits)])
            bands[(bucket, band, bits)].append(row['id'])
        left = None
        for identifier in sorted(candidates):
            if find(row['id']) == find(identifier):
                continue
            if left is None:
                left = decode_audio(output / row['audio_path']).samples
            right = decode_audio(output / by_id[identifier]['audio_path']).samples
            comparisons += 1
            if near_duplicate(left, right, 16000):
                union(row['id'], identifier)
                near_edges += 1
    clusters = defaultdict(list)
    for row in eligible:
        clusters[find(row['id'])].append(row)
    retained = []
    for identifier, cluster in sorted(clusters.items()):
        texts = {row['text_normalized'] for row in cluster}
        if len(texts) != 1 or not next(iter(texts)):
            quarantine.extend({'id': row['id'], 'reason': 'duplicate_audio_conflicting_text' if len(texts) > 1 else 'empty_normalized_text'} for row in cluster)
            continue
        best = min(cluster, key=lambda row: (-row['quality']['quality_score'], row['id']))
        best['audio_group'] = identifier
        best['linked_speaker_ids'] = sorted({row['speaker_id'] for row in cluster})
        retained.append(best)
        quarantine.extend({'id': row['id'], 'reason': 'duplicate_audio_same_text'} for row in cluster if row is not best)
    write_rows(output / 'manifest.jsonl', sorted(retained, key=lambda row: row['id']))
    write_rows(output / 'quarantine.jsonl', sorted(quarantine, key=lambda row: row['id']))
    capped = sum(bool(row.get('decode_capped')) for row in results)
    seconds = sum(row.get('decoded_seconds_bounded', 0) for row in results)
    report = {'source_archive_sha256': source_sha, 'input_records': len(rows),
              'decoded_records': sum('quality' in row for row in results),
              'decode_capped_records': capped, 'decoded_hours_lower_bound': seconds / 3600,
              'measured_decoded_hours': None if capped else seconds / 3600,
              'retained_records': len(retained), 'retained_measured_hours': sum(row['duration_seconds'] for row in retained) / 3600,
              'quarantined_records': len(quarantine), 'quarantine_by_reason': dict(Counter(row['reason'] for row in quarantine)),
              'retained_dialects': dict(Counter(row['dialect'] for row in retained)),
              'retained_scripts': dict(Counter(row['script'] for row in retained)),
              'retained_speaker_labels': len({row['speaker_id'] for row in retained}),
              'speaker_person_identity_verified': False, 'native_reviewed_records': 0,
              'near_duplicate_method': '64-bit SimHash bands/duration candidates + >=0.998 gain-invariant waveform correlation',
              'near_duplicate_complete_detection_claimed': False, 'candidate_comparisons': comparisons,
              'near_duplicate_edges': near_edges, 'tts_permission': 'user_attested' if synthesis_attested else 'not_established'}
    write_json(output / 'report.json', report)
    write_json(output / 'status.json', {'phase': 'complete', 'retained_records': len(retained)})
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(prepare_archive(args.archive, args.private, args.output, args.workers), indent=2))
