"""Owned server job: wait for verified source, audit/decode and freeze partitions."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

from balvoice.datasets.intake import audit_archive, digest_file, write_json, write_rows
from balvoice.datasets.prepare import prepare_archive
from balvoice.datasets.preflight import validate_partitions
from balvoice.datasets.splits import assign_splits


def main(root):
    source = root / 'raw/source.zip'
    deadline = time.monotonic() + 4 * 3600
    while not source.exists():
        write_json(root / 'prepare_status.json', {'phase': 'waiting_for_verified_source_upload'})
        if time.monotonic() > deadline:
            raise TimeoutError('Source upload did not finish within four hours')
        time.sleep(10)
    private = root / 'private/intake'
    private.mkdir(exist_ok=True, mode=0o700)
    for name in ['speaker_key.hex', 'speaker_group_types.json', 'consent_assertion.json', 'development_exposure.json']:
        shutil.copyfile(root / 'private' / name, private / name)
    expected = json.loads((root / 'project.json').read_text())['source_sha256']
    exposure = json.loads((private / 'development_exposure.json').read_text())
    if digest_file(source) != expected or exposure['source_archive_sha256'] != expected:
        raise ValueError('Source/development identity differs from the owned experiment')
    write_json(root / 'prepare_status.json', {'phase': 'source_intake_and_crc'})
    audit_archive(source, private, root / 'intake_report.json')
    write_json(root / 'prepare_status.json', {'phase': 'decoding_quality_and_duplicates', 'per_record_status': 'private/processed_v2/status.json'})
    processed = root / 'private/processed_v2'
    report = prepare_archive(source, private, processed, workers=4)
    write_json(root / 'prepare_status.json', {'phase': 'freezing_group_disjoint_partitions'})
    rows = [json.loads(line) for line in (processed / 'manifest.jsonl').read_text().splitlines()]
    selected, exclusions = assign_splits(rows, must_train_speakers=exposure['speaker_ids'], exposed_texts=exposure['text_original'])
    report['preflight'] = validate_partitions(selected, processed, expected, exposed_texts=exposure['text_original'])
    write_rows(processed / 'partitions.jsonl', selected)
    write_rows(processed / 'split_exclusions.jsonl', exclusions)
    summary = {}
    for partition in ['train', 'validation', 'test']:
        subset = [row for row in selected if row['partition'] == partition]
        summary[partition] = {'records': len(subset), 'hours': sum(row['duration_seconds'] for row in subset) / 3600,
                              'speaker_labels': len({row['speaker_id'] for row in subset}),
                              'dialects': dict(Counter(row['dialect'] for row in subset)),
                              'scripts': dict(Counter(row['script'] for row in subset))}
    report['partitions'] = summary
    report['split_excluded_records'] = len(exclusions)
    report['split_protocol'] = 'Duration-targeted 80/10/10 whole connected speaker/audio groups; actual ratios reported, development speakers forced to training; strict normalized cross-partition transcript repeats excluded from lower priority train/validation.'
    report['natural_person_independence_verified'] = False
    write_json(root / 'prepared_report.json', report)
    write_json(root / 'prepare_status.json', {'phase': 'complete', 'partitions': summary})


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        main(root)
    except Exception as exc:
        write_json(root / 'prepare_status.json', {'phase': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
        raise
