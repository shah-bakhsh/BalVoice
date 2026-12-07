"""Prepare actual paired speech for consent-scoped, known-voice TTS research."""
import json
from pathlib import Path
import sys

from balvoice.datasets.intake import write_json, write_rows
from balvoice.tts.data import build_tts_partitions


def main(root):
    root = Path(root)
    rows = [json.loads(line) for line in (root / 'private/processed_v2/partitions.jsonl').read_text().splitlines()]
    source = json.loads((root / 'project.json').read_text())['source_sha256']
    selected, excluded, report = build_tts_partitions(rows, source)
    target = root / 'private/tts_data_v1'
    target.mkdir(exist_ok=True, mode=0o700)
    write_rows(target / 'partitions.jsonl', selected)
    write_rows(target / 'exclusions.jsonl', excluded)
    write_json(root / 'tts_data_report.json', report)
    write_json(root / 'tts_status.json', {'phase': 'paired_data_prepared', 'voices': report['voices'],
                                       'records': report['records'], 'training_complete': False})
    print(json.dumps(report))


if __name__ == '__main__':
    main(sys.argv[1])
