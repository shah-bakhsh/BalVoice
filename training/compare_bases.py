"""Frozen-validation baseline and CPU update timings for practical tier choice."""
from dataclasses import asdict, replace
import gc
import json
from pathlib import Path
import sys
import time

import torch

from balvoice.asr.data import SpeechExamples
from balvoice.asr.model import ASRConfig, add_lora, load_asr
from balvoice.datasets.intake import digest_file, write_json
from balvoice.datasets.preflight import validate_partitions
from train_asr import evaluate, read_rows


def main(root):
    root = Path(root)
    processed = root / 'private/processed_v2'
    manifest = processed / 'partitions.jsonl'
    rows = read_rows(manifest)
    exposure = json.loads((root / 'private/development_exposure.json').read_text())
    source = json.loads((root / 'project.json').read_text())['source_sha256']
    validate_partitions(rows, processed, source, exposure['text_original'])
    validation = sorted((row for row in rows if row['partition'] == 'validation'), key=lambda row: row['id'])[:24]
    training = sorted((row for row in rows if row['partition'] == 'train'), key=lambda row: row['id'])[:2]
    output = root / 'private/baseline_comparison'
    output.mkdir(exist_ok=True, mode=0o700)
    result = {'partition_manifest_sha256': digest_file(manifest), 'selection_partition': 'validation',
              'validation_record_ids': [row['id'] for row in validation], 'native_reviewed': 0, 'models': {}}
    revisions = {'tiny': '169d4a4341b33bc18d8881c4b69c2e104e1cc0af',
                 'small': '973afd24965f72e36ca33b3055d56a652f456b4d'}
    for tier, revision in revisions.items():
        config = ASRConfig(base_model=f'openai/whisper-{tier}', revision=revision, max_new_tokens=440)
        write_json(root / 'comparison_status.json', {'phase': 'loading_official_base', 'tier': tier})
        start = time.monotonic()
        model, processor = load_asr(config)
        item = {'config': asdict(config), 'load_seconds': time.monotonic() - start,
                'parameter_count': sum(p.numel() for p in model.parameters()), 'conditioning': {}}
        for language in ['ur', 'fa']:
            write_json(root / 'comparison_status.json', {'phase': 'validation_inference', 'tier': tier, 'conditioning': language})
            candidate = replace(config, language=language)
            model.generation_config.language = language
            item['conditioning'][language] = evaluate(model, processor, candidate, validation, processed,
                                                       output / f'{tier}_{language}.jsonl')
        add_lora(model)
        examples = SpeechExamples(training, processed, processor, revision, output / ('features_' + tier))
        batch = examples.batch(list(examples.rows)[:2])
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0002)
        model.train()
        timings = []
        for _ in range(3):
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            timings.append(time.monotonic() - start)
        item['batch_size'] = len(batch['labels'])
        item['train_update_seconds'] = timings
        item['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        item['development_updates_discarded'] = 3
        result['models'][tier] = item
        write_json(root / 'baseline_comparison.json', result)
        del optimizer, batch, model, examples
        gc.collect()
    result['status'] = 'complete'
    result['selection_note'] = 'Unadapted validation errors and CPU time only; not final adapted accuracy or native certification.'
    write_json(root / 'baseline_comparison.json', result)
    write_json(root / 'comparison_status.json', {'phase': 'complete'})


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        write_json(Path(sys.argv[1]) / 'comparison_status.json', {'phase': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
        raise
