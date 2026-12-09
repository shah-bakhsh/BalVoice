"""Bounded, resumable CPU Whisper adaptation on frozen BalSpeech partitions."""
from dataclasses import asdict, replace
import gc
import json
import math
from pathlib import Path
import sys
import time

import torch

from balvoice.asr.data import SpeechExamples
from balvoice.asr.provenance import current_feature_recipe, runtime_versions, training_code_hashes
from balvoice.asr.model import ASRConfig, add_lora, load_asr, transcribe
from balvoice.asr.state import TrainingState, config_digest, discover_checkpoints, epoch_order, restore_optimizer, save_checkpoint, verify_snapshot
from balvoice.audio.decode import decode_audio
from balvoice.datasets.intake import digest_file, write_json, write_rows
from balvoice.datasets.preflight import validate_partitions
from balvoice.evaluation.asr import score_asr


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def validation_loss(model, examples, identifiers):
    model.eval()
    total = count = 0
    with torch.no_grad():
        for index in range(0, len(identifiers), 2):
            batch = examples.batch(identifiers[index:index + 2])
            loss = model(**batch).loss.item()
            tokens = (batch['labels'] != -100).sum().item()
            if not math.isfinite(loss):
                raise ValueError('Non-finite validation loss')
            total += loss * tokens
            count += tokens
    if not count:
        raise ValueError('No validation labels within decoder limits')
    return total / count


def evaluate(model, processor, config, rows, root, output):
    predictions = []
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        audio = decode_audio(root / row['audio_path'])
        if audio.capped or audio.duration_seconds > 30:
            raise ValueError('Evaluation cannot silently truncate audio')
        result = transcribe(model, processor, audio.samples, config)
        predictions.append(dict(id=row['id'], reference=row['text_original'], prediction=result['text'],
                                generation_capped=result['generation_capped'], script=row['script'], dialect=row['dialect']))
        if index % 25 == 0:
            write_json(output.with_suffix('.progress.json'), {'complete': index, 'total': len(rows)})
    write_rows(output, predictions)
    metrics = score_asr([r['reference'] for r in predictions], [r['prediction'] for r in predictions])
    metrics.update(generation_capped=sum(r['generation_capped'] for r in predictions),
                   inference_seconds=time.monotonic() - started,
                   evaluated_audio_seconds=sum(r['duration_seconds'] for r in rows))
    metrics['real_time_factor'] = metrics['inference_seconds'] / metrics['evaluated_audio_seconds']
    for field in ['script', 'dialect']:
        metrics['by_' + field] = {}
        for value in sorted({r[field] for r in predictions}):
            group = [r for r in predictions if r[field] == value]
            metrics['by_' + field][value] = score_asr([r['reference'] for r in group], [r['prediction'] for r in group])
    return metrics


def main(root, tier='tiny'):
    root = Path(root)
    processed = root / 'private/processed_v2'
    manifest = processed / 'partitions.jsonl'
    revisions = {'tiny': '169d4a4341b33bc18d8881c4b69c2e104e1cc0af',
                 'small': '973afd24965f72e36ca33b3055d56a652f456b4d'}
    if tier not in revisions:
        raise ValueError('Only measured tiny/small CPU profiles are implemented')
    run = root / f'private/asr_{tier}_v1'
    run.mkdir(exist_ok=True, mode=0o700)
    probe = json.loads((root / 'probe_status.json').read_text())
    if probe.get('phase') != 'complete' or not probe.get('adapter_reload_pass'):
        raise ValueError('Real update/reload diagnostic must pass first')
    config = ASRConfig(base_model=f'openai/whisper-{tier}', revision=revisions[tier], max_new_tokens=440)
    rows = read_rows(manifest)
    expected_source = json.loads((root / 'project.json').read_text())['source_sha256']
    exposure = json.loads((root / 'private/development_exposure.json').read_text())
    preflight = validate_partitions(rows, processed, expected_source, exposure['text_original'])
    write_json(run / 'preflight.json', preflight)
    training = [r for r in rows if r['partition'] == 'train']
    validation = sorted((r for r in rows if r['partition'] == 'validation'), key=lambda r: r['id'])
    test = sorted((r for r in rows if r['partition'] == 'test'), key=lambda r: r['id'])
    if not all([training, validation, test]):
        raise ValueError('All frozen partitions are required')
    comparison = root / 'baseline_comparison.json'
    if comparison.exists() and not (run / 'conditioning.json').exists():
        evidence = json.loads(comparison.read_text())
        if evidence.get('status') != 'complete' or evidence['partition_manifest_sha256'] != digest_file(manifest):
            raise ValueError('Base comparison is incomplete or uses different partitions')
        candidate = evidence['models'][tier]
        if candidate['config']['revision'] != config.revision:
            raise ValueError('Baseline comparison revision differs from training base')
        scores = candidate['conditioning']
        language = min(scores, key=lambda value: (scores[value]['cer'], scores[value]['wer']))
        write_json(run / 'conditioning.json', {'language': language, 'scores': scores,
                   'selection_partition': 'validation', 'records_per_candidate': len(evidence['validation_record_ids']),
                   'validation_record_ids': evidence['validation_record_ids'], 'base_revision': config.revision,
                   'partition_manifest_sha256': digest_file(manifest), 'comparison_sha256': digest_file(comparison)})
    if (run / 'conditioning.json').exists():
        config = replace(config, language=json.loads((run / 'conditioning.json').read_text())['language'])
    from transformers import WhisperFeatureExtractor
    extractor = WhisperFeatureExtractor.from_pretrained(config.base_model, revision=config.revision, trust_remote_code=False)
    parameters = {'asr': asdict(config), 'partition_manifest_sha256': digest_file(manifest),
                  'epochs': 2, 'effective_batch_size': 8, 'micro_batch_size': 2,
                  'learning_rate': .0002, 'lora_rank': 16, 'seed': 42,
                  'checkpoint_every': 100, 'validate_every': 200, 'early_stopping_patience': 5,
                  'validation_selection_records': 64, 'calibration_records': 24,
                  'final_test_policy': 'all frozen test rows; no silent failures/exclusions',
                  'selection_metric': 'token-weighted loss on deterministic 64-row validation subset',
                  'conditioning_sha256': digest_file(run / 'conditioning.json') if (run / 'conditioning.json').exists() else None,
                  'feature_cache_policy': 'asr-feature-v2',
                  'feature_recipe_sha256': current_feature_recipe(extractor, config.revision),
                  'runtime_versions': runtime_versions(),
                  'implementation_sha256': training_code_hashes(Path(__file__).parents[1])}
    identity = config_digest(parameters)
    checkpoints = run / 'checkpoints'
    if (run / 'run_config.json').exists() and json.loads((run / 'run_config.json').read_text()) != parameters:
        raise ValueError('Frozen run configuration/evidence changed; preserve run and use a new directory')
    if any(checkpoints.glob('step_*')) and not (run / 'conditioning.json').exists():
        raise ValueError('Conditioning evidence missing; never recalibrate an adapted checkpoint')
    resume, _ = discover_checkpoints(checkpoints, identity)
    torch.manual_seed(parameters['seed'])
    model, processor = load_asr(config, resume, trainable=bool(resume))
    # Conditioning is chosen only with validation data before any adaptation.
    if not (run / 'conditioning.json').exists():
        scores = {}
        for language in ['ur', 'fa']:
            candidate = replace(config, language=language)
            model.generation_config.language = language
            scores[language] = evaluate(model, processor, candidate, validation[:24], processed,
                                        run / f'calibration_{language}.jsonl')
        chosen = min(scores, key=lambda lang: (scores[lang]['cer'], scores[lang]['wer']))
        write_json(run / 'conditioning.json', {'language': chosen, 'scores': scores,
                                              'selection_partition': 'validation', 'records_per_candidate': min(24, len(validation)),
                                              'validation_record_ids': [row['id'] for row in validation[:24]],
                                              'base_revision': config.revision,
                                              'partition_manifest_sha256': digest_file(manifest)})
    conditioning = json.loads((run / 'conditioning.json').read_text())['language']
    config = replace(config, language=conditioning)
    processor.tokenizer.set_prefix_tokens(language=conditioning, task='transcribe', predict_timestamps=False)
    model.generation_config.language = conditioning
    parameters['asr'] = asdict(config)
    parameters['conditioning_sha256'] = digest_file(run / 'conditioning.json')
    identity = config_digest(parameters)
    if (run / 'run_config.json').exists() and json.loads((run / 'run_config.json').read_text()) != parameters:
        raise ValueError('Run configuration changed after conditioning')
    write_json(run / 'run_config.json', parameters)
    if resume is None:
        add_lora(model, rank=parameters['lora_rank'])
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError('No trainable adapter parameters')
    optimizer = torch.optim.AdamW(trainable, lr=parameters['learning_rate'], weight_decay=.01)
    state = restore_optimizer(optimizer, resume, identity) if resume else TrainingState()
    examples = SpeechExamples(training + validation, processed, processor, config.revision, run / 'features')
    write_rows(run / 'training_label_exclusions.jsonl', examples.exclusions)
    training_ids = [r['id'] for r in training if r['id'] in examples.rows]
    validation_ids = [r['id'] for r in validation if r['id'] in examples.rows][:64]
    if not training_ids or not validation_ids:
        raise ValueError('Not enough eligible supervised examples')
    processor.save_pretrained(run / 'processor')
    history = run / 'training_history.jsonl'
    if history.exists():
        # Drop only post-snapshot progress that would otherwise be duplicated
        # when replaying the last uncommitted optimizer interval.
        committed = [item for item in read_rows(history) if item['optimizer_updates'] <= state.optimizer_updates]
        write_rows(history, committed)
    started = time.monotonic()
    while state.epoch < parameters['epochs'] and state.bad_validations < parameters['early_stopping_patience']:
        order = epoch_order(training_ids, state.epoch, parameters['seed'])
        selected = order[state.cursor:state.cursor + parameters['effective_batch_size']]
        batches = [selected[i:i + 2] for i in range(0, len(selected), 2)]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        tokens_total = sum(len(examples.labels[identifier]) for identifier in selected)
        step_started = time.monotonic()
        for ids in batches:
            batch = examples.batch(ids)
            tokens = (batch['labels'] != -100).sum().item()
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            (loss * tokens / tokens_total).backward()
            losses.append((loss.item(), tokens))
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        state = state.advance(len(selected), len(training_ids))
        item = {'optimizer_updates': state.optimizer_updates, 'epoch': state.epoch,
                'cursor': state.cursor, 'examples_seen': state.examples_seen,
                'training_loss': sum(loss * count for loss, count in losses) / tokens_total,
                'step_seconds': time.monotonic() - step_started}
        should_validate = state.optimizer_updates % parameters['validate_every'] == 0 or state.cursor == 0
        if should_validate:
            measured = validation_loss(model, examples, validation_ids)
            improved = state.best_validation_loss is None or measured < state.best_validation_loss - .001
            state = replace(state, best_validation_loss=measured if improved else state.best_validation_loss,
                            bad_validations=0 if improved else state.bad_validations + 1)
            item['validation_subset_loss'] = measured
            item['validation_subset_records'] = len(validation_ids)
        if state.optimizer_updates == 1 or state.optimizer_updates % parameters['checkpoint_every'] == 0 or should_validate:
            checkpoint = save_checkpoint(model, optimizer, state, identity, checkpoints,
                                         validation_loss=measured if should_validate else None)
            if should_validate and improved:
                write_json(run / 'best.json', {'checkpoint': checkpoint.name, 'validation_subset_loss': state.best_validation_loss})
        with history.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(item) + '\n')
        write_json(root / 'train_status.json', dict(item, phase='training',
                                                  elapsed_this_process_seconds=time.monotonic() - started,
                                                  target_epochs=parameters['epochs'], train_records=len(training_ids)))
    write_json(root / 'train_status.json', {'phase': 'final_evaluation', 'optimizer_updates': state.optimizer_updates})
    _, best = discover_checkpoints(checkpoints, identity)
    if best is None:
        raise ValueError('No complete validation-scored checkpoint')
    verify_snapshot(best, identity)
    del model, optimizer
    gc.collect()
    adapted, processor = load_asr(config, best)
    adapted_metrics = evaluate(adapted, processor, config, test, processed, run / 'test_adapted.jsonl')
    validation_metrics = evaluate(adapted, processor, config, validation, processed, run / 'validation_adapted.jsonl')
    del adapted
    gc.collect()
    baseline, _ = load_asr(config)
    baseline_metrics = evaluate(baseline, processor, config, test, processed, run / 'test_baseline.jsonl')
    result = {'architecture': config.base_model + ' with original BalVoice rank-16 q/v LoRA',
              'base_revision': config.revision, 'conditioning': conditioning,
              'optimizer_updates': state.optimizer_updates, 'examples_seen': state.examples_seen,
              'eligible_training_records': len(training_ids),
              'training_label_excluded_records': sum(row['id'] in {r['id'] for r in training} for row in examples.exclusions),
              'best_checkpoint': best.name, 'test': adapted_metrics, 'baseline_test': baseline_metrics,
              'validation': validation_metrics, 'native_reviewed_records': 0,
              'natural_person_independence_verified': False,
              'training_complete': True, 'export_and_clean_inference_verified': False,
              'public_release_ready': False}
    write_json(run / 'evaluation.json', result)
    write_json(root / 'train_status.json', {'phase': 'complete', 'optimizer_updates': state.optimizer_updates,
                                         'test_cer': adapted_metrics['cer'], 'test_wer': adapted_metrics['wer'],
                                         'public_release_ready': False})


if __name__ == '__main__':
    try:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'tiny')
    except Exception as exc:
        write_json(Path(sys.argv[1]) / 'train_status.json', {'phase': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
        raise
