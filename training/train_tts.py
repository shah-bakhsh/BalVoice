"""Resumable, consent-scoped SpeechT5 adaptation and actual held-out checks."""
from collections import Counter
import argparse
from dataclasses import asdict, replace
import gc
import importlib.metadata
import json
import math
import platform
from pathlib import Path
import time
import wave

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from balvoice.asr.model import ASRConfig, load_asr, transcribe
from balvoice.asr.state import TrainingState, config_digest, epoch_order, verify_snapshot
from balvoice.audio.decode import decode_audio
from balvoice.audio.quality import analyze_audio
from balvoice.datasets.intake import digest_file, write_json, write_rows
from balvoice.datasets.preflight import validate_partitions
from balvoice.evaluation.asr import score_asr
from balvoice.text.normalize import normalize_text
from balvoice.tts.features import TTSExamples
from balvoice.tts.model import TTSConfig, add_tts_lora, load_tts, training_characters
from balvoice.tts.preflight import synthesis_path, validate_tts_rows, validate_warmstart_parent
from balvoice.tts.state import discover_tts_checkpoints, restore_tts_optimizer, save_tts_checkpoint


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def status(root, mode, value):
    if mode not in {'multi', 'single'}:
        raise ValueError('Unknown synthesis mode')
    write_json(root / f'tts_{mode}_status.json', dict(value, mode=mode))
    write_json(root / 'tts_status.json', dict(value, mode=mode))


def measure_loss(model, dataset, ids, vectors, seed=100042):
    """SpeechT5 keeps prenet dropout at inference: fix seeds and restore train RNG."""
    saved_rng = torch.get_rng_state()
    was_training = model.training
    total = frames = 0
    model.eval()
    try:
        with torch.no_grad():
            for offset in range(0, len(ids), 2):
                torch.manual_seed(seed + offset)
                batch = dataset.batch(ids[offset:offset + 2], vectors, model.config.reduction_factor)
                count = int(batch['labels'].ne(-100).any(dim=-1).sum())
                loss = model(**batch).loss.item()
                if not math.isfinite(loss) or not count:
                    raise ValueError('Invalid held-out synthesis loss')
                total += loss * count
                frames += count
    finally:
        torch.set_rng_state(saved_rng)
        model.train(was_training)
    if not frames:
        raise ValueError('Empty synthesis evaluation')
    return {'frame_weighted_loss': total / frames, 'records': len(ids), 'frames': frames,
            'dropout_seed_policy': 'fixed per evaluation batch; training RNG restored', 'coverage': 1.}


def synthesize_checks(model, processor, vectors, voices, rows, processed, run, config):
    from transformers import SpeechT5HifiGan
    vocoder = SpeechT5HifiGan.from_pretrained(config.vocoder_model, revision=config.vocoder_revision,
        use_safetensors=False, weights_only=True, trust_remote_code=False, dtype=torch.float32).eval()
    target = run / 'synthesis'
    target.mkdir(exist_ok=True, mode=0o700)
    selected = []
    for voice in voices:
        selected += sorted((row for row in rows if row['voice_id'] == voice), key=lambda row: row['id'])[:8]
    model.eval()
    outputs = []
    for index, row in enumerate(selected):
        text = normalize_text(row['text_original'])
        if not 1 <= len(text) <= config.max_text_characters:
            raise ValueError('Synthesis reference exceeds generation policy')
        inputs = processor(text=text, return_tensors='pt')
        maximum_frames = int(15 * 1000 / processor.feature_extractor.hop_length)
        ratio = min(20., maximum_frames / inputs.input_ids.shape[1])
        torch.manual_seed(700042 + index)
        speaker = torch.nn.functional.normalize(vectors[voices.index(row['voice_id'])].unsqueeze(0), dim=-1)
        with torch.inference_mode():
            audio = model.generate_speech(inputs.input_ids, speaker, attention_mask=inputs.attention_mask,
                        minlenratio=0., maxlenratio=ratio, vocoder=vocoder).cpu().numpy()
        if audio.ndim != 1 or not np.isfinite(audio).all() or len(audio) > 15 * 16000 + 1024:
            raise ValueError('Synthesis violated finite/output-duration bounds')
        quality = analyze_audio(audio, 16000, max_seconds=15.1)
        maximum_steps = int(inputs.input_ids.shape[1] * ratio / model.config.reduction_factor)
        expected_maximum_samples = maximum_steps * model.config.reduction_factor * 256
        capped = len(audio) >= expected_maximum_samples
        file = synthesis_path(target, row['id'])
        with wave.open(str(file), 'wb') as handle:
            handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            handle.writeframes(np.clip(np.rint(audio * 32768), -32768, 32767).astype('<i2').tobytes())
        outputs.append({'id': row['id'], 'voice_id': row['voice_id'], 'text_original': text,
                        'generated_audio': str(file.relative_to(run)), 'natural_audio': row['audio_path'],
                        'generation_capped': capped, 'quality': quality,
                        'unknown_input_tokens': int((inputs.input_ids == processor.tokenizer.unk_token_id).sum())})
    write_rows(run / 'synthesis_checks.jsonl', outputs)
    del vocoder
    gc.collect()
    # A fixed stock ASR provides a limited intelligibility proxy. It never sees
    # BalVoice training updates; report its errors on natural references too.
    asr_config = ASRConfig(base_model='openai/whisper-small', revision='973afd24965f72e36ca33b3055d56a652f456b4d',
                           language='ur', max_new_tokens=440)
    asr, asr_processor = load_asr(asr_config)
    references, generated, natural = [], [], []
    for row in outputs:
        references.append(row['text_original'])
        generated.append(transcribe(asr, asr_processor, decode_audio(run / row['generated_audio']).samples, asr_config)['text'])
        natural.append(transcribe(asr, asr_processor, decode_audio(processed / row['natural_audio']).samples, asr_config)['text'])
    write_rows(run / 'asr_proxy_predictions.jsonl', [dict(id=row['id'], reference=ref, generated=gen, natural=nat)
               for row, ref, gen, nat in zip(outputs, references, generated, natural)])
    return {'records': len(outputs), 'valid_waveforms': sum(row['quality']['eligible'] for row in outputs),
            'generation_capped': sum(row['generation_capped'] for row in outputs),
            'unknown_input_records': sum(row['unknown_input_tokens'] > 0 for row in outputs),
            'asr_proxy_base': asdict(asr_config), 'generated_asr_proxy': score_asr(references, generated),
            'natural_asr_proxy': score_asr(references, natural),
            'native_mos': None, 'native_intelligibility_reviewed_records': 0,
            'asr_proxy_is_native_certification': False}


def main(root, mode='multi', initialization=None):
    root = Path(root).resolve()
    if mode not in {'multi', 'single'}:
        raise ValueError('Expected multi or single synthesis profile')
    run = root / f'private/tts_{mode}_v1'
    run.mkdir(parents=True, exist_ok=True, mode=0o700)
    config = TTSConfig()
    status(root, mode, {'phase': 'validating_inputs', 'training_complete': False})
    proof = json.loads((root / 'tts_probe_report.json').read_text())
    if (not proof.get('adapter_reload_pass') or not proof.get('optimizer_rng_and_voice_resume_pass')
            or proof.get('config') != asdict(config)):
        raise ValueError('Real TTS update/reload/optimizer/voice-vector diagnostic must pass first')
    expected = json.loads((root / 'project.json').read_text())['source_sha256']
    purpose = json.loads((root / 'project.json').read_text()).get('purpose', 'full_dataset')
    processed = root / 'private/processed_v2'
    asr_rows = read_rows(processed / 'partitions.jsonl')
    exposed = json.loads((root / 'private/development_exposure.json').read_text())['text_original']
    validate_partitions(asr_rows, processed, expected, exposed)
    manifest = root / 'private/tts_data_v1/partitions.jsonl'
    rows = read_rows(manifest)
    voices = sorted({row['voice_id'] for row in rows})
    all_voice_ids = list(voices)
    if mode == 'single':
        voices = voices[:1]
        rows = [row for row in rows if row['voice_id'] in voices]
    elif len(voices) < 2:
        raise ValueError('The multispeaker profile requires at least two permitted voice groups')
    write_json(run / 'preflight.json', validate_tts_rows(rows, asr_rows, expected))
    old_config = json.loads((run / 'run_config.json').read_text()) if (run / 'run_config.json').exists() else None
    if initialization is None and old_config and old_config.get('initialization'):
        initialization = root / old_config['initialization']['relative_checkpoint']
    init_meta = None
    init_voices = None
    if initialization:
        if mode != 'single':
            raise ValueError('A warm-start is permitted only for the declared single-voice continuation')
        initialization = Path(initialization).resolve()
        if not initialization.is_relative_to(root / 'private'):
            raise ValueError('Warm-start checkpoint is outside this experiment')
        parent_config = json.loads((initialization.parent.parent / 'run_config.json').read_text())
        parent_identity = config_digest(parent_config)
        validate_warmstart_parent(parent_config, source=expected,
            asr_manifest=digest_file(processed / 'partitions.jsonl'), tts_manifest=digest_file(manifest),
            tts_config=asdict(config), all_voice_ids=all_voice_ids, purpose=purpose)
        verify_snapshot(initialization, parent_identity)
        _, selected_parent = discover_tts_checkpoints(initialization.parent, parent_identity)
        parent_evaluation = json.loads((initialization.parent.parent / 'evaluation.json').read_text())
        if (selected_parent is None or selected_parent.resolve() != initialization
                or not parent_evaluation.get('training_complete') or not parent_evaluation.get('adapter_clean_reload_pass')
                or parent_evaluation.get('best_checkpoint') != initialization.name):
            raise ValueError('The warm-start must be the completed parent model\'s validation-selected checkpoint')
        init_meta = {'relative_checkpoint': str(initialization.relative_to(root)),
                     'snapshot_sha256': digest_file(initialization / 'snapshot.json')}
        init_voices = parent_config['voice_ids']
    initial_file = run / 'initial_conditions.safetensors'
    package = Path(__file__).resolve().parents[1]
    dependencies = [package / path for path in ['src/balvoice/text/normalize.py', 'src/balvoice/audio/decode.py',
        'src/balvoice/audio/quality.py', 'src/balvoice/asr/state.py', 'src/balvoice/asr/model.py',
        'src/balvoice/datasets/intake.py', 'src/balvoice/datasets/preflight.py', 'src/balvoice/evaluation/asr.py']]
    parameters = {'tts': asdict(config), 'mode': mode, 'purpose': purpose,
                  'source_archive_sha256': expected, 'tts_manifest_sha256': digest_file(manifest),
                  'asr_manifest_sha256': digest_file(processed / 'partitions.jsonl'), 'voice_ids': voices,
                  'initialization': init_meta, 'epochs': 1 if initialization else 2,
                  'learning_rate': .0001 if not initialization else .00003, 'warmup_steps': 100,
                  'effective_batch_size': 8, 'micro_batch_size': 2, 'seed': 42, 'lora_rank': 16,
                  'validate_every': 100, 'checkpoint_every': 50, 'validation_subset_max': 64,
                  'early_stopping_patience': 5,
                  'initial_conditions_sha256': digest_file(initial_file) if initial_file.exists() else None,
                  'feature_recipe_sha256': old_config.get('feature_recipe_sha256') if old_config else None,
                  'python_version': platform.python_version(),
                  'code_sha256': {str(path.relative_to(package)): digest_file(path)
                      for path in [Path(__file__), *sorted((package / 'src/balvoice/tts').glob('*.py')), *dependencies]},
                  'runtime_versions': {name: importlib.metadata.version(name)
                      for name in ['torch', 'transformers', 'peft', 'sentencepiece', 'tokenizers', 'numpy', 'scipy']}}
    identity = config_digest(parameters)
    if old_config and old_config != parameters:
        raise ValueError('TTS run configuration/input/code changed; preserve it and choose a new run')
    checkpoints = run / 'checkpoints'
    resume, _ = discover_tts_checkpoints(checkpoints, identity)
    torch.manual_seed(42)
    status(root, mode, {'phase': 'loading_model', 'training_complete': False})
    model, processor = load_tts(config, training_characters(rows), adapter=resume or initialization,
                                trainable=bool(resume or initialization))
    if not resume and not initialization:
        add_tts_lora(model, rank=parameters['lora_rank'])
    if initialization and not resume:
        saved_vectors = load_file(initialization / 'speaker_vectors.safetensors')['speaker_vectors']
        vectors = torch.nn.Parameter(torch.stack([saved_vectors[init_voices.index(voice)] for voice in voices]))
    else:
        vectors = torch.nn.Parameter(torch.randn(len(voices), model.config.speaker_embedding_dim))
    if not initial_file.exists():
        if resume:
            raise ValueError('Initial baseline conditions are missing from resumed experiment')
        save_file({'text_embedding': model.get_input_embeddings().weight.detach().clone(),
                   'speaker_vectors': vectors.detach().clone()}, initial_file)
    dataset = TTSExamples(rows, processed, processor, config.revision, voices, root / 'private/tts_mel_cache_v1')
    parameters['initial_conditions_sha256'] = digest_file(initial_file)
    parameters['feature_recipe_sha256'] = dataset.recipe_sha256
    if old_config and old_config != parameters:
        raise ValueError('Effective synthesis feature recipe changed after model loading')
    identity = config_digest(parameters)
    write_json(run / 'run_config.json', parameters)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + [vectors],
                                  lr=parameters['learning_rate'], weight_decay=.01)
    state = restore_tts_optimizer(optimizer, vectors, resume, identity) if resume else TrainingState()
    training = [row for row in rows if row['tts_partition'] == 'train']
    validation = sorted((row for row in rows if row['tts_partition'] == 'validation'), key=lambda row: row['id'])
    test = sorted((row for row in rows if row['tts_partition'] == 'test'), key=lambda row: row['id'])
    training_ids = [row['id'] for row in training]
    val_ids = [row['id'] for row in validation][:parameters['validation_subset_max']]
    write_json(run / 'input_coverage.json', {'records': len(rows), 'unknown_input_records': len(dataset.unknown_input_ids),
                'unknown_input_ids': dataset.unknown_input_ids, 'training_unknown_input_records': 0})
    processor.save_pretrained(run / 'processor')
    history = run / 'training_history.jsonl'
    if history.exists():
        write_rows(history, [item for item in read_rows(history) if item['optimizer_updates'] <= state.optimizer_updates])
    trainable = [p for p in model.parameters() if p.requires_grad] + [vectors]
    started = time.monotonic()
    while state.epoch < parameters['epochs'] and state.bad_validations < parameters['early_stopping_patience']:
        ids = epoch_order(training_ids, state.epoch, 42)[state.cursor:state.cursor + parameters['effective_batch_size']]
        features = [dataset.get(identifier) for identifier in ids]
        frame_count = sum(len(feature['labels']) for feature in features)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        rate = parameters['learning_rate'] * min(1., (state.optimizer_updates + 1) / parameters['warmup_steps'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        losses = []
        began = time.monotonic()
        for offset in range(0, len(ids), 2):
            selected = features[offset:offset + 2]
            from balvoice.tts.model import collate_tts
            batch = collate_tts(processor, selected, vectors, model.config.reduction_factor)
            count = sum(len(item['labels']) for item in selected)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite synthesis training loss')
            (loss * count / frame_count).backward()
            losses.append((loss.item(), count))
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        state = state.advance(len(ids), len(training_ids))
        item = {'optimizer_updates': state.optimizer_updates, 'epoch': state.epoch, 'cursor': state.cursor,
                'examples_seen': state.examples_seen, 'training_loss': sum(value * count for value, count in losses) / frame_count,
                'learning_rate': rate, 'step_seconds': time.monotonic() - began}
        validate = state.optimizer_updates % parameters['validate_every'] == 0 or state.cursor == 0
        measured = None
        if validate:
            measured = measure_loss(model, dataset, val_ids, vectors)['frame_weighted_loss']
            improved = state.best_validation_loss is None or measured < state.best_validation_loss - .001
            state = replace(state, best_validation_loss=measured if improved else state.best_validation_loss,
                            bad_validations=0 if improved else state.bad_validations + 1)
            item['validation_subset_loss'] = measured
        if state.optimizer_updates == 1 or state.optimizer_updates % parameters['checkpoint_every'] == 0 or validate:
            save_tts_checkpoint(model, processor, vectors, optimizer, state, identity, checkpoints, measured)
        with history.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(item) + '\n')
        status(root, mode, dict(item, phase='training', training_complete=False, train_records=len(training),
                               target_epochs=parameters['epochs'], elapsed_this_process_seconds=time.monotonic() - started))
    _, best = discover_tts_checkpoints(checkpoints, identity)
    if best is None:
        raise ValueError('No validation-scored synthesis checkpoint')
    status(root, mode, {'phase': 'final_evaluation', 'optimizer_updates': state.optimizer_updates, 'training_complete': True})
    del model, optimizer, trainable
    gc.collect()
    model, processor = load_tts(config, adapter=best)
    best_vectors = load_file(best / 'speaker_vectors.safetensors')['speaker_vectors']
    actual_validation = measure_loss(model, dataset, val_ids, best_vectors)['frame_weighted_loss']
    saved_validation = json.loads((best / 'snapshot.json').read_text())['validation_loss']
    if not np.isclose(actual_validation, saved_validation, rtol=1e-5, atol=1e-5):
        raise ValueError('Clean synthesis reload changed the selected validation loss')
    test_metrics = measure_loss(model, dataset, [row['id'] for row in test], best_vectors)
    validation_metrics = measure_loss(model, dataset, [row['id'] for row in validation], best_vectors)
    synthesis = synthesize_checks(model, processor, best_vectors, voices, test, processed, run, config)
    del model
    gc.collect()
    torch.manual_seed(42)
    baseline, _ = load_tts(config, training_characters(rows), adapter=initialization)
    initial = load_file(initial_file)
    with torch.no_grad():
        baseline.get_input_embeddings().weight.copy_(initial['text_embedding'])
    baseline_metrics = measure_loss(baseline, dataset, [row['id'] for row in test], initial['speaker_vectors'])
    evaluation = {'architecture': 'Pinned SpeechT5 with original Balochi character/attention/postnet adaptation and learned voice vectors',
        'tts': asdict(config), 'mode': mode, 'purpose': purpose, 'source_archive_sha256': expected,
        'optimizer_updates': state.optimizer_updates, 'examples_seen': state.examples_seen,
        'epochs_completed': state.epoch + state.cursor / len(training_ids), 'early_stopped': state.bad_validations >= 5,
        'training_records': len(training), 'validation_records': len(validation), 'test_records': len(test),
        'voice_ids': voices, 'training_hours': sum(row['duration_seconds'] for row in training) / 3600,
        'training_records_per_voice': dict(Counter(row['voice_id'] for row in training)),
        'best_checkpoint': best.name, 'test': test_metrics, 'validation': validation_metrics,
        'baseline_test': baseline_metrics,
        'baseline_kind': 'warm-start multispeaker checkpoint' if initialization else 'unadapted SpeechT5 with identical new-character embeddings and initial voice vectors',
        'synthesis_checks': synthesis, 'unknown_input_records': len(dataset.unknown_input_ids),
        'adapter_clean_reload_pass': True, 'training_complete': True, 'public_release_ready': False,
        'speaker_person_identity_verified': False, 'synthesis_permission': 'user_attested',
        'latin_speech_validated': False, 'native_mos': None}
    write_json(run / 'evaluation.json', evaluation)
    status(root, mode, {'phase': 'complete', 'optimizer_updates': state.optimizer_updates, 'training_complete': True,
                       'best_checkpoint': best.name, 'public_release_ready': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', nargs='?', choices=['multi', 'single'], default='multi')
    parser.add_argument('initialization', nargs='?', type=Path)
    args = parser.parse_args()
    root, mode = args.root, args.mode
    try:
        main(root, mode, args.initialization)
    except Exception as exc:
        status(root, mode, {'phase': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[:700]})
        raise
