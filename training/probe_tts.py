"""Consent-scoped TTS update/reload diagnostic; not a speech-quality claim."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from balvoice.audio.decode import decode_audio
from balvoice.asr.state import TrainingState, config_digest
from balvoice.datasets.intake import write_json
from balvoice.datasets.preflight import validate_partitions
from balvoice.text.normalize import normalize_text
from balvoice.tts.model import TTSConfig, add_tts_lora, collate_tts, load_tts, save_tts_adapter, training_characters
from balvoice.tts.state import restore_tts_optimizer, save_tts_checkpoint
from balvoice.tts.preflight import validate_tts_rows


def main(root):
    root = Path(root)
    rows = [json.loads(line) for line in (root / 'private/tts_data_v1/partitions.jsonl').read_text().splitlines()]
    canonical = [json.loads(line) for line in (root / 'private/processed_v2/partitions.jsonl').read_text().splitlines()]
    source = json.loads((root / 'project.json').read_text())['source_sha256']
    exposed = json.loads((root / 'private/development_exposure.json').read_text())['text_original']
    validate_partitions(canonical, root / 'private/processed_v2', source, exposed)
    validate_tts_rows(rows, canonical, source)
    eligible = [row for row in rows if row['tts_partition'] == 'train']
    voices = sorted({row['voice_id'] for row in eligible})
    if not voices:
        raise ValueError('No consent-scoped training voice groups')
    config = TTSConfig()
    write_json(root / 'tts_status.json', {'phase': 'loading_pinned_tts_base', 'training_complete': False})
    torch.manual_seed(42)
    model, processor = load_tts(config, training_characters(rows))
    output = root / 'private/tts_pilot_adapter_v3'
    if output.exists():
        raise ValueError('Existing diagnostic adapter preserved; choose a fresh run')
    voice_index = {voice: index for index, voice in enumerate(voices)}
    selected = [min((row for row in eligible if row['voice_id'] == voice),
                    key=lambda row: (row['duration_seconds'], row['id'])) for voice in voices]
    features = []
    processed = root / 'private/processed_v2'
    for row in selected:
        path = processed / row['audio_path']
        if not path.resolve().is_relative_to(processed.resolve()) or path.is_symlink():
            raise ValueError('TTS canonical path is unsafe')
        from balvoice.datasets.intake import digest_file
        if digest_file(path) != row['canonical_file_sha256']:
            raise ValueError('TTS canonical audio integrity failure')
        audio = decode_audio(path)
        example = processor(text=normalize_text(row['text_original']), audio_target=audio.samples,
                            sampling_rate=16000, return_attention_mask=False)
        if processor.tokenizer.unk_token_id in example['input_ids']:
            raise ValueError('Training text contains unknown TTS tokens')
        features.append({'input_ids': example['input_ids'], 'labels': np.asarray(example['labels'][0]),
                         'voice_index': voice_index[row['voice_id']]})
    add_tts_lora(model)
    speaker_vectors = torch.nn.Parameter(torch.randn(len(voices), model.config.speaker_embedding_dim))
    trainable = [p for p in model.parameters() if p.requires_grad] + [speaker_vectors]
    optimizer = torch.optim.AdamW(trainable, lr=.0002)
    losses, timings = [], []
    model.train()
    for step in range(12):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        batch = collate_tts(processor, features, speaker_vectors, model.config.reduction_factor)
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise ValueError('Non-finite TTS training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        losses.append(loss.item())
        timings.append(time.monotonic() - start)
        write_json(root / 'tts_status.json', {'phase': 'diagnostic_updates', 'optimizer_updates': step + 1,
                                            'loss': losses[-1], 'training_complete': False})
    model.eval()
    comparison_rng = torch.get_rng_state()
    with torch.no_grad():
        batch = collate_tts(processor, features, speaker_vectors, model.config.reduction_factor)
        before = model(**batch).loss.item()
    save_tts_adapter(model, output)
    processor.save_pretrained(output)
    save_file({'speaker_vectors': speaker_vectors.detach()}, output / 'speaker_vectors.safetensors')
    identity = config_digest({'tts': asdict(config), 'voice_ids': voices,
                               'record_ids': [row['id'] for row in selected]})
    checkpoint = save_tts_checkpoint(model, processor, speaker_vectors, optimizer,
        TrainingState(optimizer_updates=len(losses), examples_seen=len(losses) * len(features)),
        identity, root / 'private/tts_pilot_checkpoints_v3')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    expected_loss = model(**collate_tts(processor, features, speaker_vectors, model.config.reduction_factor)).loss
    expected_loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.)
    optimizer.step()
    expected_weights = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    expected_voices = speaker_vectors.detach().clone()
    del optimizer, trainable, model
    reloaded, processor = load_tts(config, adapter=checkpoint, trainable=True)
    vectors = torch.nn.Parameter(load_file(checkpoint / 'speaker_vectors.safetensors')['speaker_vectors'])
    reloaded.eval()
    torch.set_rng_state(comparison_rng)
    with torch.no_grad():
        actual = reloaded(**collate_tts(processor, features, vectors, reloaded.config.reduction_factor)).loss.item()
    if not np.isclose(before, actual, rtol=1e-5, atol=1e-5):
        raise ValueError('TTS adapter reload changed seeded inference loss')
    resumed_trainable = [p for p in reloaded.parameters() if p.requires_grad] + [vectors]
    resumed_optimizer = torch.optim.AdamW(resumed_trainable, lr=.0002)
    restored_state = restore_tts_optimizer(resumed_optimizer, vectors, checkpoint, identity)
    if restored_state.optimizer_updates != len(losses):
        raise ValueError('TTS optimizer update cursor did not resume exactly')
    reloaded.train()
    resumed_optimizer.zero_grad(set_to_none=True)
    resumed_loss = reloaded(**collate_tts(processor, features, vectors, reloaded.config.reduction_factor)).loss
    if not np.isclose(resumed_loss.item(), expected_loss.item(), rtol=1e-5, atol=1e-5):
        raise ValueError('TTS optimizer/RNG replay changed next training loss')
    resumed_loss.backward()
    torch.nn.utils.clip_grad_norm_(resumed_trainable, 1.)
    resumed_optimizer.step()
    for name, value in reloaded.named_parameters():
        if value.requires_grad and not torch.allclose(value, expected_weights[name], rtol=1e-5, atol=1e-5):
            raise ValueError('TTS resumed parameter update differs from uninterrupted update')
    if not torch.allclose(vectors, expected_voices, rtol=1e-5, atol=1e-5):
        raise ValueError('TTS voice-vector optimizer state did not resume exactly')
    # SpeechT5's speech decoder prenet may intentionally retain inference dropout.
    # Seed comparisons must use the same generator state before each forward.
    # The full synthesis check is separate; never call this MOS/intelligibility.
    report = {'config': asdict(config), 'purpose': 'training_development_diagnostic_not_quality_benchmark',
              'voices': len(voices), 'training_records_used': len(features), 'optimizer_updates': len(losses),
              'losses': losses, 'mean_update_seconds': float(np.mean(timings)),
              'saved_adapter_loss': before, 'reloaded_adapter_loss': actual,
              'adapter_reload_pass': True, 'full_training_complete': False,
              'optimizer_rng_and_voice_resume_pass': True, 'extra_resume_verification_updates': 1,
              'native_mos': None, 'latin_speech_validated': False, 'synthetic_audio_quality_validated': False}
    write_json(root / 'tts_probe_report.json', report)
    write_json(root / 'tts_status.json', {'phase': 'diagnostic_complete', 'optimizer_updates': len(losses),
                                        'training_complete': False, 'public_release_ready': False})


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        write_json(Path(sys.argv[1]) / 'tts_status.json', {'phase': 'failed', 'error_type': type(exc).__name__,
                                                        'error': str(exc)[:500], 'training_complete': False})
        raise
