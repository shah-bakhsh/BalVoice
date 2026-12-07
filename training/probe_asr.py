"""Real source-audio diagnostic, not a held-out quality benchmark."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch

from balvoice.asr.model import ASRConfig, add_lora, load_asr, transcribe
from balvoice.audio.decode import decode_audio
from balvoice.audio.quality import analyze_audio
from balvoice.datasets.intake import write_json
from balvoice.text.normalize import normalize_text


def main(root):
    root = Path(root)
    work = root / 'private/pilot'
    work.mkdir(exist_ok=True, mode=0o700)
    with zipfile.ZipFile(root / 'private/pilot.zip') as archive:
        for member in archive.infolist():
            assert '/' not in member.filename and '\\' not in member.filename
            assert member.file_size < 512 * 1024
        archive.extractall(work)
    rows = [json.loads(line) for line in (work / 'pilot.jsonl').read_text().splitlines()]
    started = time.monotonic()
    write_json(root / 'probe_status.json', {'phase': 'loading_official_base', 'purpose': 'development_only'})
    config = ASRConfig()
    model, processor = load_asr(config)
    load_seconds = time.monotonic() - started
    audio = []
    for row in rows:
        decoded = decode_audio(work / row['pilot_audio'])
        quality = analyze_audio(decoded.samples, 16000)
        assert quality['eligible'] and not decoded.capped
        text = normalize_text(row['text_original'])
        tokens = processor.tokenizer(text, add_special_tokens=False).input_ids
        assert processor.tokenizer.decode(tokens) == text
        audio.append(decoded.samples)
    roundtrip_samples = ['بلوچی ءَ زبان', 'Balóči š ŋ á']
    for text in roundtrip_samples:
        assert processor.tokenizer.decode(processor.tokenizer(text, add_special_tokens=False).input_ids) == text
    report = {'purpose': 'training_development_diagnostic_not_benchmark', 'config': asdict(config),
              'load_seconds': load_seconds, 'decoded_source_records': len(rows),
              'tokenizer_roundtrips_passed': len(rows) + len(roundtrip_samples),
              'parameter_count': sum(p.numel() for p in model.parameters()),
              'whisper_has_balochi_language_token': False}
    started = time.monotonic()
    base_output = transcribe(model, processor, audio[0], config)
    report['base_inference_seconds'] = time.monotonic() - started
    (work / 'base_output.json').write_text(json.dumps(base_output, ensure_ascii=False))
    write_json(root / 'probe_status.json', {'phase': 'real_training_updates', 'base_inference_seconds': report['base_inference_seconds']})
    add_lora(model)
    report['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    features = [processor.feature_extractor(values, sampling_rate=16000, return_tensors='pt').input_features for values in audio[:2]]
    labels = [torch.tensor([processor.tokenizer(normalize_text(row['text_original'])).input_ids[1:]]) for row in rows[:2]]
    losses = []
    elapsed = []
    torch.manual_seed(42)
    model.train()
    for step in range(16):
        started = time.monotonic()
        index = step % 2
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_features=features[index], labels=labels[index]).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        optimizer.step()
        losses.append(loss.item())
        elapsed.append(time.monotonic() - started)
        write_json(root / 'probe_status.json', {'phase': 'real_training_updates', 'optimizer_updates': step + 1,
                                              'loss': losses[-1], 'seconds_per_update': elapsed[-1]})
    model.eval()
    with torch.no_grad():
        before = model(input_features=features[0], labels=labels[0]).loss.item()
    output = root / 'private/pilot_adapter'
    model.save_pretrained(output, safe_serialization=True)
    processor.save_pretrained(output)
    assert (output / 'adapter_model.safetensors').is_file()
    del optimizer, model
    model, _ = load_asr(config, output)
    model.eval()
    with torch.no_grad():
        after = model(input_features=features[0], labels=labels[0]).loss.item()
    assert abs(after - before) < 1e-5
    report.update(optimizer_updates=len(losses), losses=losses,
                  mean_seconds_per_update=float(np.mean(elapsed)), median_seconds_per_update=float(np.median(elapsed)),
                  initial_two_update_mean_loss=float(np.mean(losses[:2])), final_two_update_mean_loss=float(np.mean(losses[-2:])),
                  adapter_reload_loss_before=before, adapter_reload_loss_after=after,
                  adapter_reload_pass=True, full_training_complete=False)
    write_json(root / 'probe_report.json', report)
    write_json(root / 'probe_status.json', {'phase': 'complete', 'optimizer_updates': len(losses), 'adapter_reload_pass': True})


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        write_json(Path(sys.argv[1]) / 'probe_status.json', {'phase': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
        raise
