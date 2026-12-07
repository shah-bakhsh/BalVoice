"""Opt-in real model test. Requires server RAM and official HF model download."""
import os

import pytest


@pytest.mark.skipif(os.environ.get('BALVOICE_REAL_MODEL_TEST') != '1', reason='real model runs on Linux server')
def test_real_whisper_gradient_update_and_safetensors_reload(tmp_path):
    import torch
    from balvoice.asr.model import ASRConfig, add_lora, load_asr
    from balvoice.asr.state import TrainingState, restore_optimizer, save_checkpoint
    model, processor = load_asr(ASRConfig())
    add_lora(model)
    audio = torch.zeros(16000).numpy()
    features = processor.feature_extractor(audio, sampling_rate=16000, return_tensors='pt').input_features
    labels = torch.tensor([processor.tokenizer('بلوچی').input_ids[1:]])
    model.eval()
    with torch.no_grad():
        before = model(input_features=features, labels=labels).loss.item()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    model.train()
    loss = model(input_features=features, labels=labels).loss
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        after = model(input_features=features, labels=labels).loss.item()
    assert before != after and torch.isfinite(loss)
    model.save_pretrained(tmp_path, safe_serialization=True)
    assert (tmp_path / 'adapter_model.safetensors').exists()
    reloaded, _ = load_asr(ASRConfig(), adapter=tmp_path)
    reloaded.eval()
    with torch.no_grad():
        actual = reloaded(input_features=features, labels=labels).loss.item()
    assert abs(actual - after) < 1e-5
    checkpoint = save_checkpoint(model, optimizer, TrainingState(optimizer_updates=1), 'test-config', tmp_path / 'checkpoints')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    expected_loss = model(input_features=features, labels=labels).loss
    expected_loss.backward()
    optimizer.step()
    expected = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    resumed, _ = load_asr(ASRConfig(), adapter=checkpoint, trainable=True)
    resumed_optimizer = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad], lr=.001)
    state = restore_optimizer(resumed_optimizer, checkpoint, 'test-config')
    assert state.optimizer_updates == 1
    resumed.train()
    resumed_optimizer.zero_grad(set_to_none=True)
    resumed_loss = resumed(input_features=features, labels=labels).loss
    assert abs(resumed_loss.item() - expected_loss.item()) < 1e-5
    resumed_loss.backward()
    resumed_optimizer.step()
    for name, value in resumed.named_parameters():
        if value.requires_grad:
            assert torch.allclose(value, expected[name], atol=1e-6)
