"""Real Torch/SpeechT5 export tests, run on the Linux server."""
import os

import pytest


@pytest.mark.skipif(os.environ.get('BALVOICE_REAL_MODEL_TEST') != '1', reason='Torch tests run on server')
def test_tts_extended_embedding_and_lora_save_reload_exactly(tmp_path):
    import copy
    import torch
    from transformers import SpeechT5Config, SpeechT5ForTextToSpeech
    from balvoice.tts.model import add_tts_lora, save_tts_adapter

    config = SpeechT5Config(hidden_size=32, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2,
                           encoder_ffn_dim=64, decoder_ffn_dim=64, vocab_size=30,
                           speaker_embedding_dim=8, speech_decoder_prenet_units=16,
                           speech_decoder_postnet_units=16)
    torch.manual_seed(42)
    model = SpeechT5ForTextToSpeech(copy.deepcopy(config))
    model.resize_token_embeddings(31, mean_resizing=False)
    add_tts_lora(model, rank=2)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=.001)
    inputs = torch.tensor([[3, 30, 2]])
    labels = torch.randn(1, 8, 80)
    vectors = torch.nn.functional.normalize(torch.randn(1, 8), dim=-1)
    model.train()
    model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels, speaker_embeddings=vectors).loss.backward()
    optimizer.step()
    model.eval()
    torch.manual_seed(73)
    with torch.no_grad():
        expected = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels, speaker_embeddings=vectors).loss.item()
    save_tts_adapter(model, tmp_path)
    assert (tmp_path / 'adapter_model.safetensors').stat().st_size > 100
    torch.manual_seed(42)
    restored = SpeechT5ForTextToSpeech(copy.deepcopy(config))
    restored.resize_token_embeddings(31, mean_resizing=False)
    restored.load_adapter(str(tmp_path), adapter_name='balvoice_tts')
    restored.eval()
    torch.manual_seed(73)
    with torch.no_grad():
        actual = restored(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels, speaker_embeddings=vectors).loss.item()
    assert abs(actual - expected) < 1e-5


@pytest.mark.skipif(os.environ.get('BALVOICE_REAL_MODEL_TEST') != '1', reason='Torch tests run on server')
def test_real_tts_features_are_cached_without_reencoding_or_silent_unknown_training_text(tmp_path):
    import hashlib
    import wave
    import numpy as np
    from transformers import SpeechT5Processor
    from balvoice.tts.features import TTSExamples

    rate = 16000
    samples = .2 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    path = tmp_path / 'signal.wav'
    with wave.open(str(path), 'wb') as handle:
        handle.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        handle.writeframes((samples * 32767).astype('<i2').tobytes())
    row = dict(id='example', audio_path=path.name, text_original='a', tts_partition='train',
               voice_id='voice_01', canonical_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    processor = SpeechT5Processor.from_pretrained('microsoft/speecht5_tts',
                      revision='30fcde30f19b87502b8435427b5f5068e401d5f6', trust_remote_code=False)
    dataset = TTSExamples([row], tmp_path, processor, 'pinned-test', ['voice_01'], tmp_path / 'cache')
    first = dataset.get('example')
    assert first['labels'].shape[1] == 80 and 50 <= len(first['labels']) <= 70
    assert first['voice_index'] == 0
    cached = next((tmp_path / 'cache').glob('*.npy'))
    modified = cached.stat().st_mtime_ns
    assert np.array_equal(first['labels'], dataset.get('example')['labels'])
    assert cached.stat().st_mtime_ns == modified
    import torch
    batch = dataset.batch(['example'], torch.ones(1, 8), reduction_factor=2)
    assert batch['labels'].shape[1] % 2 == 0 and batch['speaker_embeddings'].shape == (1, 8)
    assert 'decoder_attention_mask' not in batch
    with pytest.raises(ValueError, match='unknown'):
        TTSExamples([dict(row, text_original='你')], tmp_path, processor, 'pinned-test', ['voice_01'], tmp_path / 'other')
