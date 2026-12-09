"""Standalone inference for a downloaded BalVoice adapter; no remote code."""
import argparse
import json
from pathlib import Path
import subprocess
import unicodedata
import wave

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import (SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor,
                          WhisperForConditionalGeneration, WhisperProcessor)


def load(folder):
    folder = Path(folder)
    release = json.loads((folder / 'release.json').read_text())
    config = release['model_config']
    torch.set_num_threads(config.get('cpu_threads', 4))
    if release['kind'] == 'asr':
        processor = WhisperProcessor.from_pretrained(folder, trust_remote_code=False)
        model = WhisperForConditionalGeneration.from_pretrained(config['base_model'], revision=config['revision'],
            trust_remote_code=False, use_safetensors=True, dtype=torch.float32, attn_implementation='eager')
        processor.tokenizer.set_prefix_tokens(language=config['language'], task='transcribe', predict_timestamps=False)
        model.generation_config.language = config['language']
        model.generation_config.task = 'transcribe'
        model.generation_config.forced_decoder_ids = None
        model.load_adapter(str(folder), adapter_name='balvoice', is_trainable=False)
    else:
        processor = SpeechT5Processor.from_pretrained(folder, trust_remote_code=False)
        model = SpeechT5ForTextToSpeech.from_pretrained(config['base_model'], revision=config['revision'],
            trust_remote_code=False, use_safetensors=False, weights_only=True, dtype=torch.float32)
        if ' ' not in processor.tokenizer.get_added_vocab():
            raise ValueError('Unsupported legacy tokenizer')
        if model.get_input_embeddings().num_embeddings != len(processor.tokenizer):
            model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
        model.load_adapter(str(folder), adapter_name='balvoice_tts', is_trainable=False)
        model.config.use_cache = False
    return model.eval(), processor, release


def recognize(model, processor, release, audio):
    audio = Path(audio).resolve()
    if not audio.is_file() or not 0 < audio.stat().st_size <= 25 * 1024 * 1024:
        raise ValueError('Expected a nonempty audio file up to 25 MiB')
    result = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror',
        '-threads', '1', '-i', str(audio), '-vn', '-ac', '1', '-ar', '16000', '-t', '30.01',
        '-f', 'f32le', 'pipe:1'], capture_output=True, timeout=45, check=True)
    samples = np.frombuffer(result.stdout, dtype='<f4').copy()
    if not 0 < len(samples) <= 30 * 16000 or not np.isfinite(samples).all():
        raise ValueError('Expected finite audio of at most 30 seconds; split longer recordings first')
    features = processor.feature_extractor(samples, sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
    config = release['model_config']
    with torch.inference_mode():
        tokens = model.generate(input_features=features.input_features, attention_mask=features.attention_mask,
            language=config['language'], task='transcribe', max_new_tokens=config['max_new_tokens'],
            do_sample=False, return_timestamps=False)[0]
    return {'text': processor.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            'generated_tokens': len(tokens), 'generation_capped': len(tokens) >= config['max_new_tokens']}


def synthesize(model, processor, release, folder, text, voice, output):
    config = release['model_config']
    text = ''.join(char for char in unicodedata.normalize('NFC', text)
                   if not unicodedata.category(char).startswith('C') or char in '\u200c\u200d' or char.isspace())
    text = ' '.join(text.split())
    if not 1 <= len(text) <= config['max_text_characters'] or voice not in release['voice_ids']:
        raise ValueError('Invalid text length or voice ID')
    inputs = processor(text=text, return_tensors='pt')
    if (inputs.input_ids == processor.tokenizer.unk_token_id).any():
        raise ValueError('Input contains characters outside the trained tokenizer')
    vectors = load_file(Path(folder) / 'speaker_vectors.safetensors')['speaker_vectors']
    speaker = torch.nn.functional.normalize(vectors[release['voice_ids'].index(voice)].unsqueeze(0), dim=-1)
    vocoder = SpeechT5HifiGan.from_pretrained(config['vocoder_model'], revision=config['vocoder_revision'],
        use_safetensors=False, weights_only=True, trust_remote_code=False, dtype=torch.float32).eval()
    ratio = min(20., int(15000 / processor.feature_extractor.hop_length) / inputs.input_ids.shape[1])
    torch.manual_seed(700042)
    with torch.inference_mode():
        audio = model.generate_speech(inputs.input_ids, speaker, attention_mask=inputs.attention_mask,
            minlenratio=0., maxlenratio=ratio, vocoder=vocoder).cpu().numpy()
    if audio.ndim != 1 or not 0 < len(audio) <= 15 * 16000 + 1024 or not np.isfinite(audio).all():
        raise ValueError('Invalid or excessive synthesized audio')
    with wave.open(str(output), 'wb') as handle:
        handle.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        handle.writeframes(np.clip(np.rint(audio * 32768), -32768, 32767).astype('<i2').tobytes())
    return {'samples': len(audio), 'sampling_rate': 16000, 'voice_id': voice,
            'intelligibility_validated': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--audio', type=Path)
    parser.add_argument('--text')
    parser.add_argument('--voice', default='voice_01')
    parser.add_argument('--output', type=Path, default=Path('speech.wav'))
    args = parser.parse_args()
    model, processor, release = load(args.folder)
    if release['kind'] == 'asr':
        if args.audio is None:
            parser.error('--audio is required for ASR')
        result = recognize(model, processor, release, args.audio)
    else:
        if args.text is None:
            parser.error('--text is required for TTS')
        result = synthesize(model, processor, release, args.folder, args.text, args.voice, args.output)
    print(json.dumps(result, ensure_ascii=False))
