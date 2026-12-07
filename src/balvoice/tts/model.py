"""Pinned SpeechT5 adaptation with a preserved, extended character inventory."""
from dataclasses import dataclass
from pathlib import Path
import re

from balvoice.text.normalize import normalize_text


@dataclass(frozen=True)
class TTSConfig:
    base_model: str = 'microsoft/speecht5_tts'
    revision: str = '30fcde30f19b87502b8435427b5f5068e401d5f6'
    vocoder_model: str = 'microsoft/speecht5_hifigan'
    vocoder_revision: str = 'bb6f429406e86a9992357a972c0698b22043307d'
    max_text_characters: int = 300
    cpu_threads: int = 4

    def __post_init__(self):
        if not all(re.fullmatch('[a-f0-9]{40}', value) for value in [self.revision, self.vocoder_revision]):
            raise ValueError('Fixed full TTS/vocoder revisions are required')
        if not 1 <= self.max_text_characters <= 600 or not 1 <= self.cpu_threads <= 8:
            raise ValueError('Invalid TTS generation/thread bounds')


def training_characters(rows):
    return sorted({char for row in rows if row['tts_partition'] == 'train'
                   for char in normalize_text(row['text_original']) if not char.isspace()})


def load_tts(config, characters=(), adapter=None, trainable=False):
    import torch
    from tokenizers import AddedToken
    from transformers import SpeechT5ForTextToSpeech, SpeechT5Processor
    torch.set_num_threads(config.cpu_threads)
    processor = SpeechT5Processor.from_pretrained(str(adapter) if adapter else config.base_model,
                        **({} if adapter else {'revision': config.revision}), trust_remote_code=False)
    # These official, revision-pinned bases currently provide a tensor .bin file,
    # not safetensors. Use the restricted modern Torch loader, never arbitrary
    # third-party pickle code. All newly trained adapters are safetensors.
    model = SpeechT5ForTextToSpeech.from_pretrained(config.base_model, revision=config.revision,
                trust_remote_code=False, use_safetensors=False, weights_only=True, dtype=torch.float32)
    if not adapter:
        missing = [char for char in characters if char not in processor.tokenizer.get_vocab()]
        processor.tokenizer.add_tokens([AddedToken(char, normalized=False) for char in missing])
    if len(processor.tokenizer) != model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    model.config.use_cache = False
    if adapter:
        if not (Path(adapter) / 'adapter_model.safetensors').is_file():
            raise ValueError('Expected a local TTS safetensors adapter')
        model.load_adapter(str(adapter), adapter_name='balvoice_tts', is_trainable=trainable)
    return model, processor


def add_tts_lora(model, rank=16):
    from peft import LoraConfig
    embedding = model.get_input_embeddings()
    names = [name for name, module in model.named_modules() if module is embedding]
    if len(names) != 1:
        raise ValueError('Could not identify the text embedding for export')
    config = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=.05,
                        target_modules=['q_proj', 'v_proj'], modules_to_save=names,
                        bias='none', base_model_name_or_path=model.config.name_or_path)
    model.add_adapter(config, adapter_name='balvoice_tts')
    return model


def collate_tts(processor, features, speaker_vectors, reduction_factor=2):
    import torch
    batch = processor.pad(input_ids=[{'input_ids': row['input_ids']} for row in features],
                          labels=[{'input_values': row['labels']} for row in features], return_tensors='pt')
    mask = batch.pop('decoder_attention_mask')
    batch['labels'] = batch['labels'].masked_fill(mask.unsqueeze(-1).ne(1), -100)
    longest = max(len(row['labels']) - len(row['labels']) % reduction_factor for row in features)
    if longest <= 0:
        raise ValueError('TTS target is too short')
    batch['labels'] = batch['labels'][:, :longest]
    voice_ids = torch.tensor([row['voice_index'] for row in features], dtype=torch.long)
    batch['speaker_embeddings'] = torch.nn.functional.normalize(speaker_vectors[voice_ids], dim=-1)
    return batch
