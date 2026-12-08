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
    tokenizer_policy: str = 'explicit-space-v2'

    def __post_init__(self):
        if not all(re.fullmatch('[a-f0-9]{40}', value) for value in [self.revision, self.vocoder_revision]):
            raise ValueError('Fixed full TTS/vocoder revisions are required')
        if not 1 <= self.max_text_characters <= 600 or not 1 <= self.cpu_threads <= 8:
            raise ValueError('Invalid TTS generation/thread bounds')
        if self.tokenizer_policy != 'explicit-space-v2':
            raise ValueError('Unsupported TTS tokenizer policy')


def training_characters(rows):
    return sorted({char for row in rows if row['tts_partition'] == 'train'
                   for char in normalize_text(row['text_original']) if not char.isspace()})


def extend_tts_tokenizer(tokenizer, characters):
    from tokenizers import AddedToken
    # SentencePiece drops a whitespace-only fragment between added Arabic-letter
    # tokens. Preserve a literal space as an input token, independent of SP.
    wanted = [' '] + sorted(set(characters) - {' '})
    tokenizer.add_tokens([AddedToken(char, normalized=False, lstrip=False, rstrip=False)
                          for char in wanted if char not in tokenizer.get_added_vocab()
                          and (char == ' ' or char not in tokenizer.get_vocab())])
    if ' ' not in tokenizer.get_added_vocab():
        raise ValueError('TTS tokenizer failed to preserve explicit word boundaries')


def load_tts(config, characters=(), adapter=None, trainable=False):
    import torch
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
        extend_tts_tokenizer(processor.tokenizer, characters)
    elif ' ' not in processor.tokenizer.get_added_vocab():
        raise ValueError('Legacy TTS tokenizer loses word boundaries; retraining is required')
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
    postnets = [name for name, _ in model.named_modules() if name == 'speech_decoder_postnet']
    if len(postnets) != 1:
        raise ValueError('Could not identify the acoustic postnet for export')
    config = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=.05,
                        target_modules=['q_proj', 'v_proj'], modules_to_save=names + postnets,
                        bias='none', base_model_name_or_path=model.config.name_or_path)
    model.add_adapter(config, adapter_name='balvoice_tts')
    return model


def save_tts_adapter(model, output, adapter_name='balvoice_tts'):
    """Export canonical PEFT tensors, including new letters and postnet buffers.

    SpeechT5 exposes an embedding alias through get_input_embeddings(). Automatic
    embedding discovery adds that alias and the frozen original copy to the
    modules_to_save tensor, breaking native safetensors saving. The configured
    modules_to_save already contain every trained embedding/postnet value.
    """
    import copy
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(model, adapter_name=adapter_name, save_embedding_layers=False)
    if not state or not any('embed_tokens' in name for name in state) or not any('speech_decoder_postnet' in name for name in state):
        raise ValueError('TTS export is missing trained text/acoustic modules')
    # Match the native Transformers adapter format. Clones remove shared storage
    # aliases without dropping any canonical tensor names or using pickle.
    tensors = {'base_model.model.' + name: value.detach().cpu().contiguous().clone()
               for name, value in state.items()}
    save_file(tensors, output / 'adapter_model.safetensors', metadata={'format': 'pt'})
    config = copy.deepcopy(model.peft_config[adapter_name])
    config.inference_mode = True
    config.revision = getattr(model.config, '_commit_hash', None)
    config.save_pretrained(output)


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
