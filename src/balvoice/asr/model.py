from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class ASRConfig:
    base_model: str = 'openai/whisper-tiny'
    revision: str = '169d4a4341b33bc18d8881c4b69c2e104e1cc0af'
    language: str | None = 'ur'
    device: str = 'cpu'
    max_new_tokens: int = 192
    cpu_threads: int = 4

    def __post_init__(self):
        if not re.fullmatch('[a-f0-9]{40}', self.revision):
            raise ValueError('A fixed full model revision is required')
        if self.language not in {None, 'ur', 'fa', 'en'}:
            raise ValueError('Unsupported language conditioning; Whisper has no Balochi token')
        if not 8 <= self.max_new_tokens <= 440:
            raise ValueError('Invalid generation limit')
        if self.device not in {'cpu', 'cuda:0', 'cuda:1'} or not 1 <= self.cpu_threads <= 8:
            raise ValueError('Invalid device/thread configuration')


def load_asr(config, adapter=None, trainable=False):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.set_num_threads(config.cpu_threads)
    processor = WhisperProcessor.from_pretrained(config.base_model, revision=config.revision,
                                               trust_remote_code=False, clean_up_tokenization_spaces=False)
    processor.tokenizer.set_prefix_tokens(language=config.language, task='transcribe', predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(
        config.base_model, revision=config.revision, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, attn_implementation='eager')
    if adapter is not None:
        path = Path(adapter)
        if not (path / 'adapter_model.safetensors').is_file():
            raise ValueError('Expected a local safetensors adapter')
        model.load_adapter(str(path), adapter_name='balvoice', is_trainable=trainable)
    model.to(config.device)
    model.generation_config.language = config.language
    model.generation_config.task = 'transcribe'
    model.generation_config.forced_decoder_ids = None
    return model, processor


def add_lora(model, rank=16):
    from peft import LoraConfig
    config = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=.05,
                        target_modules=['q_proj', 'v_proj'], bias='none',
                        base_model_name_or_path=model.config.name_or_path)
    # Native speech-model integration avoids a text seq2seq wrapper injecting
    # unsupported input_ids into Whisper's input_features forward method.
    model.add_adapter(config, adapter_name='balvoice')
    return model


def transcribe(model, processor, samples, config):
    import torch
    features = processor.feature_extractor(samples, sampling_rate=16000, return_tensors='pt',
                                           return_attention_mask=True)
    model.eval()
    with torch.inference_mode():
        generated = model.generate(
            input_features=features.input_features.to(config.device),
            attention_mask=features.attention_mask.to(config.device),
            max_new_tokens=config.max_new_tokens, do_sample=False,
            language=config.language, task='transcribe', return_timestamps=False)
    tokens = generated[0].tolist()
    return {'text': processor.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            'generated_tokens': len(tokens), 'generation_capped': len(tokens) >= config.max_new_tokens,
            'conditioning_language': config.language, 'language_detection_is_balochi_validation': False}
