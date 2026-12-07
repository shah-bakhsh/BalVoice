import pytest

from balvoice.asr.model import ASRConfig


def test_fixed_revision_and_supported_whisper_language_conditioning():
    config = ASRConfig()
    assert len(config.revision) == 40 and config.base_model == 'openai/whisper-tiny'
    assert config.language == 'ur' and config.device == 'cpu'
    with pytest.raises(ValueError, match='language'):
        ASRConfig(language='bal')
    with pytest.raises(ValueError, match='revision'):
        ASRConfig(revision='main')
    with pytest.raises(ValueError, match='generation'):
        ASRConfig(max_new_tokens=9999)
