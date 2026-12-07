import pytest

from balvoice.tts.model import TTSConfig, training_characters


def test_tts_is_pinned_and_has_bounded_generation():
    config = TTSConfig()
    assert len(config.revision) == 40 and len(config.vocoder_revision) == 40
    assert config.base_model == 'microsoft/speecht5_tts'
    with pytest.raises(ValueError, match='revision'):
        TTSConfig(revision='main')
    with pytest.raises(ValueError, match='generation'):
        TTSConfig(max_text_characters=10000)


def test_character_inventory_uses_only_training_references():
    rows = [{'text_original': 'بلوچی آ', 'tts_partition': 'train'},
            {'text_original': 'Z ẓ', 'tts_partition': 'test'}]
    characters = training_characters(rows)
    assert 'آ' in characters and 'Z' not in characters and 'ẓ' not in characters
