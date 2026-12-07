import pytest

from balvoice.text.normalize import inspect_script, normalize_text


def test_preserve_balochi_letters_joiners_and_latin_accents():
    original = '  ي ك ء ہ ھ ں\u200c  a\u0301 š ŋ  '
    assert normalize_text(original) == 'ي ك ء ہ ھ ں\u200c á š ŋ'
    assert normalize_text(original, 'arabic_compat') == 'ی ک ء ہ ھ ں\u200c á š ŋ'


def test_whitespace_controls_and_explicit_profile():
    assert normalize_text('a\t\nb\x00\u202ec') == 'a bc'
    with pytest.raises(ValueError, match='profile'):
        normalize_text('text', 'invented')


def test_script_counts_only_letters_not_punctuation_or_arabic_digits():
    assert inspect_script('١٢، 42!')['script'] == 'none'
    assert inspect_script('بلوچی')['script'] == 'arabic'
    assert inspect_script('Balóči')['script'] == 'latin'
    assert inspect_script('بلوچی Balóči')['script'] == 'mixed'

