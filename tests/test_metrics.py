import pytest

from balvoice.evaluation.asr import score_asr


def test_strict_edits_include_failed_empty_and_repeated_outputs():
    result = score_asr(['one two', 'three', ''], ['one too extra', '', 'noise'])
    assert result['records'] == 3
    assert result['word_edits'] == {'substitutions': 1, 'deletions': 1, 'insertions': 2}
    assert result['wer'] == 4 / 3
    assert result['empty_predictions'] == 1
    assert result['nonempty_outputs_on_empty_reference'] == 1


def test_strict_script_variants_remain_errors_with_separate_compat_score():
    result = score_asr(['كي'], ['کی'])
    assert result['cer'] == 1
    assert result['arabic_compat']['cer'] == 0


def test_unicode_nfc_is_not_counted_as_a_recognition_error():
    assert score_asr(['á š'], ['a\u0301 š'])['cer'] == 0


def test_missing_predictions_are_not_silently_dropped():
    with pytest.raises(ValueError, match='coverage'):
        score_asr(['a', 'b'], ['a'])
    with pytest.raises(ValueError, match='empty evaluation'):
        score_asr([], [])


def test_zero_reference_denominators_report_undefined_not_perfect():
    result = score_asr([''], ['noise'])
    assert result['wer'] is None and result['cer'] is None
    assert result['word_edits']['insertions'] == 1
