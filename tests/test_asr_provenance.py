from balvoice.asr.provenance import feature_recipe, training_code_hashes


def test_asr_feature_cache_changes_with_extractor_runtime_and_decoder_recipe():
    original = feature_recipe('a' * 40, {'sampling_rate':16000}, {'decode.py':'one'}, {'torch':'one'})
    assert original != feature_recipe('a' * 40, {'sampling_rate':8000}, {'decode.py':'one'}, {'torch':'one'})
    assert original != feature_recipe('a' * 40, {'sampling_rate':16000}, {'decode.py':'two'}, {'torch':'one'})
    assert original != feature_recipe('a' * 40, {'sampling_rate':16000}, {'decode.py':'one'}, {'torch':'two'})


def test_asr_training_identity_covers_shared_preprocessing_and_metrics(tmp_path):
    paths = ['training/train_asr.py', 'src/balvoice/asr/data.py', 'src/balvoice/asr/model.py',
             'src/balvoice/asr/state.py', 'src/balvoice/asr/provenance.py',
             'src/balvoice/text/normalize.py', 'src/balvoice/audio/decode.py',
             'src/balvoice/datasets/preflight.py', 'src/balvoice/datasets/intake.py',
             'src/balvoice/evaluation/asr.py']
    for name in paths:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('original')
    before = training_code_hashes(tmp_path)
    assert set(paths).issubset(before)
    (tmp_path / 'src/balvoice/text/normalize.py').write_text('changed')
    assert training_code_hashes(tmp_path) != before
