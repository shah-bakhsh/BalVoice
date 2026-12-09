"""Versioned fingerprints for future ASR training and feature-cache recipes."""
import importlib.metadata
import platform
from pathlib import Path

from balvoice.asr.state import config_digest
from balvoice.datasets.intake import digest_file


def feature_recipe(revision, extractor, code, runtime):
    return config_digest({'policy': 'asr-feature-v2', 'base_revision': revision,
                          'extractor': extractor, 'code': code, 'runtime': runtime})


def training_code_hashes(package):
    package = Path(package)
    names = ['training/train_asr.py', 'src/balvoice/asr/data.py', 'src/balvoice/asr/model.py',
             'src/balvoice/asr/state.py', 'src/balvoice/asr/provenance.py',
             'src/balvoice/text/normalize.py', 'src/balvoice/audio/decode.py',
             'src/balvoice/datasets/preflight.py', 'src/balvoice/datasets/intake.py',
             'src/balvoice/evaluation/asr.py']
    return {name: digest_file(package / name) for name in names}


def runtime_versions():
    return dict(python=platform.python_version(), **{name: importlib.metadata.version(name)
        for name in ['torch', 'transformers', 'peft', 'accelerate', 'numpy', 'scipy', 'tokenizers', 'safetensors']})


def current_feature_recipe(extractor, revision):
    package = Path(__file__).parents[1]
    paths = [Path(__file__), Path(__file__).with_name('data.py'),
             package / 'audio/decode.py', package / 'text/normalize.py']
    return feature_recipe(revision, extractor.to_dict(),
                          {str(path.relative_to(package)): digest_file(path) for path in paths},
                          runtime_versions())
