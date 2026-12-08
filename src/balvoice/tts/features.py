"""Validated paired targets with reusable, integrity-checked mel caches."""
import hashlib
import json
import importlib.metadata
import platform
from pathlib import Path

import numpy as np

from balvoice.audio.decode import decode_audio
from balvoice.asr.state import config_digest
from balvoice.datasets.intake import digest_file, write_json
from balvoice.text.normalize import normalize_text
from balvoice.tts.model import collate_tts


class TTSExamples:
    def __init__(self, rows, root, processor, revision, voice_ids, cache):
        self.root = Path(root).resolve()
        self.processor = processor
        self.revision = revision
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.voice_indices = {voice: index for index, voice in enumerate(voice_ids)}
        self.recipe_sha256 = config_digest({'base_revision': revision,
            'extractor': processor.feature_extractor.to_dict(),
            'code': {str(path.name): digest_file(path) for path in
                [Path(__file__), Path(__file__).parents[1] / 'audio/decode.py',
                 Path(__file__).parents[1] / 'text/normalize.py']},
            'python': platform.python_version(),
            'runtime': {name: importlib.metadata.version(name) for name in
                ['numpy', 'scipy', 'transformers', 'torch', 'tokenizers', 'sentencepiece']}})
        self.rows = {}
        self.tokens = {}
        self.unknown_input_ids = []
        token_partitions = {}
        for row in rows:
            if row['id'] in self.rows:
                raise ValueError('Duplicate synthesis example ID')
            tokens = processor.tokenizer(normalize_text(row['text_original'])).input_ids
            if len(tokens) > 600:
                raise ValueError('TTS text exceeds the encoder policy; no silent truncation')
            if processor.tokenizer.unk_token_id in tokens:
                if row['tts_partition'] == 'train':
                    raise ValueError('TTS training text has unknown character tokens')
                self.unknown_input_ids.append(row['id'])
            key = tuple(tokens)
            if key in token_partitions and token_partitions[key] != row['tts_partition']:
                raise ValueError('Cross-partition TTS token-sequence overlap')
            token_partitions[key] = row['tts_partition']
            self.rows[row['id']] = row
            self.tokens[row['id']] = tokens

    def get(self, identifier):
        row = self.rows[identifier]
        key = hashlib.sha256((self.recipe_sha256 + row['canonical_file_sha256']).encode()).hexdigest()
        path = self.cache / (key + '.npy')
        receipt = self.cache / (key + '.json')
        if path.is_file() and receipt.is_file() and digest_file(path) == json.loads(receipt.read_text())['sha256']:
            labels = np.load(path, allow_pickle=False)
        else:
            audio_path = self.root / row['audio_path']
            if audio_path.is_symlink() or not audio_path.resolve().is_relative_to(self.root):
                raise ValueError('TTS canonical audio path escaped the dataset root')
            if digest_file(audio_path) != row['canonical_file_sha256']:
                raise ValueError('TTS canonical audio integrity failure')
            audio = decode_audio(audio_path)
            if audio.capped or audio.duration_seconds > 15:
                raise ValueError('TTS supervision cannot silently truncate audio')
            processed = self.processor(text=normalize_text(row['text_original']), audio_target=audio.samples,
                                       sampling_rate=16000, return_attention_mask=False)
            labels = np.asarray(processed['labels'][0], dtype=np.float32)
            temporary = path.with_suffix('.npy.tmp')
            with temporary.open('wb') as handle:
                np.save(handle, labels, allow_pickle=False)
            temporary.replace(path)
            write_json(receipt, {'sha256': digest_file(path), 'recipe_sha256': self.recipe_sha256})
        if labels.ndim != 2 or labels.shape[1] != 80 or not 2 <= len(labels) <= 1000 or not np.isfinite(labels).all():
            raise ValueError('TTS target spectrogram violates shape, duration or finite-value policy')
        return {'input_ids': self.tokens[identifier], 'labels': labels,
                'voice_index': self.voice_indices[row['voice_id']]}

    def batch(self, identifiers, speaker_vectors, reduction_factor=2):
        return collate_tts(self.processor, [self.get(identifier) for identifier in identifiers],
                           speaker_vectors, reduction_factor)
