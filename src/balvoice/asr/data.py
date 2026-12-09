"""Canonical audio/feature loading with no silent supervised truncation."""
import hashlib
import json
from pathlib import Path

import numpy as np

from balvoice.audio.decode import decode_audio
from balvoice.datasets.intake import digest_file, write_json
from balvoice.text.normalize import normalize_text
from balvoice.asr.provenance import current_feature_recipe


class SpeechExamples:
    def __init__(self, rows, root, processor, revision, cache):
        self.root = Path(root).resolve()
        self.processor = processor
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.revision = revision
        self.recipe_sha256 = current_feature_recipe(processor.feature_extractor, revision)
        self.rows = {}
        self.labels = {}
        self.exclusions = []
        for row in rows:
            ids = processor.tokenizer(normalize_text(row['text_original'])).input_ids
            # Whisper supplies decoder_start_token_id itself through shift-right.
            if ids[0] != processor.tokenizer.convert_tokens_to_ids('<|startoftranscript|>'):
                raise ValueError('Unexpected Whisper decoder prefix')
            ids = ids[1:]
            if len(ids) > 447:
                self.exclusions.append({'id': row['id'], 'reason': 'training_label_exceeds_decoder_limit', 'tokens': len(ids)})
                continue
            if row['duration_seconds'] > 30 or not row['audio_verified']:
                raise ValueError('Unverified or overlong supervised audio')
            self.rows[row['id']] = row
            self.labels[row['id']] = ids

    def get(self, identifier):
        row = self.rows[identifier]
        source = self.root / row['audio_path']
        if source.is_symlink() or not source.resolve().is_relative_to(self.root):
            raise ValueError('Canonical audio path escaped dataset root')
        key = hashlib.sha256((self.recipe_sha256 + row['canonical_file_sha256']).encode()).hexdigest()
        target = self.cache / (key + '.npy')
        receipt = self.cache / (key + '.json')
        if target.exists() and receipt.exists() and digest_file(target) == json.loads(receipt.read_text())['sha256']:
            features = np.load(target, allow_pickle=False)
        else:
            if digest_file(source) != row['canonical_file_sha256']:
                raise ValueError('Canonical audio integrity failure')
            audio = decode_audio(source)
            if audio.capped or len(audio.samples) / 16000 > 30:
                raise ValueError('Audio cannot be truncated with its complete label')
            features = self.processor.feature_extractor(audio.samples, sampling_rate=16000, return_tensors='np').input_features[0]
            temporary = target.with_suffix('.npy.tmp')
            with temporary.open('wb') as handle:
                np.save(handle, features, allow_pickle=False)
            temporary.replace(target)
            write_json(receipt, {'sha256': digest_file(target), 'recipe_sha256': self.recipe_sha256})
        if features.shape != (80, 3000) or not np.isfinite(features).all():
            raise ValueError('Invalid Whisper-tiny feature shape/values')
        return features, self.labels[identifier]

    def batch(self, identifiers):
        import torch
        loaded = [self.get(identifier) for identifier in identifiers]
        features = torch.from_numpy(np.stack([item[0] for item in loaded]))
        longest = max(len(item[1]) for item in loaded)
        labels = torch.full((len(loaded), longest), -100, dtype=torch.long)
        for index, (_, values) in enumerate(loaded):
            labels[index, :len(values)] = torch.tensor(values)
        return {'input_features': features, 'labels': labels}
