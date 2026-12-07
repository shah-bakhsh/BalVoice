"""Group-disjoint partitions with conservative cross-partition text exclusions."""
from collections import defaultdict
import hashlib
import math

from balvoice.text.normalize import normalize_text


def assign_splits(rows, seed=42, fractions=(.8, .1, .1), must_train_speakers=(), exposed_texts=()):
    if len(fractions) != 3 or any(x <= 0 for x in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError('Expected three positive partition fractions summing to one')
    rows = sorted((dict(row) for row in rows), key=lambda row: row['id'])
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate record IDs')
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left, right):
        a, b = find(left), find(right)
        parent[max(a, b)] = min(a, b)

    audio_owners = {}
    for row in rows:
        speaker = row['speaker_id']
        find(speaker)
        for linked in row.get('linked_speaker_ids', []):
            union(speaker, linked)
        if not math.isfinite(row['duration_seconds']) or row['duration_seconds'] <= 0:
            raise ValueError('Invalid measured duration')
        for field in ['pcm_sha256', 'original_audio_sha256', 'audio_group']:
            if row.get(field):
                key = (field, row[field])
                if key in audio_owners:
                    union(speaker, audio_owners[key])
                audio_owners[key] = speaker
    groups = defaultdict(list)
    for row in rows:
        groups[find(row['speaker_id'])].append(row)
    if len(groups) < 3:
        raise ValueError('At least three independent speaker/audio groups are required')
    weights = {key: sum(row['duration_seconds'] for row in value) for key, value in groups.items()}
    total = sum(weights.values())
    names = ('train', 'validation', 'test')
    targets = dict(zip(names, [total * fraction for fraction in fractions]))
    actual = dict.fromkeys(names, 0.)
    counts = dict.fromkeys(names, 0)
    if set(must_train_speakers) - set(parent):
        raise ValueError('Unknown development speaker; source/key identity must be checked')
    forced = {find(speaker) for speaker in must_train_speakers}
    if len(groups) - len(forced) < 2:
        raise ValueError('At least three independent groups with two unexposed holdout groups are required')
    for key in sorted(forced):
        actual['train'] += weights[key]
        counts['train'] += 1
        for row in groups[key]:
            row.update(partition='train', split_group=key)
    ordered = sorted((key for key in groups if key not in forced), key=lambda key: (
        -weights[key], hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()))
    for index, key in enumerate(ordered):
        empty = [name for name in names if counts[name] == 0]
        candidates = empty if len(ordered) - index == len(empty) else names
        weight = weights[key]
        name = min(candidates, key=lambda candidate: (
            (actual[candidate] + weight - targets[candidate]) ** 2
            - (actual[candidate] - targets[candidate]) ** 2, names.index(candidate)))
        actual[name] += weight
        counts[name] += 1
        for row in groups[key]:
            row['partition'] = name
            row['split_group'] = key
    # Keep final test untouched by training/validation selection. Exclude lower
    # priority repeats, without moving whole speaker groups to other partitions.
    priority = {'train': 0, 'validation': 1, 'test': 2}
    exposed = {normalize_text(text) for text in exposed_texts}
    exposure_exclusions = [{'id': row['id'], 'reason': 'development_text_exposure'} for row in rows
                           if row['partition'] != 'train' and normalize_text(row['text_original']) in exposed]
    excluded_ids = {row['id'] for row in exposure_exclusions}
    rows = [row for row in rows if row['id'] not in excluded_ids]
    text_partition = {}
    for row in rows:
        text = normalize_text(row['text_original'])
        if text:
            text_partition[text] = max(text_partition.get(text, -1), priority[row['partition']])
    retained, exclusions = [], exposure_exclusions
    for row in rows:
        text = normalize_text(row['text_original'])
        if not text or priority[row['partition']] < text_partition[text]:
            exclusions.append({'id': row['id'], 'reason': 'cross_partition_text_overlap' if text else 'empty_normalized_text'})
        else:
            row['text_normalized'] = text
            retained.append(row)
    if set(row['partition'] for row in retained) != set(names):
        raise ValueError('Text exclusions left an empty partition; benchmark is insufficient')
    return retained, exclusions
