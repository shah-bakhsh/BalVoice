from collections import Counter

from balvoice.text.normalize import normalize_text


def _edits(reference, prediction):
    # Each cell stores total distance and (substitutions,deletions,insertions).
    previous = [(j, 0, 0, j) for j in range(len(prediction) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(prediction, 1):
            if expected == actual:
                current.append(previous[j - 1])
            else:
                distance, sub, deletion, insertion = previous[j - 1]
                a = (distance + 1, sub + 1, deletion, insertion)
                distance, sub, deletion, insertion = previous[j]
                b = (distance + 1, sub, deletion + 1, insertion)
                distance, sub, deletion, insertion = current[j - 1]
                c = (distance + 1, sub, deletion, insertion + 1)
                current.append(min((a, b, c), key=lambda value: value[0]))
        previous = current
    distance, sub, deletion, insertion = previous[-1]
    return {'substitutions': sub, 'deletions': deletion, 'insertions': insertion}


def _profile_score(references, predictions, profile):
    words, characters = Counter(), Counter()
    word_count = char_count = 0
    for reference, prediction in zip(references, predictions):
        reference, prediction = normalize_text(reference, profile), normalize_text(prediction, profile)
        words.update(_edits(reference.split(), prediction.split()))
        characters.update(_edits(list(reference), list(prediction)))
        word_count += len(reference.split())
        char_count += len(reference)
    return {'wer': sum(words.values()) / word_count if word_count else None,
            'cer': sum(characters.values()) / char_count if char_count else None,
            'reference_words': word_count, 'reference_characters': char_count,
            'word_edits': dict(words), 'character_edits': dict(characters)}


def score_asr(references, predictions):
    references, predictions = list(references), list(predictions)
    if len(references) != len(predictions):
        raise ValueError('Evaluation coverage mismatch')
    if not references:
        raise ValueError('Cannot score an empty evaluation')
    if any(not isinstance(text, str) for text in references + predictions):
        raise ValueError('Every reference and prediction must be a string')
    result = _profile_score(references, predictions, 'strict')
    result.update(records=len(references), coverage=1.,
                  empty_predictions=sum(not normalize_text(text) for text in predictions),
                  nonempty_outputs_on_empty_reference=sum(not normalize_text(ref) and bool(normalize_text(pred))
                                                         for ref, pred in zip(references, predictions)),
                  profile='NFC, whitespace, control filtering; case/punctuation/letters/joiners retained; CER includes spaces',
                  arabic_compat=_profile_score(references, predictions, 'arabic_compat'))
    return result
