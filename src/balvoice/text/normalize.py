import unicodedata


def normalize_text(text, profile='strict'):
    """NFC and whitespace, preserving meaningful letters/accents/joining marks.

    arabic_compat is an explicitly separate metric profile, never a replacement
    for the original label. It folds only Arabic kaf/yeh to Persian forms.
    """
    if profile not in {'strict', 'arabic_compat'}:
        raise ValueError('Unknown normalization profile')
    text = unicodedata.normalize('NFC', text)
    text = ''.join(c for c in text if c.isspace() or c in '\u200c\u200d'
                   or unicodedata.category(c) not in {'Cc', 'Cf'})
    if profile == 'arabic_compat':
        text = text.translate(str.maketrans({'ي': 'ی', 'ك': 'ک'}))
    return ' '.join(text.split())


def inspect_script(text):
    counts = {'arabic': 0, 'latin': 0, 'other': 0}
    for char in text:
        if not unicodedata.category(char).startswith('L'):
            continue
        name = unicodedata.name(char, '')
        kind = 'arabic' if 'ARABIC' in name else 'latin' if 'LATIN' in name else 'other'
        counts[kind] += 1
    present = [kind for kind, count in counts.items() if count]
    return {'script': 'none' if not present else present[0] if len(present) == 1 else 'mixed',
            'letter_counts': counts}
