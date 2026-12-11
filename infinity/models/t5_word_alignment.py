"""Pure-Python grouping and alignment of T5 SentencePiece tokens."""

from difflib import SequenceMatcher
from itertools import zip_longest


# Keep object, action, location, and relation words. The historical Switti
# list suppresses some of them, which can erase the edit itself. Only articles
# are excluded here to keep their repeated occurrences from misaligning words.
# Punctuation and standalone whitespace markers are removed by word_spans.
STOPWORDS = {'a', 'the'}


def word_spans(tokens):
    """Return (word, token indices), omitting standalone whitespace markers."""
    spans = []
    word, indices = '', []

    def flush():
        nonlocal word, indices
        if word:
            spans.append((word.lower(), tuple(indices)))
        word, indices = '', []

    for index, token in enumerate(tokens):
        if token == '▁':
            flush()
            continue
        if token.startswith('▁'):
            flush()
            word = token[1:]
            indices = [index]
        elif token in {'.', ',', ':', ';', '!', '?'}:
            flush()
        else:
            word += token
            indices.append(index)
    flush()
    return spans


def content_word_spans(tokens):
    return [(word, indices) for word, indices in word_spans(tokens)
            if word not in STOPWORDS]


def aligned_word_pairs(source_words, target_words):
    """Pair unchanged words and local substitutions; represent additions with None."""
    pairs, changed = [], []
    for tag, s0, s1, t0, t1 in SequenceMatcher(
        a=source_words, b=target_words, autojunk=False
    ).get_opcodes():
        segment = list(zip_longest(range(s0, s1), range(t0, t1)))
        pairs.extend(segment)
        if tag != 'equal':
            changed.extend(segment)
    return pairs, changed
