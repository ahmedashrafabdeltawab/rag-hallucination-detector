"""Reference methods that need no training."""

import re

from .data import Example, Span

_WORD = re.compile(r"\w+")
_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        """a an and are as at be been being but by can could did do does for from had has have he
        her his how i if in into is it its may might more most no not of on or our she should so
        some such than that the their them then there these they this those to was we were what
        when where which while who why will with would you your""",
    )
)


def flag_everything(example: Example) -> list[Span]:
    return [(0, len(example.response))]


def unseen_words(example: Example) -> list[Span]:
    """Flag every content word of the answer that never appears in the prompt."""
    known = set(_WORD.findall(example.prompt.lower()))
    return [
        m.span()
        for m in _WORD.finditer(example.response)
        if m.group().lower() not in known and m.group().lower() not in _STOPWORDS
    ]


def unseen_word_share(example: Example) -> float:
    words = _WORD.findall(example.response)
    return len(unseen_words(example)) / len(words) if words else 0.0
