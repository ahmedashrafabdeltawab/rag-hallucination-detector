import pytest

pytest.importorskip("torch")
from halludetect.detector import whole_words

TEXT = "It costs 24.97 dollars, as the Disabilities Act says."


def words(*pieces):
    spans = [(TEXT.index(p), TEXT.index(p) + len(p)) for p in pieces]
    return [TEXT[s:e] for s, e in whole_words(spans, TEXT)]


def test_half_words_become_whole_words():
    assert words("abilities") == ["Disabilities"]
    assert words(" 24") == ["24.97"]


def test_neighbouring_words_join_and_distant_ones_do_not():
    assert words(" 24.97", " dollars") == ["24.97 dollars,"]
    assert words("costs", "Act") == ["costs", "Act"]


def test_a_lone_space_marks_nothing():
    assert whole_words([(2, 3)], TEXT) == []
