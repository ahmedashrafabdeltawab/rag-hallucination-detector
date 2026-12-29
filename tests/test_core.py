import random

import numpy as np
import pytest

from halludetect.baselines import flag_everything, unseen_word_share, unseen_words
from halludetect.data import Example, merge_spans
from halludetect.encoding import encode, scores_to_spans, token_labels
from halludetect.metrics import (
    character_counts,
    cluster_bootstrap_f1,
    example_counts,
    prf,
    score,
)


def example(prompt="Paris is in France.", response="Paris is in Spain.", spans=((12, 17),)):
    return Example("1", "s", "QA", "m", prompt, response, tuple(spans), ("Evident Conflict",))


class WordTokenizer:
    """One token per whitespace-separated word, enough to test the bookkeeping."""

    cls_token_id, sep_token_id = 101, 102

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, position = [], [], 0
        for word in text.split():
            start = text.index(word, position)
            position = start + len(word)
            ids.append(len(word))
            offsets.append((start, position))
        return {"input_ids": ids, "offset_mapping": offsets}


def test_merge_spans_joins_overlaps_and_drops_empty_ones():
    assert merge_spans([(5, 9), (0, 3), (2, 4), (7, 7)]) == [(0, 4), (5, 9)]


def test_partially_covered_token_is_labelled():
    assert token_labels([(0, 5), (6, 8), (9, 14)], [(7, 9)]) == [0, 1, 0]


def test_encode_masks_prompt_and_aligns_answer():
    e = example()
    item = encode(WordTokenizer(), e.prompt, e.response, e.spans)
    first = item["answer_start"]
    assert item["labels"][:first] == [-100] * first
    assert item["labels"][first:-1] == [0, 0, 0, 1]
    assert len(item["input_ids"]) == len(item["labels"])


def test_encode_shortens_the_prompt_never_the_answer():
    item = encode(WordTokenizer(), "w " * 50, "a bb ccc", max_length=10)
    assert len(item["input_ids"]) == 10
    assert len(item["offsets"]) == 3


def test_scores_to_spans_bridges_the_space_between_flagged_tokens():
    offsets = [(0, 3), (4, 7), (8, 11), (12, 15)]
    assert scores_to_spans(offsets, [0.9, 0.8, 0.1, 0.7], 0.5) == [(0, 7), (12, 15)]
    assert scores_to_spans(offsets, [0.1] * 4, 0.5) == []


def test_character_counts_do_not_double_count_overlapping_spans():
    assert character_counts([(0, 10), (5, 12)], [(8, 20)]) == (4, 8, 8)


def test_example_counts():
    assert example_counts([(0, 1)], [(5, 6)]) == (1, 0, 0)
    assert example_counts([], [(5, 6)]) == (0, 1, 0)
    assert example_counts([(0, 1)], []) == (0, 0, 1)
    assert example_counts([], []) == (0, 0, 0)


def test_prf_and_score():
    assert prf(6, 2, 4) == pytest.approx({"precision": 0.75, "recall": 0.6, "f1": 2 / 3})
    assert prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert score([[(0, 4)], []], [[(0, 4)], []], character_counts)["f1"] == 1


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 2, (300, 3))
    low, high = cluster_bootstrap_f1(counts, [str(i // 6) for i in range(300)])
    assert low < prf(*counts.sum(axis=0))["f1"] < high


def test_baselines():
    e = example()
    assert unseen_words(e) == [(12, 17)]
    assert unseen_word_share(e) == 0.25
    assert flag_everything(e) == [(0, len(e.response))]


def test_token_batches_keep_every_item_once_within_the_budget():
    pytest.importorskip("torch")
    from halludetect.detector import padded_length
    from halludetect.train import token_batches

    lengths = [random.Random(n).randint(1, 2048) for n in range(900)]
    batches = token_batches([{"input_ids": [0] * n} for n in lengths], 4096, random.Random(0))
    assert sorted(len(i["input_ids"]) for b in batches for i in b) == sorted(lengths)
    assert all(len(b) * padded_length(b) <= 4096 for b in batches)


def test_judge_quotes_become_spans_and_invented_quotes_are_dropped():
    from halludetect.judge import locate

    answer = "The Hotel opens at 9. It has a pool."
    assert locate(['"the hotel"', "a pool", "free parking", ""], answer) == [(0, 9), (29, 35)]
