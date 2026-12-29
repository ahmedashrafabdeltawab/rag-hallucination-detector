"""Example-level and character-level scores, as defined by the RAGTruth paper."""

from collections.abc import Callable

import numpy as np

from .data import Span, merge_spans


def prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def example_counts(gold: list[Span], predicted: list[Span]) -> tuple[int, int, int]:
    """(tp, fp, fn) for the question "does this answer hallucinate at all?"."""
    has_gold, has_predicted = bool(gold), bool(predicted)
    return (
        int(has_gold and has_predicted),
        int(has_predicted and not has_gold),
        int(has_gold and not has_predicted),
    )


def character_counts(gold: list[Span], predicted: list[Span]) -> tuple[int, int, int]:
    """(tp, fp, fn) in characters, for "which words are hallucinated?"."""
    gold, predicted = merge_spans(list(gold)), merge_spans(list(predicted))
    overlap = sum(max(0, min(ge, pe) - max(gs, ps)) for gs, ge in gold for ps, pe in predicted)
    return (
        overlap,
        sum(e - s for s, e in predicted) - overlap,
        sum(e - s for s, e in gold) - overlap,
    )


def score(gold: list[list[Span]], predicted: list[list[Span]], count: Callable) -> dict:
    totals = np.sum([count(g, p) for g, p in zip(gold, predicted, strict=True)], axis=0)
    return prf(*totals)


def cluster_bootstrap_f1(
    counts: np.ndarray, clusters: list[str], n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of F1, resampling sources rather than answers.

    Six answers share each source, so they are not independent observations.
    """
    _, index = np.unique(clusters, return_inverse=True)
    totals = np.zeros((index.max() + 1, 3))
    np.add.at(totals, index, counts)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(totals), (n_resamples, len(totals)))
    tp, fp, fn = totals[picks].sum(axis=1).T
    low, high = np.percentile(2 * tp / np.maximum(2 * tp + fp + fn, 1), [2.5, 97.5])
    return float(low), float(high)
