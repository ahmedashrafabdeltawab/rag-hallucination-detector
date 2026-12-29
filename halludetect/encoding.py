"""Turn (prompt, answer) pairs into token labels, and token scores back into spans."""

from .data import Span, merge_spans

IGNORE = -100


def token_labels(offsets: list[Span], spans: list[Span]) -> list[int]:
    """1 for every answer token that overlaps a hallucinated span."""
    return [int(any(start < e and end > s for s, e in spans)) for start, end in offsets]


def encode(tokenizer, prompt: str, response: str, spans=(), max_length: int = 2048) -> dict:
    """Build [CLS] prompt [SEP] answer [SEP]; only the prompt is ever shortened."""
    answer = tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
    answer_ids = answer["input_ids"][: max_length - 3]
    offsets = [tuple(o) for o in answer["offset_mapping"][: max_length - 3]]
    room = max_length - 3 - len(answer_ids)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:room]
    first = len(prompt_ids) + 2
    return {
        "input_ids": [tokenizer.cls_token_id, *prompt_ids, tokenizer.sep_token_id]
        + [*answer_ids, tokenizer.sep_token_id],
        "labels": [IGNORE] * first + token_labels(offsets, spans) + [IGNORE],
        "answer_start": first,
        "offsets": offsets,
    }


def scores_to_spans(offsets: list[Span], scores: list[float], threshold: float) -> list[Span]:
    """Join neighbouring flagged tokens, including the space between them, into spans."""
    spans: list[Span] = []
    previous_flagged = False
    for (start, end), score in zip(offsets, scores, strict=True):
        flagged = score >= threshold
        if flagged and previous_flagged:
            spans[-1] = (spans[-1][0], end)
        elif flagged:
            spans.append((start, end))
        previous_flagged = flagged
    return merge_spans(spans)
