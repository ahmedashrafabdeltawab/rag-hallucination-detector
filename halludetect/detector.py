"""ModernBERT token classifier: scores every answer token as supported or not."""

import re
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .data import ROOT, Span
from .encoding import encode, scores_to_spans

BASE_MODEL = "answerdotai/ModernBERT-base"
MODEL_DIR = ROOT / "models" / "detector"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def padded_length(items: list[dict]) -> int:
    """Longest item, rounded up: few distinct shapes keep GPU memory unfragmented."""
    return -(-max(len(i["input_ids"]) for i in items) // 128) * 128


def collate(items: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    longest = padded_length(items)

    def pad(key, value):
        return torch.tensor([i[key] + [value] * (longest - len(i[key])) for i in items])

    ids = pad("input_ids", pad_id)
    lengths = torch.tensor([len(i["input_ids"]) for i in items])
    mask = (torch.arange(longest)[None] < lengths[:, None]).long()
    return {"input_ids": ids, "attention_mask": mask, "labels": pad("labels", -100)}


def whole_words(spans: list[Span], text: str) -> list[Span]:
    """Widen each span to the words it touches, drop bare punctuation, join neighbours."""
    words = [m.span() for m in re.finditer(r"\w+(?:[.,'’-]\w+)*[^\w\s]*", text)]
    touched = [any(s < b and e > a for s, e in spans) for a, b in words]
    found: list[Span] = []
    for i, (start, end) in enumerate(words):
        if touched[i] and i and touched[i - 1]:
            found[-1] = (found[-1][0], end)
        elif touched[i]:
            found.append((start, end))
    return found


class Detector:
    def __init__(self, path: Path | str = MODEL_DIR, threshold: float | None = None, model=None):
        """Loads the model from `path`, or wraps one that is already in memory."""
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = model or AutoModelForTokenClassification.from_pretrained(path).to(DEVICE)
        self.model.eval()
        self.threshold = threshold or getattr(self.model.config, "decision_threshold", 0.5)

    @torch.inference_mode()
    def token_scores(
        self, pairs: list[tuple[str, str]], batch_size: int = 8
    ) -> list[tuple[list[Span], list[float]]]:
        """For each (prompt, answer): token offsets and their hallucination probability."""
        items = [encode(self.tokenizer, prompt, response) for prompt, response in pairs]
        order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
        results: list = [None] * len(items)
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            batch = collate([items[i] for i in chosen], self.tokenizer.pad_token_id)
            batch.pop("labels")
            with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):
                logits = self.model(**{k: v.to(DEVICE) for k, v in batch.items()}).logits
            probabilities = logits.float().softmax(-1)[..., 1].cpu()
            for row, i in enumerate(chosen):
                first, offsets = items[i]["answer_start"], items[i]["offsets"]
                scores = probabilities[row, first : first + len(offsets)].tolist()
                results[i] = (offsets, scores)
        return results

    def detect(self, prompt: str, response: str) -> list[tuple[Span, float]]:
        """Hallucinated passages of one answer, each with its highest token score.

        For people to read, so passages are widened to whole words. The evaluation scores
        the raw token spans instead.
        """
        offsets, scores = self.token_scores([(prompt, response)])[0]
        spans = whole_words(scores_to_spans(offsets, scores, self.threshold), response)
        return [
            ((s, e), max(p for (a, b), p in zip(offsets, scores, strict=True) if a < e and b > s))
            for s, e in spans
        ]
