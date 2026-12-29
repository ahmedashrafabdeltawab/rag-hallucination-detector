"""RAGTruth: RAG answers with human-marked hallucinated spans."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BASE_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset"

Span = tuple[int, int]


@dataclass(frozen=True)
class Example:
    id: str
    source_id: str
    task: str  # QA, Summary or Data2txt
    generator: str  # the LLM that wrote the answer
    prompt: str  # instructions plus retrieved source
    response: str
    spans: tuple[Span, ...]  # hallucinated character ranges in `response`
    types: tuple[str, ...]  # label type of each span


def download() -> None:
    import httpx

    DATA_DIR.mkdir(exist_ok=True)
    for name in ("response.jsonl", "source_info.jsonl"):
        with httpx.stream("GET", f"{BASE_URL}/{name}", timeout=60) as reply:
            reply.raise_for_status()
            with open(DATA_DIR / name, "wb") as file:
                for chunk in reply.iter_bytes():
                    file.write(chunk)


def merge_spans(spans: list[Span]) -> list[Span]:
    """Sort spans and join the ones that touch or overlap."""
    merged: list[Span] = []
    for start, end in sorted(s for s in spans if s[1] > s[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _read(name: str) -> list[dict]:
    with open(DATA_DIR / name, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load(split: str, validation_share: float = 0.1, seed: int = 42) -> list[Example]:
    """Load "train", "validation" or the official "test" split.

    RAGTruth has six answers per source, so validation is held out by source:
    splitting by answer would leak the same document into both sides.
    """
    sources = {row["source_id"]: row for row in _read("source_info.jsonl")}
    rows = _read("response.jsonl")
    if split == "test":
        rows = [r for r in rows if r["split"] == "test"]
    else:
        rows = [r for r in rows if r["split"] == "train"]
        ids = sorted({r["source_id"] for r in rows})
        random.Random(seed).shuffle(ids)
        held_out = set(ids[: int(len(ids) * validation_share)])
        rows = [r for r in rows if (r["source_id"] in held_out) == (split == "validation")]
    return [
        Example(
            id=r["id"],
            source_id=r["source_id"],
            task=sources[r["source_id"]]["task_type"],
            generator=r["model"],
            prompt=sources[r["source_id"]]["prompt"],
            response=r["response"],
            spans=tuple((label["start"], label["end"]) for label in r["labels"]),
            types=tuple(label["label_type"] for label in r["labels"]),
        )
        for r in rows
    ]
