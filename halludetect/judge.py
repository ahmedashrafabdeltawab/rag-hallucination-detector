"""Baseline: ask a local LLM (through Ollama) to quote the unsupported parts of an answer."""

import json
import random
import time

import httpx
import numpy as np

from .data import DATA_DIR, Example, Span

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = "qwen3:4b"
SCHEMA = {
    "type": "object",
    "properties": {"unsupported": {"type": "array", "items": {"type": "string"}}},
    "required": ["unsupported"],
}
PROMPT = """Below are the instructions and source given to an assistant, and its answer.
List every part of the answer that the source contradicts or does not support.
Copy each part word for word from the answer. If everything is supported, return an empty list.

INSTRUCTIONS AND SOURCE:
{prompt}

ANSWER:
{response}"""


def subset(examples: list[Example], size: int = 300, seed: int = 0) -> list[Example]:
    """A random sample: the judge is too slow for the whole test split."""
    return random.Random(seed).sample(examples, size)


def locate(quotes: list[str], response: str) -> list[Span]:
    """Turn quotes back into character spans. A quote that is not in the answer is dropped."""
    spans = []
    lowered = response.lower()
    for quote in quotes:
        quote = quote.strip().strip('"').lower()
        start = lowered.find(quote) if quote else -1
        if start >= 0:
            spans.append((start, start + len(quote)))
    return spans


def ask(client: httpx.Client, model: str, example: Example) -> dict:
    prompt = PROMPT.format(prompt=example.prompt, response=example.response)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": SCHEMA,
        "think": False,
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 0,
            "num_gpu": 99,
            "num_ctx": 4096,
            "num_predict": 400,
        },
    }
    start = time.perf_counter()
    reply = client.post("/api/chat", json=body)
    reply.raise_for_status()
    seconds = time.perf_counter() - start
    try:
        quotes = json.loads(reply.json()["message"]["content"])["unsupported"]
    except (json.JSONDecodeError, KeyError):
        quotes = None  # cut off at the length limit
    return {"id": example.id, "quotes": quotes, "seconds": seconds}


def run_judge(examples: list[Example], model: str = MODEL) -> dict:
    """Judge every example, resuming from replies already on disk."""
    path = DATA_DIR / f"judge-{model.replace(':', '-')}.jsonl"
    done = {}
    if path.exists():
        with open(path, encoding="utf-8") as file:
            done = {row["id"]: row for row in map(json.loads, file)}
    with httpx.Client(base_url=OLLAMA_URL, timeout=600) as client:
        for example in examples:
            if example.id not in done:
                row = done[example.id] = ask(client, model, example)
                with open(path, "a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows = [done[e.id] for e in examples]
    # A cut-off reply was still listing problems, so it counts as flagging the whole answer.
    spans = [
        [(0, len(e.response))] if r["quotes"] is None else locate(r["quotes"], e.response)
        for e, r in zip(examples, rows, strict=True)
    ]
    return {
        "spans": spans,
        "cut_off": sum(r["quotes"] is None for r in rows),
        "quotes": sum(len(r["quotes"] or []) for r in rows),
        "quotes_found": sum(
            len(locate(r["quotes"] or [], e.response)) for e, r in zip(examples, rows, strict=True)
        ),
        "median_seconds": float(np.median([r["seconds"] for r in rows])),
    }
