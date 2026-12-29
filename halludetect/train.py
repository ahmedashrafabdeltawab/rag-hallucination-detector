"""Fine-tune ModernBERT on RAGTruth. Fits in 4 GB of GPU memory."""

import json
import random
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import load
from .detector import BASE_MODEL, DEVICE, MODEL_DIR, Detector, collate, padded_length
from .encoding import encode, scores_to_spans
from .metrics import character_counts, example_counts, score

THRESHOLDS = [t / 20 for t in range(4, 19)]


def token_batches(items: list[dict], budget: int, rng: random.Random) -> list[list[dict]]:
    """Shuffle, group similar lengths, and cap each batch by padded tokens, not by answers.

    A fixed number of answers would run out of memory on the longest documents
    and waste most of the GPU on the short ones.
    """
    items = rng.sample(items, len(items))
    batches = []
    for start in range(0, len(items), 400):
        batch: list[dict] = []
        for item in sorted(items[start : start + 400], key=lambda i: len(i["input_ids"])):
            if batch and (len(batch) + 1) * padded_length([item]) > budget:
                batches.append(batch)
                batch = []
            batch.append(item)
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def pick_threshold(gold, scored) -> tuple[float, dict]:
    """The threshold with the best example-level F1 on validation data."""
    results = {}
    for threshold in THRESHOLDS:
        predicted = [scores_to_spans(o, s, threshold) for o, s in scored]
        results[threshold] = {
            "example": score(gold, predicted, example_counts),
            "character": score(gold, predicted, character_counts),
        }
    best = max(results, key=lambda t: results[t]["example"]["f1"])
    return best, results[best]


def train(
    epochs: int = 3,
    token_budget: int = 3072,
    answers_per_update: int = 16,
    learning_rate: float = 3e-5,
    max_length: int = 2048,
    seed: int = 0,
    max_steps: int | None = None,
    limit: int | None = None,
    model_dir: Path = MODEL_DIR,
) -> None:
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        # Reuse cached blocks instead of spilling into slow shared system memory.
        torch.cuda.set_per_process_memory_fraction(0.9)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(BASE_MODEL, num_labels=2).to(DEVICE)
    model.activation_checkpointing_enable()
    validation = load("validation")[:limit]
    items = [
        encode(tokenizer, e.prompt, e.response, e.spans, max_length) for e in load("train")[:limit]
    ]
    print(f"{len(items)} training answers, {len(validation)} validation answers", flush=True)

    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=learning_rate,
    )
    updates = epochs * len(items) // answers_per_update
    schedule = get_linear_schedule_with_warmup(optimizer, updates // 10, updates)

    best_f1, history, started, step, seen, pending = 0.0, [], time.time(), 0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in token_batches(items, token_budget, rng):
            tensors = {k: v.to(DEVICE) for k, v in collate(batch, tokenizer.pad_token_id).items()}
            with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = model(**tensors).loss
            (loss * len(batch) / answers_per_update).backward()
            running += loss.item()
            step += 1
            seen += len(batch)
            pending += len(batch)
            if pending >= answers_per_update:
                pending = 0
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 200 == 0:
                minutes = (time.time() - started) / 60
                print(
                    f"epoch {epoch} step {step} loss {running / 200:.4f} {minutes:.1f} min",
                    flush=True,
                )
                running = 0.0
            if max_steps and step >= max_steps:
                seconds = time.time() - started
                peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0
                print(f"{seen / seconds:.1f} answers/s, peak {peak:.2f} GB")
                return

        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        candidate = model_dir.with_name(f"epoch-{epoch}")
        model.save_pretrained(candidate)
        tokenizer.save_pretrained(candidate)
        detector = Detector(candidate, model=model)
        scored = detector.token_scores([(e.prompt, e.response) for e in validation])
        threshold, result = pick_threshold([list(e.spans) for e in validation], scored)
        history.append({"epoch": epoch, "threshold": threshold, **result})
        print(json.dumps(history[-1]), flush=True)
        if result["example"]["f1"] > best_f1:
            best_f1 = result["example"]["f1"]
            model.config.decision_threshold = threshold
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
        torch.cuda.empty_cache()
    results = model_dir.parent.parent / "results"
    results.mkdir(exist_ok=True)
    minutes = round((time.time() - started) / 60, 1)
    report = {"minutes": minutes, "epochs": history}
    (results / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
