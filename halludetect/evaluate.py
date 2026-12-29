"""Score the detector and the baselines on the RAGTruth test split."""

import json
import random
import time
from collections import defaultdict

import numpy as np
import torch

from .baselines import flag_everything, unseen_word_share, unseen_words
from .data import ROOT, Example, Span, load
from .detector import Detector
from .encoding import scores_to_spans
from .judge import MODEL as JUDGE_MODEL
from .judge import run_judge, subset
from .metrics import character_counts, cluster_bootstrap_f1, example_counts, prf

RESULTS_DIR = ROOT / "results"
LEVELS = {"example": example_counts, "character": character_counts}


def summarise(examples: list[Example], predicted: list[list[Span]]) -> dict:
    """Precision, recall and F1 overall (with intervals) and per task."""
    report: dict = {}
    for level, count in LEVELS.items():
        counts = np.array(
            [count(list(e.spans), p) for e, p in zip(examples, predicted, strict=True)]
        )
        low_high = cluster_bootstrap_f1(counts, [e.source_id for e in examples])
        report[level] = {"overall": {**prf(*counts.sum(axis=0)), "f1_ci95": low_high}}
        for task in sorted({e.task for e in examples}):
            rows = [i for i, e in enumerate(examples) if e.task == task]
            report[level][task] = prf(*counts[rows].sum(axis=0))
    return report


def best_share_threshold(validation: list[Example]) -> float:
    shares = [unseen_word_share(e) for e in validation]

    def f1(threshold):
        counts = [
            example_counts(list(e.spans), [(0, 1)] if s >= threshold else [])
            for e, s in zip(validation, shares, strict=True)
        ]
        return prf(*np.sum(counts, axis=0))["f1"]

    return max(np.arange(0.0, 0.5, 0.01), key=f1)


def recall_by_type(examples: list[Example], predicted: list[list[Span]]) -> dict:
    """Share of annotated spans of each type that the prediction touches."""
    found, total = defaultdict(int), defaultdict(int)
    for e, spans in zip(examples, predicted, strict=True):
        for (start, end), kind in zip(e.spans, e.types, strict=True):
            total[kind] += 1
            found[kind] += any(s < end and t > start for s, t in spans)
    return {k: {"spans": total[k], "found": found[k] / total[k]} for k in sorted(total)}


def flagged_rate(scored, threshold: float) -> float:
    return float(np.mean([any(s >= threshold for s in scores) for _, scores in scored]))


def source_check(detector: Detector, examples: list[Example], seed: int = 0) -> dict:
    """Does the detector read the source, or only judge how the answer sounds?

    Takes answers that humans marked as fully supported and gives each one the
    source of a different example from the same task. A detector that reads the
    source must now flag them; one that only judges style will not change.
    """
    clean = [e for e in examples if not e.spans]
    rng = random.Random(seed)
    by_task = defaultdict(list)
    for e in clean:
        by_task[e.task].append(e)
    pairs = []
    for e in clean:
        other = rng.choice([o for o in by_task[e.task] if o.source_id != e.source_id])
        pairs.append((other.prompt, e.response))
    own = detector.token_scores([(e.prompt, e.response) for e in clean])
    swapped = detector.token_scores(pairs)
    return {
        "clean_answers": len(clean),
        "flagged_with_own_source": flagged_rate(own, detector.threshold),
        "flagged_with_wrong_source": flagged_rate(swapped, detector.threshold),
    }


def latency_ms(detector: Detector, examples: list[Example], n: int = 200) -> dict:
    times = []
    for e in examples[: n + 5]:
        start = time.perf_counter()
        detector.detect(e.prompt, e.response)
        times.append((time.perf_counter() - start) * 1000)
    p50, p95 = np.percentile(times[5:], [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def judge_comparison(test: list[Example], predicted: list[list[Span]]) -> dict:
    """The LLM judge against the detector, on the same random answers."""
    sample = subset(test)
    ours = dict(zip([e.id for e in test], predicted, strict=True))
    judged = run_judge(sample)
    return {
        "model": JUDGE_MODEL,
        "answers": len(sample),
        "judge": summarise(sample, judged.pop("spans")),
        "detector": summarise(sample, [ours[e.id] for e in sample]),
        "flag_everything": summarise(sample, [flag_everything(e) for e in sample]),
        **judged,
    }


def run() -> dict:
    test, validation = load("test"), load("validation")
    detector = Detector()
    scored = detector.token_scores([(e.prompt, e.response) for e in test])
    predicted = [scores_to_spans(o, s, detector.threshold) for o, s in scored]

    share = best_share_threshold(validation)
    report = {
        "answers": len(test),
        "hallucinated_share": float(np.mean([bool(e.spans) for e in test])),
        "threshold": detector.threshold,
        "systems": {
            "flag_everything": summarise(test, [flag_everything(e) for e in test]),
            "unseen_words": summarise(
                test, [unseen_words(e) if unseen_word_share(e) >= share else [] for e in test]
            ),
            "detector": summarise(test, predicted),
        },
        "recall_by_type": recall_by_type(test, predicted),
        "by_generator": {
            name: {
                "hallucinated_share": float(np.mean([bool(test[i].spans) for i in rows])),
                **prf(
                    *np.sum(
                        [example_counts(list(test[i].spans), predicted[i]) for i in rows], axis=0
                    )
                ),
            }
            for name in sorted({e.generator for e in test})
            for rows in [[i for i, e in enumerate(test) if e.generator == name]]
        },
        "source_check": source_check(detector, test),
        "latency_ms": latency_ms(detector, test),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(RESULTS_DIR / "predictions.jsonl", "w", encoding="utf-8") as file:
        for e, spans in zip(test, predicted, strict=True):
            row = {"id": e.id, "task": e.task, "gold": e.spans, "predicted": spans}
            file.write(json.dumps(row) + "\n")
    return report


def run_judge_step() -> dict:
    """Add the LLM judge to the saved report.

    A separate step on purpose: on a 4 GB card the detector and the judge must not share
    the memory, or parts of the judge run on the CPU and its speed looks worse than it is.
    """
    test = load("test")
    with open(RESULTS_DIR / "predictions.jsonl", encoding="utf-8") as file:
        saved = {row["id"]: row["predicted"] for row in map(json.loads, file)}
    predicted = [[tuple(span) for span in saved[e.id]] for e in test]
    path = RESULTS_DIR / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["llm_judge"] = judge_comparison(test, predicted)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_report(report: dict) -> None:
    for level in LEVELS:
        print(f"\n{level}-level        P      R     F1   [95% CI]")
        for name, system in report["systems"].items():
            s = system[level]["overall"]
            low, high = s["f1_ci95"]
            tasks = "  ".join(
                f"{t} {v['f1']:.3f}" for t, v in system[level].items() if t != "overall"
            )
            print(
                f"{name:<17}{s['precision']:.3f}  {s['recall']:.3f}  {s['f1']:.3f}  "
                f"[{low:.3f}, {high:.3f}]  {tasks}"
            )
    if "llm_judge" in report:
        j = report["llm_judge"]
        print(f"\nOn {j['answers']} random answers, against {j['model']} as a judge")
        for level in LEVELS:
            for name in ("flag_everything", "judge", "detector"):
                s = j[name][level]["overall"]
                print(
                    f"{level:<10}{name:<17}{s['precision']:.3f}  {s['recall']:.3f}  {s['f1']:.3f}"
                )
    for key in ("recall_by_type", "by_generator", "source_check", "latency_ms"):
        print(f"\n{key}: {json.dumps(report[key], indent=1)}")
