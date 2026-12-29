# RAG Hallucination Detector

Marks the exact words in an AI answer that its source does not support. A small encoder, fine-tuned on a 4 GB laptop GPU, checks an answer in about 50 ms (median, GPU already warm).

![Demo: an invented average temperature is highlighted](media/demo-1.png)

[Watch the demo video](media/demo.mp4)

## Problem

Retrieval-augmented generation (RAG) gives a language model the right document, and the model can still add a detail or change a number. The answer reads well, so nobody notices which part is wrong. Asking a second LLM to check every answer is slow, and it often reports problems without saying exactly where they are.

## Solution

```mermaid
flowchart LR
    S[Source] --> E[ModernBERT encoder]
    A[Answer] --> E
    E --> T["Score for every<br/>answer token"]
    T --> H[Highlighted passages]
```

- **Token classification.** ModernBERT-base reads the source and the answer together and scores each answer token as supported or not. This follows the open-source [LettuceDetect](https://github.com/KRLabsOrganization/LettuceDetect); the code here is written from scratch.
- **Data:** [RAGTruth](https://github.com/ParticleMedia/RAGTruth), 17,790 answers from six language models, where people marked every unsupported passage.
- **Split by source.** Each source has six answers. Putting some in training and some in validation would leak the source, so whole sources are held out.
- **Training on 4 GB:** bf16, activation checkpointing, gradient accumulation, and batches limited by tokens instead of by answers. Three epochs took 103 minutes.
- **The threshold and the epoch** are chosen on validation data. The test split is the official one.

## Results

2,700 test answers, 35% of them with at least one hallucination. Brackets are 95% intervals, resampled by source.

**Does the answer contain a hallucination?**

| | Precision | Recall | F1 |
|---|---|---|---|
| Flag every answer | 34.9% | 100% | 51.8% |
| Words missing from the source | 48.3% | 90.2% | 62.9% [60.2, 65.4] |
| **This detector** | **71.1%** | **81.3%** | **75.9%** [73.3, 78.2] |

**Which characters are wrong?**

| | Precision | Recall | F1 |
|---|---|---|---|
| Flag everything | 4.1% | 100% | 7.8% |
| Words missing from the source | 7.2% | 38.4% | 12.1% |
| **This detector** | **50.7%** | **61.8%** | **55.7%** [52.0, 59.3] |

For context, the [LettuceDetect paper](https://arxiv.org/abs/2502.17125) reports an answer-level F1 of 76.1% for the same base model, 79.2% for the large one, and 63.4% for a GPT-4-turbo prompt on this test split. This is a reproduction of that approach on a laptop, not an improvement on it.

### Against a local LLM as the judge

Qwen3 4B, running through Ollama, was asked to quote every unsupported part of the answer. It is slower, so it judged 300 random test answers. The same 300 for all three:

| | Precision | Recall | F1 | F1 on characters | Median time |
|---|---|---|---|---|---|
| Flag every answer | 36.3% | 100% | 53.3% [46.9, 59.3] | 9.0% | |
| Qwen3 4B as a judge | 37.3% | 97.2% | 53.9% [47.2, 60.2] | 12.6% | 1.7 s |
| **This detector** | **69.7%** | **76.1%** | **72.8%** [65.2, 79.7] | **51.4%** | 0.05 s |

The judge complained about almost every answer, so it was no better than flagging all of them. This is one small model with one prompt and no reasoning step. Larger judges do better, as the GPT-4-turbo figure above shows.

### The score depends on who wrote the answers

| Answers written by | With a hallucination | Precision | Recall |
|---|---|---|---|
| Mistral 7B | 55.8% | 86.5% | 84.5% |
| Llama 2 7B | 50.2% | 76.0% | 78.3% |
| Llama 2 13B | 46.0% | 75.4% | 87.4% |
| Llama 2 70B | 38.0% | 70.3% | 86.0% |
| GPT-3.5 | 10.2% | **33.8%** | 47.8% |
| GPT-4 | 9.3% | **32.2%** | 66.7% |

The headline F1 comes mostly from weak models that hallucinate often. On GPT-4 answers, two of every three alarms are false. When mistakes are rare, even a good detector raises mostly false alarms, so measure it on the model you will really use.

### Does it read the source?

A detector could cheat by judging only the style of an answer. As a check, each of the 1,757 clean answers was paired with a source from another question of the same task. With its own source, 17.8% were flagged. With the wrong source, 98.5% were.

### What it misses

| Kind of hallucination | Passages | Found |
|---|---|---|
| Obvious invention | 738 | 78.7% |
| Obvious contradiction | 619 | 73.0% |
| Subtle invention | 160 | 73.8% |
| Subtle contradiction | 16 | 18.8% |

Summaries are the hardest task (F1 56.4%), then question answering (64.4%), then descriptions written from JSON data (85.9%).

All numbers are in [`results/metrics.json`](results/metrics.json).

## Limitations

- **English only,** and only the three tasks in RAGTruth.
- **It checks support, not truth.** If the source is wrong, a faithful answer passes.
- **The answers come from models of 2023.** Newer models may make fewer and subtler mistakes, and that is where this detector is weakest.
- **Long sources are cut** at 2,048 tokens together with the answer.
- **The first check after a pause is slower:** 0.2 to 0.4 seconds in the demo video, while the GPU wakes up.
- **One training run.** Another random seed would move the numbers slightly.

## Run it

You need Python 3.12. Training needs an NVIDIA GPU with 4 GB; the demo also runs on a CPU, more slowly.

```bash
pip install -r requirements.txt

python -m halludetect.cli download    # RAGTruth
python -m halludetect.cli train       # 1 h 43 min on an RTX 3050 Ti
python -m halludetect.cli evaluate    # detector and simple baselines
python -m halludetect.cli judge       # optional: compare with a local LLM, needs Ollama and qwen3:4b
streamlit run app.py
```

The trained weights are not in this repository because of their size; the `train` command creates them.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project layout

```
halludetect/
  data.py       RAGTruth, split by source
  encoding.py   tokens, labels and highlighted spans
  train.py      training loop for a 4 GB GPU
  detector.py   the detector
  judge.py      LLM baseline through Ollama
  evaluate.py   full comparison
app.py          Streamlit demo
tests/
```

## Credits

Data: RAGTruth, Niu et al., ACL 2024, MIT licence. Base model: [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), Apache 2.0. Approach: LettuceDetect, Kovács and Recski, 2025. Code: MIT.
