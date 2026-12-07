---
title: "Inference Systems"
linkTitle: "Systems"
type: docs
weight: 30
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
sidebar:
  open: true
summary: "From KV-cache capacity and request scheduling to precision, speculative decoding, and reproducible serving measurements."
---

A model that fits in memory is not yet a usable service. Requests arrive unevenly, prompts consume different amounts of work, and every unfinished response holds state. Inference engineering is the task of making those competing demands predictable without silently changing the model's behavior.

These four original tutorials extend the course's foundations into serving systems. They explain established techniques through worked calculations, small scheduling examples, and an offline metrics exercise. They are new educational writing, not reports of prior experiments or claims of published research. All numerical scenarios are explicitly hypothetical; cited papers and official documentation provide the technical background.

## Before you begin

New to inference? Take the [seven-lesson beginner path](/courses/llm-inference/first-steps/) first. It introduces the request lifecycle, token budgets, model choice, sampling, latency, retrieval, and measurement without requiring a GPU.

For this deeper series, you should understand [Transformer models](/courses/llm-inference/getting-started/transformer-models/), [attention](/courses/llm-inference/getting-started/attention/), and [tokens and embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/). Review [Models and Tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/) if token counts, model configuration, or chat templates are unfamiliar. The existing [Latency Tuning](/courses/llm-inference/overview/latency/) and [Cost Management](/courses/llm-inference/overview/cost/) pages introduce the operational goals.

No GPU is needed to follow the calculations. The Python exercise uses only the standard library and makes no network requests.

## Recommended reading order

| Step | Chapter | What you should be able to do afterward |
| --- | --- | --- |
| 1 | [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/) | Estimate live KV payload, distinguish prefill from decode, and identify safe prefix reuse. |
| 2 | [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/) | Explain scheduling interference, distinguish paging from attention kernels, and design a controlled experiment. |
| 3 | [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/) | Separate memory savings from speed claims and check the conditions for exact speculative sampling. |
| 4 | [Benchmarking and Serving](/courses/llm-inference/systems/benchmarking-and-serving/) | Compute latency metrics correctly, choose a load model, and report cost at a safe operating point. |

Read sequentially the first time. The same cache assumptions carry into scheduling and quantization; the final chapter explains how to test the resulting hypotheses rather than treating them as universal tuning rules.

## Start from a symptom

- **Long prompts fail or memory fills unexpectedly:** calculate KV demand before changing batch limits.
- **Existing streams stall when new prompts arrive:** examine chunked prefill and per-iteration work.
- **A smaller checkpoint is not faster:** separate weight bandwidth, KV traffic, kernel support, and conversion overhead.
- **Throughput looks excellent but users complain:** inspect request-level tails, arrivals, timeouts, and the first-token boundary.

Each chapter includes primary references. Living documentation can change defaults and supported backends, so record the versions used in any real deployment. A paper's reported result is evidence for its tested configuration, not a promise for yours.

**Begin:** [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/).
