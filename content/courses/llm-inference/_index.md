---
title: "LLM Inference: A Practical Tutorial"
linkTitle: "LLM Inference"
type: docs
weight: 1
toc: true
show_date: false
show_date_updated: false
show_read_time: false
sidebar:
  open: true
tags:
  - Tutorial
  - LLM Inference
summary: "Understand language models, follow the inference path, and learn to reason about memory, scheduling, latency, and cost."
---

A language model is only one part of a useful system. These tutorials connect the model's building blocks to the machinery that serves requests: memory, scheduling, retrieval, and measurement.

I’m Noctis Zhang, a PhD student at the University of Massachusetts. This collection grew from my LLM Inference Wiki and now includes a deeper serving-systems series with worked examples and practical checks.

## Pick a reading path

### 1. Understand the model

Start with the [Getting Started introduction](/courses/llm-inference/getting-started/), then work through the foundations in order.

1. [Natural Language Processing](/courses/llm-inference/getting-started/what-is-nlp/)
2. [Transformer Models](/courses/llm-inference/getting-started/transformer-models/)
3. [Attention Mechanisms](/courses/llm-inference/getting-started/attention/)
4. [Tokens and Embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/)
5. [Models and Tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/)

### 2. Follow a request through a serving system

The [serving-systems series](/courses/llm-inference/systems/) assumes basic familiarity with Transformers. It explains the mechanisms before recommending optimizations.

1. [Prefill, decode, and the KV cache](/courses/llm-inference/systems/prefill-and-kv-cache/)
2. [Batching and scheduling](/courses/llm-inference/systems/batching-and-scheduling/)
3. [Quantization and speculative decoding](/courses/llm-inference/systems/quantization-and-speculation/)
4. [Benchmarking and serving](/courses/llm-inference/systems/benchmarking-and-serving/)

### 3. Make operational decisions

The [inference overview](/courses/llm-inference/overview/) connects latency, cost, quality, and safety. Use the [Latency Tuning](/courses/llm-inference/overview/latency/) and [Cost Management](/courses/llm-inference/overview/cost/) guides as practical checklists, not universal performance promises.

## How to use the tutorials

Read the equations alongside the worked examples. Numbers in hypothetical examples illustrate a calculation, not a measured result from my research. Follow the primary references when choosing an implementation: serving libraries and hardware change faster than the underlying trade-offs.

Each page has a table of contents, reading progress, a copy-link button, and chapter navigation. You can also [browse the full tutorial library](/courses/) or use the site search to find a specific mechanism.

## Sources and figure credits

The foundations and operational guides preserve the nine articles from the [original LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started.html). The serving-systems chapters are new educational writing, rather than previously published research.

The original Getting Started tutorial declares the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). Original figures are hosted locally where available and retain their source credits; third-party rights are not reassigned by this site's license. Unavailable source figures are identified on the relevant page.
