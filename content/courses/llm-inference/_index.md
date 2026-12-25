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
summary: "Follow a chatbot reply from the first token to a busy server. Work out how much memory it needs and what makes a reader wait."
---

Why does a chatbot sometimes answer right away and then slow down halfway through a sentence?

I’m Noctis Zhang, a PhD student at the University of Massachusetts. I started the LLM Inference Wiki to work through questions like this one. In these lessons, we’ll follow a reply from your first message to the server that handles it alongside other requests.

**New to the topic? [Start with Inference, Step by Step](/courses/llm-inference/first-steps/).** The first six lessons need no coding. You can do the seventh on paper or with Python, without a GPU or an API account.

## Pick a reading path

### 1. Get the big picture

In the [beginner lessons](/courses/llm-inference/first-steps/), you’ll count tokens, compare two models and time a reply.

1. [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/): follow a question through prompt processing and generation.
2. [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/): understand length limits and conversation memory.
3. [Choosing a Model](/courses/llm-inference/first-steps/choosing-a-model/): connect the task, model size, and available hardware.
4. [Sampling and Output Length](/courses/llm-inference/first-steps/sampling-and-output/): see why answers vary and how they stop.
5. [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/): separate the initial wait from the speed of the stream.
6. [Retrieval Without Retraining](/courses/llm-inference/first-steps/retrieval-and-rag/): give a model useful evidence from documents.
7. [Measure a Token Stream](/courses/llm-inference/first-steps/measure-a-token-stream/): practice timing arithmetic on paper or with optional Python.

### 2. Understand the model's building blocks

The [model foundations](/courses/llm-inference/getting-started/) go further into the mathematics and code. Read these when you want to know how the model represents and processes information.

1. [Natural Language Processing](/courses/llm-inference/getting-started/what-is-nlp/)
2. [Transformer Models](/courses/llm-inference/getting-started/transformer-models/)
3. [Attention Mechanisms](/courses/llm-inference/getting-started/attention/)
4. [Tokens and Embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/)
5. [Models and Tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/)

### 3. Compare attention designs

In [Attention Design](/courses/llm-inference/attention/), we follow one query through several layers that use information differently. A useful starting question is whether two implementations should give the same answer at all.

1. [Masks and positions](/courses/llm-inference/attention/masks-and-positions/): place a new query after a cached prefix.
2. [Shared and latent keys](/courses/llm-inference/attention/sharing-keys/): work out how much history to store.
3. [Sparse attention](/courses/llm-inference/attention/sparse-attention/): choose which keys to read.
4. [Linear and recurrent attention](/courses/llm-inference/attention/linear-attention/): replace the list of keys with a running state.
5. [Testing attention](/courses/llm-inference/attention/correctness/): check outputs, gradients and task quality.
6. [Measuring efficiency](/courses/llm-inference/attention/efficiency/): time prompt processing and single-token decoding separately.

### 4. Follow requests through a serving system {#3-follow-requests-through-a-serving-system}

The [serving systems series](/courses/llm-inference/systems/) starts with three lessons on the KV cache. Follow one question through all three, then see how a server handles competing requests.

1. [Prefill, decode and the KV cache](/courses/llm-inference/systems/prefill-and-kv-cache/)
2. [KV cache management](/courses/llm-inference/systems/kv-cache-management/)
3. [Prefix trees and cache graphs](/courses/llm-inference/systems/kv-cache-graphs/)
4. [Batching and scheduling](/courses/llm-inference/systems/batching-and-scheduling/)
5. [FlashAttention from scratch](/courses/llm-inference/systems/flashattention/)
6. [Quantization and speculative decoding](/courses/llm-inference/systems/quantization-and-speculation/)
7. [Benchmarking and serving](/courses/llm-inference/systems/benchmarking-and-serving/)

### 5. Make operational decisions {#4-make-operational-decisions}

The [inference overview](/courses/llm-inference/overview/) connects latency, cost, quality, and safety. Use the [Latency Tuning](/courses/llm-inference/overview/latency/) and [Cost Management](/courses/llm-inference/overview/cost/) guides to choose measurements for your own workload.

## How to use the tutorials

Start with the short explanation, then work through the example. If a term is unfamiliar, use the [beginner glossary](/courses/llm-inference/first-steps/#keep-these-words-nearby). Try each question before reading the answer.

Numbers in hypothetical examples illustrate calculations, not measured model performance or results from my research. Follow the primary references when choosing an implementation: serving libraries and hardware change faster than the underlying trade-offs.

Each article has a table of contents, reading progress, and a copy-link button. You can [browse the full tutorial library](/courses/) or use the site search to find a particular question or mechanism.

## Sources and figure credits

The foundations and operational guides adapt nine articles from the [original LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started.html). I wrote the beginner, attention design and serving lessons for this site. The new attention diagrams use the worked examples in the text. The workstation timings are local measurements, not results from the cited papers.

The original Getting Started tutorial declares the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). Original figures are hosted locally where available and retain their source credits. Third-party rights are not reassigned by this site's license.
