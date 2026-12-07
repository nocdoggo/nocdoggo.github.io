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
summary: "Start with plain-language inference lessons, then explore model foundations, serving systems, and practical trade-offs."
---

What happens between pressing Send and seeing an answer? Why do long conversations need more memory? And why can a model that starts quickly still take a long time to finish?

These tutorials connect those everyday questions to the machinery of language-model inference. I’m Noctis Zhang, a PhD student at the University of Massachusetts. The collection began as my LLM Inference Wiki; it now offers a beginner path as well as deeper technical chapters.

**New to the topic? [Start with Inference, Step by Step](/courses/llm-inference/first-steps/).** You do not need a GPU, an API account, or knowledge of neural-network mathematics. The first six lessons need no coding.

## Pick a reading path

### 1. Get the big picture

The [beginner path](/courses/llm-inference/first-steps/) builds one idea at a time, using short explanations, diagrams, hypothetical examples, and questions with answers.

1. [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/) — follow a question through prompt processing and generation.
2. [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/) — understand length limits and conversation memory.
3. [Choosing a Model](/courses/llm-inference/first-steps/choosing-a-model/) — connect the task, model size, and available hardware.
4. [Sampling and Output Length](/courses/llm-inference/first-steps/sampling-and-output/) — see why answers vary and how they stop.
5. [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/) — separate the initial wait from the speed of the stream.
6. [Retrieval Without Retraining](/courses/llm-inference/first-steps/retrieval-and-rag/) — give a model useful evidence from documents.
7. [Measure a Token Stream](/courses/llm-inference/first-steps/measure-a-token-stream/) — practice timing arithmetic on paper or with optional Python.

### 2. Understand the model's building blocks

The [model foundations](/courses/llm-inference/getting-started/) go further into the mathematics and code. Read these when you want to know how the model represents and processes information.

1. [Natural Language Processing](/courses/llm-inference/getting-started/what-is-nlp/)
2. [Transformer Models](/courses/llm-inference/getting-started/transformer-models/)
3. [Attention Mechanisms](/courses/llm-inference/getting-started/attention/)
4. [Tokens and Embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/)
5. [Models and Tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/)

### 3. Follow requests through a serving system

The [serving-systems series](/courses/llm-inference/systems/) assumes familiarity with Transformers. It explains the mechanisms before recommending optimizations.

1. [Prefill, decode, and the KV cache](/courses/llm-inference/systems/prefill-and-kv-cache/)
2. [Batching and scheduling](/courses/llm-inference/systems/batching-and-scheduling/)
3. [Quantization and speculative decoding](/courses/llm-inference/systems/quantization-and-speculation/)
4. [Benchmarking and serving](/courses/llm-inference/systems/benchmarking-and-serving/)

### 4. Make operational decisions

The [inference overview](/courses/llm-inference/overview/) connects latency, cost, quality, and safety. Use the [Latency Tuning](/courses/llm-inference/overview/latency/) and [Cost Management](/courses/llm-inference/overview/cost/) guides as practical checklists, not universal performance promises.

## How to use the tutorials

Start with the short explanation, then work through the example. If a term is unfamiliar, use the [beginner glossary](/courses/llm-inference/first-steps/#keep-these-words-nearby). A quick-check answer is there to help you reason, not to test whether you memorized jargon.

Numbers in hypothetical examples illustrate calculations, not measured model performance or results from my research. Follow the primary references when choosing an implementation: serving libraries and hardware change faster than the underlying trade-offs.

Each article has a table of contents, reading progress, and a copy-link button. You can [browse the full tutorial library](/courses/) or use the site search to find a particular question or mechanism.

## Sources and figure credits

The foundations and operational guides preserve the nine articles from the [original LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started.html). The beginner and serving-systems chapters are new educational writing, not previously published research. Diagrams in the beginner path were created for these tutorials.

The original Getting Started tutorial declares the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). Original figures are hosted locally where available and retain their source credits; third-party rights are not reassigned by this site's license. Unavailable source figures are identified on the relevant page.
