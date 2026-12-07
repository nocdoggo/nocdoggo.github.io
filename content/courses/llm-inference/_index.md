---
title: "LLM Inference"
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
  - Course
  - LLM Inference
summary: "Notes on NLP, Transformer models, attention, tokenization, and the latency and cost of LLM inference."
content_meta:
  content_type: Course
  difficulty: Beginner
  prerequisites:
    - Python
  trending: false
---

These are Noctis Zhang's LLM inference notes at UMass Boston, migrated from the original LLM Inference Wiki. The notes introduce the foundations of language models and the operational trade-offs involved in serving them.

## Getting Started

Start with the [Getting Started introduction](/courses/llm-inference/getting-started/), then read the five chapters in order:

1. [Natural Language Processing](/courses/llm-inference/getting-started/what-is-nlp/)
2. [Transformer Models](/courses/llm-inference/getting-started/transformer-models/)
3. [Attention Mechanisms](/courses/llm-inference/getting-started/attention/)
4. [Tokens and Embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/)
5. [Models and Tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/)

## Inference Overview

The [Overview](/courses/llm-inference/overview/) connects latency, cost, quality, and safety to platform decisions. Its operational guides are:

1. [Latency Tuning](/courses/llm-inference/overview/latency/)
2. [Cost Management](/courses/llm-inference/overview/cost/)

## Source and Scope

Original sources: <https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started.html> and <https://www.cs.umb.edu/~doggo/llm-inf-wiki/overview.html>. Each migrated page links to its original source.

The Getting Started tutorial declares the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). Third-party figures retain their own rights: verified reusable diagrams are stored locally with credits, while other figures are linked to their source rather than reproduced.

These notes preserve the nine existing articles. References in the original text to later chapters or a fuller tutorial are retained, but those materials and the reserved pipeline overview diagram are not part of this collection.
