---
title: 'Context-Demand-Aware Control for N-gram Transformers'
authors:
  - Wuyang Zhang
  - Que Anh Pham
  - Sonal Dattraj Doiphode
  - Shichao Pei
date: '2026-12-22'
publication_types: ['paper-conference']
publication:
  name: 'International Conference on Learning Representations (ICLR 2027), accepted'
  short_name: 'ICLR 2027'
  preprint_date: true
featured: true
feature_order: 1
research_topic: systems
summary: >-
  How much context does a model need for the next prediction? We use a short
  sequence of nearby tokens to estimate certainty at each position. As the model
  reads through its layers, it updates that estimate and adjusts how far to look
  back and how much weight to give nearby tokens.
hugoblox:
  ids:
    arxiv: '2612.37972'
links:
  - type: code
    label: Code
    url: https://github.com/nocdoggo/ngram-context-control
---

## Research in brief

{{< param summary >}}

The same score controls how much attention output each layer adds and how much of the original embedding it brings back. To check what the score captures, we limited the model to 128 tokens of context. Predictions at low-certainty positions suffered more than those at high-certainty positions.

At 1.3 billion parameters, held-out perplexity fell from 13.79 to 12.75 across three training runs. Training took 3.1% longer. The comparison measures language modeling in the N-gram architectures we tested.

## Publication

**Wuyang Zhang, Que Anh Pham, Sonal Dattraj Doiphode and [Prof. Shichao Pei](https://scpei.github.io/).** Accepted at **ICLR 2027**. We first posted the preprint on December 22, 2026.

[Read the paper](https://arxiv.org/abs/2612.37972) · [View the code](https://github.com/nocdoggo/ngram-context-control)
