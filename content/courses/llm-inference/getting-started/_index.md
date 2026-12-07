---
title: "Getting Started"
type: docs
weight: 10
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
sidebar:
  open: true
---

Original article: [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started.html).

Every inference request begins long before the model produces a single word. Text has to be tokenized, those tokens have to warm the network through prefill, and only then can attention produce coherent output. This chapter ties those phases together so new operators, product partners, and incident responders share the same mental model.

The linked subpages double-click on each stage with deeper explanations, engineering tactics, and plain language summaries you can reuse with stakeholders. Start here to orient yourself, then walk through the steps in order.

---

## About Transformers

**Transformers** is an NLP package developed by Hugging Face that supports loading the vast majority of current pre-trained models. With the rise of large-scale language models such as BERT and GPT, more and more companies and researchers are adopting the Transformers library to build NLP applications.

This tutorial aims to help NLP beginners quickly become familiar with the usage of the Transformers library, and guide readers step by step to build their own models and complete various NLP tasks through examples.

Readers only need to be familiar with the Python language and do not need to master the use of deep learning packages such as Keras and PyTorch in advance.

We hope this tutorial can help you

*Note: This tutorial focuses only on processing text modality. For multimodal methods, please refer to the relevant documentation.*

### License

This tutorial is open sourced under the Apache License, Version 2.0.

---

## Five-Stage Learning Path

1. [Understand tokens](/courses/llm-inference/getting-started/what-is-nlp/) to estimate context budgets, API spend, and how different tokenizers behave.
2. [Learn Transformer models](/courses/llm-inference/getting-started/transformer-models/) to understand the architecture that powers modern NLP.
3. [Follow attention](/courses/llm-inference/getting-started/attention/) to see how the model turns caches into relevant predictions and how to keep it focused.
4. [Master tokens and embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/) to understand the mathematical foundations of how language becomes vectors that transformers can process.
5. [Implement models and tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/) to understand how to load, save, and customize transformer models and their tokenization strategies.

---

## Key Takeaways from Each Step

### Tokens: Speak the Model's Language

Tokens are the accounting unit for both cost and quality. You will learn how different tokenizers split the same sentence, why the tokenizer version must stay in lockstep with the model, and how to instrument token counts in CI and production dashboards.

### Prefill: Prime the Memory

Prefill converts token IDs into keys and values the model will reuse later. Expect guidance on normalization pipelines, batching strategy, cache storage, and the observability metrics that separate prefill time from decoding time.

### Attention: Keep the Conversation Coherent

With caches ready, attention layers decide which context matters for the next token. The deep dive explains the math, how to read heatmaps, and which optimizations (FlashAttention, multi-query attention, attention sinks) are worth experimenting with in production.

---

## Checklist Before Moving On

- **Token literacy:** You can estimate token counts, name the tokenizer in use, and explain why mismatches break inference.
- **Prefill observability:** You have a plan to instrument stage timings, cache hit ratios, and truncation safeguards.
- **Attention narrative:** You can explain attention to engineers and non-technical partners, including the levers that affect latency and reliability.

When those boxes are checked, jump to the [Overview summary](/courses/llm-inference/overview/) for platform tradeoffs and then explore deeper topics like [Latency Tuning](/courses/llm-inference/overview/latency/) or [Cost Management](/courses/llm-inference/overview/cost/) armed with a solid foundation.

---

*Migration and license: Reformatted from the original HTML article into Markdown, with local course links and figure-source notices. Shared navigation and decorative placeholders are omitted. The [Getting Started introduction](/courses/llm-inference/getting-started/#license) states that this tutorial is open sourced under the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). This does not grant rights to third-party figures; individual figure notices apply.*
