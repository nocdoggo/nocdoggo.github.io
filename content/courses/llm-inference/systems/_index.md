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
summary: "Trace the KV cache from a single reply to a busy server, then measure how scheduling and decoding affect latency and cost."
---

Your GPU has enough memory for a model and one conversation. Why does it run out when a few more people start typing?

The weights haven’t changed. Each conversation adds its own history, and the server needs room for every reply to grow. The first three lessons follow those histories from a single attention head to a pool of shared blocks. Next, we schedule requests, compute FlashAttention by hand and test what affects the time a reader waits.

## Before you begin

If you’ve used a chatbot, you can start with [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/). For a slower introduction, follow the [seven beginner lessons](/courses/llm-inference/first-steps/). No GPU or API account is required. The core Python exercises run offline with the standard library. The FlashAttention lesson also includes an optional PyTorch comparison.

For more detail on the model, see [Transformers](/courses/llm-inference/getting-started/transformer-models/), [attention](/courses/llm-inference/getting-started/attention/), [tokens and embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/) and [tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/).

Coming from [Attention Design](/courses/llm-inference/attention/)? Keep the eight KV heads from that example. We’ll see how the server allocates their histories when requests arrive at different times.

## Recommended reading order

| Step | Chapter | Question to answer |
| --- | --- | --- |
| 1 | [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/) | What does the model remember from the last token? |
| 2 | [KV Cache Management](/courses/llm-inference/systems/kv-cache-management/) | Can two six-token histories fit in eight slots? |
| 3 | [Prefix Trees and Cache Graphs](/courses/llm-inference/systems/kv-cache-graphs/) | Which blocks can I share, and which can I reclaim? |
| 4 | [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/) | Who gets the next turn on the GPU? |
| 5 | [FlashAttention from Scratch](/courses/llm-inference/systems/flashattention/) | How can a GPU compute attention without saving every score? |
| 6 | [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/) | When does a smaller representation or a draft model help? |
| 7 | [Benchmarking and Serving](/courses/llm-inference/systems/benchmarking-and-serving/) | What can I learn from a stream of timestamps? |

## Start from a symptom

* **Memory fills up:** try the [KV cache calculator](/courses/llm-inference/systems/prefill-and-kv-cache/#kv-cache-calculator) and compare the [live payload and allocated blocks](/courses/llm-inference/systems/kv-cache-management/#reconcile-the-memory-numbers).
* **A repeated prompt misses the cache:** check the [prefix and cache scope](/courses/llm-inference/systems/kv-cache-graphs/#before-sharing-a-real-cache).
* **An answer pauses when another prompt arrives:** look at [chunked prefill](/courses/llm-inference/systems/batching-and-scheduling/#chunked-prefill-limits-uninterrupted-work).
* **A busy server looks fast on average but feels slow:** compare the [wait for the first token with gaps during generation](/courses/llm-inference/systems/benchmarking-and-serving/#put-names-on-timestamps).

The examples use invented requests to make the arithmetic easy to check. For measurements on your own hardware, record the model, engine version and workload. The [latency](/courses/llm-inference/overview/latency/) and [cost](/courses/llm-inference/overview/cost/) guides can help you choose what to track.

**Begin:** [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/).
