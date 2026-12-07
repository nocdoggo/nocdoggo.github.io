---
title: "Why Replies Are Slow"
linkTitle: "Why Replies Are Slow"
type: docs
weight: 5
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Separate the wait for a reply, the pace of its stream, and occasional stalls so you can measure the right problem."
---

## Your first-minute takeaways

- Waiting for the first word and watching a slow stream are different symptoms.
- A busy service can finish more work overall while making one person wait longer.
- Measure where the time goes before choosing an intervention.

A reply that feels slow may have a long blank beginning, arrive steadily but slowly, or pause halfway through. Those experiences need different explanations. This page uses an invented timeline; no running model or load-testing engine is required.

## Follow the request, not just the model

**Latency** means elapsed time for one request or stage. **Throughput** means work completed per unit of time across a system, such as successful requests per second or output tokens per second.

Think of a cafe. Your wait for a drink is latency; drinks served per minute is throughput. Preparing several drinks together may raise the cafe's throughput without getting yours ready sooner. The analogy has limits: model requests share hardware and memory, and their lengths vary; there is no fixed recipe time per reply.

A typical request passes through several boundaries:

1. **Network:** the request travels from the application to the service.
2. **Queue:** it waits for a turn or enough available resources.
3. **Prefill:** the model processes the prompt to prepare generation.
4. **Decode:** it repeatedly generates the next token, a small piece of text.
5. **Delivery and completion:** output travels back and the service signals that the request is finished.

A **tool call**, such as asking another system for a calculation, adds work outside token generation. Retrieval can add a search before prefill. A tool can also interrupt a conversation and be followed by another model request. Mark those boundaries separately instead of blaming every pause on decode.

## What input and output length change

Prefill is generally the prompt-processing cost: more input tokens usually mean more work, although cached input and implementation choices affect the result. Output length controls how much repeated decode work follows. Asking for a shorter answer can reduce that work; merely lowering a cap does nothing if the answer already ends below it.

The **key-value (KV) cache** stores intermediate information about earlier tokens so the model need not recompute all of it each step.[^cache] It is working memory, not a store of verified answers.

Long conversations and many active requests can use substantial KV memory. **Attention**, the mechanism for using earlier context, may also need to read more stored information when context is long. Avoid assuming that only model size matters, or that caching makes an arbitrarily long prompt free.

## Worked hypothetical timeline

Suppose a request starts at **0 seconds**. We observe four individual output tokens at **0.40, 0.50, 0.60, and 0.70 seconds**, then a completion signal at **0.72 seconds**. These times are invented, not a performance result.

| Measurement | Arithmetic | Result |
| --- | --- | ---: |
| Time to first token (TTFT) | 0.40 minus 0 | 400 ms |
| Three inter-token gaps | 0.50 minus 0.40; 0.60 minus 0.50; 0.70 minus 0.60 | 100 ms each |
| Time per output token after the first (TPOT) | (0.70 minus 0.40) divided by 3 | 100 ms |
| End-to-end latency (E2E) | 0.72 minus 0 | 720 ms |

![On a hypothetical timeline, the first token arrives at 400 milliseconds, three more at 500, 600, and 700, and completion follows at 720.](stream-timing.svg)

*The blank wait, the later token gaps, and the final completion tail are different parts of the experience.*

One millisecond, written **ms**, is one thousandth of a second. TTFT covers the wait up to the first output token. TPOT here averages the gaps after that token: **four tokens have three gaps**, so do not divide the 300 ms interval by four. A one-token response has undefined TPOT because it has no such gap; do not record it as zero.

E2E includes the final 20 ms after the last token. Measuring until the last token instead would answer a different question. Use one clock and a stated observation boundary, such as arrival at the client application.

A stream can send **chunks**, messages containing multiple tokens or only metadata. Chunk arrivals are not individual token timestamps. If only chunks are visible, report chunk timing rather than inventing token times. NVIDIA's metrics documentation uses response-level definitions, including token-normalized inter-token latency; check those conventions before comparing numbers.[^metrics]

## Match the symptom to a small experiment

These are clues, not diagnoses. Client timing alone cannot separate a server queue from prompt processing.

| Symptom | Measure or inspect | Likely intervention to test |
| --- | --- | --- |
| Long wait before output | TTFT, prompt length, queue or retrieval time if available | Remove irrelevant prompt text; investigate queue or search delays |
| Steadily slow stream | Individual gaps or clearly labeled chunk intervals | Compare an appropriate smaller model under the same conditions |
| Intermittent pauses | Longest gaps, tool boundaries, delivery grouping | Check whether delivery groups tokens; separate tool time and competition for shared resources |
| Smooth stream but late finish | Output count and completion time | Request less output; investigate the completion tail |

**Batching** means processing work from multiple requests together. It can increase aggregate throughput through shared hardware use, but does not guarantee faster individual replies. More simultaneous requests may instead increase queueing or memory pressure. [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/) explains that tradeoff in more detail.

Change **one factor at a time**, keeping the other conditions comparable. Record actual input and output lengths, model and settings, and whether the service was busy. Check answer quality too: a fast incomplete answer is not an improvement.

Report errors and timeouts alongside successful timings. Also report slow-tail behavior, not just the average: a **95th percentile** is a value at or below which roughly 95% of observations fall. Include sample counts; a handful of replies cannot support a reliable tail estimate. [Benchmarking and Serving](/courses/llm-inference/systems/benchmarking-and-serving/) develops these measurement rules.

## Quick check

**Question:** A service's total output tokens per second increases after batching. Must your TTFT decrease?

**Answer:** No. Throughput describes combined work, while TTFT describes your wait. Queueing and shared resources can make that wait longer.

## Primary references

[^metrics]: NVIDIA, [GenAI-Perf: Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html#metrics). GenAI-Perf is being phased out; this is a definitions reference, not an installation recommendation.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), for KV reuse and memory/latency tradeoffs.

[First-steps guide](/courses/llm-inference/first-steps/) · **Previous:** [Sampling and Output Length](/courses/llm-inference/first-steps/sampling-and-output/) · **Next:** [Retrieval Without Retraining](/courses/llm-inference/first-steps/retrieval-and-rag/).
