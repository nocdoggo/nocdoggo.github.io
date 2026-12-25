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

## Where did the time go? {#your-first-minute-takeaways}

- Waiting for the first word and watching a slow stream are different symptoms.
- A busy service can finish more work overall while making one person wait longer.
- Compare the longest pause with the average gap between tokens.

Did you wait a long time for the first word, or did the reply pause halfway through? We can tell those problems apart using a few timestamps from an invented request.

## Follow the request, not just the model

**Latency** means elapsed time for one request or stage. **Throughput** means work completed per unit of time across a system, such as successful requests per second or output tokens per second.

At a café, your wait for a drink is **latency**. The number of drinks the barista serves per minute is **throughput**. Preparing several orders together might increase throughput without shortening your own wait.

A typical request passes through several boundaries:

1. **Network:** the request travels from the application to the service.
2. **Queue:** it waits for a turn or enough available resources.
3. **Prefill:** the model processes the prompt to prepare generation.
4. **Decode:** it repeatedly generates the next token, a small piece of text.
5. **Delivery and completion:** output travels back and the service signals that the request is finished.

A **tool call**, such as asking another system for a calculation, adds work outside token generation. Retrieval can add a search before prefill. A tool can also interrupt a conversation and be followed by another model request. Mark those boundaries separately instead of blaming every pause on decode.

## What input and output length change

A longer prompt usually adds prefill work. A matching prefix in the cache can save some of it. A shorter answer means fewer decode steps, but lowering a limit makes no difference if every answer already ends below it.

The **key-value (KV) cache** stores intermediate information about earlier tokens so the model need not recompute all of it each step.[^cache] It is working memory, not a store of verified answers.

Long conversations and many active requests can use substantial KV memory. **Attention**, the mechanism for using earlier context, may also need to read more stored information when context is long. Avoid assuming that only model size matters, or that caching makes an arbitrarily long prompt free.

## Worked hypothetical timeline

Suppose a request starts at **0 seconds**. We observe four individual output tokens at **0.40, 0.50, 0.60, and 0.70 seconds**, then a completion signal at **0.72 seconds**. These times are invented, not a performance result.

| Measurement | Arithmetic | Result |
| --- | --- | ---: |
| Time to first token (TTFT) | 0.40 minus 0 | 400 ms |
| Three inter-token gaps | 0.50 minus 0.40, 0.60 minus 0.50, 0.70 minus 0.60 | 100 ms each |
| Time per output token after the first (TPOT) | (0.70 minus 0.40) divided by 3 | 100 ms |
| End-to-end latency (E2E) | 0.72 minus 0 | 720 ms |

![On a hypothetical timeline, the first token arrives at 400 milliseconds, three more at 500, 600, and 700, and completion follows at 720.](stream-timing.svg)

*The blank wait, the later token gaps, and the final completion tail are different parts of the experience.*

One millisecond (ms) is a thousandth of a second. TTFT measures the initial wait. To get TPOT, divide the next 300 ms by three because **four tokens have three gaps**. A one-token reply has no gap, so its TPOT is undefined.

E2E includes the final 20 ms after the last token. Measuring until the last token instead would answer a different question. Use one clock and a stated observation boundary, such as arrival at the client application.

A **chunk** in a stream can hold several tokens or just metadata. If all you can observe is when each chunk arrives, report those times. Check whether your measurement tool divides each interval by the number of tokens in the chunk before comparing results.[^metrics]

## Match the symptom to a small experiment

These are clues, not diagnoses. Client timing alone cannot separate a server queue from prompt processing.

| Symptom | Measure or inspect | Likely intervention to test |
| --- | --- | --- |
| Long wait before output | TTFT, prompt length, queue or retrieval time | Trim irrelevant text and check queue and search delays |
| Steadily slow stream | Individual gaps or clearly labeled chunk intervals | Compare an appropriate smaller model under the same conditions |
| Intermittent pauses | Longest gaps, tool calls, chunk sizes | Separate time in tools from delays in delivery or resource contention |
| Smooth stream but late finish | Output count and completion time | Ask for less output and check the delay after the last token |

**Batching** means processing work from multiple requests together. It can increase aggregate throughput through shared hardware use, but does not guarantee faster individual replies. More simultaneous requests may instead increase queueing or memory pressure. [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/) explains that tradeoff in more detail.

Change **one factor at a time**, keeping the other conditions comparable. Record actual input and output lengths, model and settings, and whether the service was busy. Check answer quality too: a fast incomplete answer is not an improvement.

Include failures and timeouts. A **95th percentile** is a value at or below which roughly 95% of the observations fall. Give the sample count too. A few replies tell you little about rare delays. See [Benchmarking and Serving](/courses/llm-inference/systems/benchmarking-and-serving/) for a worked example.

## Quick check

**Question:** A service's total output tokens per second increases after batching. Must your TTFT decrease?

**Answer:** No. Throughput describes combined work, while TTFT describes your wait. Queueing and shared resources can make that wait longer.

## Primary references

[^metrics]: NVIDIA, [GenAI-Perf: Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html#metrics). NVIDIA is phasing out GenAI-Perf. The link documents the definitions used here.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), for KV reuse and memory/latency tradeoffs.

[First-steps guide](/courses/llm-inference/first-steps/) · **Previous:** [Sampling and Output Length](/courses/llm-inference/first-steps/sampling-and-output/) · **Next:** [Retrieval Without Retraining](/courses/llm-inference/first-steps/retrieval-and-rag/).
