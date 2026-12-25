---
title: "Overview"
type: docs
weight: 40
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
sidebar:
  open: true
---

Original article: [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/overview.html).

Start with the task. A customer waiting for a chat reply cares about the first visible word. A team summarizing thousands of reports may care more about finishing the batch before morning.

Both teams need accurate answers and a plan for handling sensitive data. Those requirements determine which shortcuts are acceptable.

Use the table below to choose what to measure before changing the model or server.

---

## What to measure {#key-pillars}

Run the same set of representative requests before and after each change.

- **Latency:** How long does the reader wait for the first token and for the full reply?
- **Cost:** What do you pay per completed request, including idle time and retries?
- **Quality:** Which answers still meet the task requirements after you change the model or prompt?
- **Safety:** Who can see the input, cached data, logs and output?

---

## Decision Matrix

These are starting points for an experiment. The right choice depends on your data, hardware and response targets.

| Scenario | Recommended Serving | Notes |
| --- | --- | --- |
| Interactive chat | A streaming server such as vLLM | Measure the first wait and the longest pauses during a reply. |
| Batch summarization | Asynchronous workers with dynamic batching | Allow longer waits for higher throughput and queue failed requests for retry. |
| On-device | A local runtime with a quantized model | Leave space for the cache and measure power use. |
| Regulated workflows | A service approved for the data involved | Verify access controls, retention rules and audit requirements. |

---

## Where to Go Next

If a reply takes too long, start with [Latency Tuning](/courses/llm-inference/overview/latency/). If a bill surprises you, use [Cost Management](/courses/llm-inference/overview/cost/). For the model behind those numbers, see [Getting Started](/courses/llm-inference/getting-started/).

---

*Migration note: Adapted from the original HTML article with revised examples and local course links. Shared navigation and decorative placeholders are omitted.*
