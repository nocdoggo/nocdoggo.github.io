---
title: "Latency Tuning"
linkTitle: "Latency Tuning"
type: docs
weight: 1
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
summary: "Track the wait for the first token and the pauses that follow."
---

If the first word takes too long to appear, check the queue and prompt processing. If the reply stalls halfway through, look at the gaps between tokens. Measure both before you change the server.

Compare the same requests at the same arrival rate. Otherwise a shorter prompt or a quieter queue can look like a faster model.

---

## What to time {#key-metrics-to-watch}

- **Time to first token (TTFT):** Measure from submission to the first output token. Separate queueing, prompt processing and model warmup where possible.
- **Time between tokens:** Check typical gaps and the longest pauses. Measure aggregate tokens per second separately.
- **Queue wait:** Check how long requests sit at the gateway or wait for a batch.

---

## What to try first {#optimization-playbook}

1. **Repeated prompts:** Measure how much input actually matches an authorized [cached prefix](/courses/llm-inference/systems/kv-cache-graphs/).
2. **Queue delays:** Shorten the batching window and see how much throughput you lose. Test interactive and background traffic together.
3. **Slow decode:** Try [speculative decoding](/courses/llm-inference/systems/quantization-and-speculation/) if the model spends most of its time generating tokens. Count how many draft tokens the target accepts.
4. **Multiple GPUs:** Check how much time the workers spend exchanging tensors before increasing the number of devices.

---

## Before you ship a change {#monitoring-checklist}

- Dashboards break down latency by stage (gateway, batcher, model, post-processing).
- Alerts cover first-token latency, gaps and queue depth at the thresholds you tested.
- Replay uses approved or synthetic prompts across a range of lengths.
- You can roll back a kernel or precision change if it makes replies slower or less accurate.

The [overview](/courses/llm-inference/overview/) compares workloads. [Cost Management](/courses/llm-inference/overview/cost/) looks at the price of reducing those waits.

---

*Adapted from my [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/overview/latency.html).*
