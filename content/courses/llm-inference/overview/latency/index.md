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
---

Original article: [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/overview/latency.html).

Inferencing feels delightful when responses stream back almost instantly. This playbook captures how to squeeze unnecessary milliseconds out of the path from prompt to token output without sacrificing quality or safety.

Use these tactics as a reference when diagnosing latency regressions, planning hardware rollouts, or negotiating SLOs with stakeholders.

---

## Key Metrics to Watch

- **Time to first token (TTFT):** Impacted by prompt size, caching, and model warmup; keep under 500 ms for chat UX.
- **Tokens per second:** Track both median and p95 throughput to confirm decoding and networking keep pace with demand.
- **Queue wait:** Monitor batching queues or gateway buffers to ensure autoscaling policies trigger before users feel backpressure.

---

## Optimization Playbook

1. **Cache aggressively:** Persist compiled model weights, tokenizer state, and frequent prompts. Activate paged attention or KV cache reuse where supported.
2. **Tune batching windows:** Start with 20–40 ms windows, then adjust for your latency SLO. Combine with request priority queues to keep interactive traffic snappy.
3. **Right-size decoding:** Prefetch logits with speculative decoding or draft models; cap max tokens to prevent runaway responses.
4. **Exploit hardware features:** Align tensor parallelism with GPU topology, pin processes to NUMA nodes, and enable network offload for multi-host deployments.

---

## Monitoring Checklist

Before shipping changes, verify:

- Dashboards break down latency by stage (gateway, batcher, model, post-processing).
- Alerting covers TTFT, TPS, and queue depth with environment-specific thresholds.
- Load test scripts replay real prompts and measure degradation as context length grows.
- Rollback plan exists for quantization or kernel upgrades that regress performance.

Pair these practices with [the overview summary](/courses/llm-inference/overview/) for stakeholder context and hop to [Cost Management](/courses/llm-inference/overview/cost/) when you need to balance spend versus speed.

---

*Migration note: Reformatted from the original HTML article into Markdown, with local course links. Shared navigation and decorative placeholders are omitted.*
