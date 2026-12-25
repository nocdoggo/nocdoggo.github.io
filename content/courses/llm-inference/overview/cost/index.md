---
title: "Cost Management"
linkTitle: "Cost Management"
type: docs
weight: 2
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Original article: [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/overview/cost.html).

What did it cost to finish a request? For a rented server, divide the bill for a time interval by the number of successful replies in that interval. Include the idle time and retries you paid for.

For example, a hypothetical server costing \$2 per hour that finishes 1,000 requests in an hour costs \$0.002 per successful reply. If traffic halves and the server keeps running, that figure doubles.

---

## Key Metrics to Watch

- **Cost per 1,000 tokens:** Report input and output separately when the provider charges different rates.
- **Utilization:** Check compute activity and free KV blocks. An idle GPU and a full cache call for different fixes.
- **Scaling:** Count how often a worker starts up and shuts down before it handles enough requests to justify the warmup.

---

## Optimization Playbook

1. **Compare hardware:** Price the same workload on each candidate at a latency you can accept.
2. **Test smaller models or lower precision:** Check answer quality and total cost on the same tasks.
3. **Budget tokens:** Set prompt and reply limits, then check how often useful answers get cut short.
4. **Reuse work:** Separate [prefix reuse](/courses/llm-inference/systems/kv-cache-graphs/) from saving an entire answer. Check permissions and freshness before returning a saved result.

---

## Monitoring Checklist

Check these items after a pricing or traffic change:

- Compare cost per 1,000 tokens with utilization over the same period.
- Alert the team when spending exceeds the agreed budget.
- Test how quotas, retries and metering affect the bill.
- Document who handles a billing discrepancy or a missed service target.

Use [Latency Tuning](/courses/llm-inference/overview/latency/) to check whether cost savings made the service slower. [Model foundations](/courses/llm-inference/getting-started/) explains what the model computes.

---

*Migration note: Adapted from the original HTML article with revised examples and local course links. Shared navigation and decorative placeholders are omitted.*
