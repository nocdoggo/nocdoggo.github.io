---
title: "Batching and Scheduling"
linkTitle: "Batching and Scheduling"
type: docs
weight: 32
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Understand continuous batching, chunked prefill, paged KV storage, and the latency tradeoffs behind a serving scheduler."
---

A serving engine does not merely call a model repeatedly. It chooses which requests advance, how much work each receives, and where their state lives. Those choices determine whether a short chat request is responsive while a long document is being processed. Start with the [KV-memory budget](/courses/llm-inference/systems/prefill-and-kv-cache/): a scheduler cannot admit unlimited work simply because another request has arrived.

## Static batches versus changing membership

A **static batch** groups requests and keeps that membership until the batch finishes. It is simple and can work well for offline jobs with similar lengths. But if one request needs a short answer and another needs hundreds of tokens, finished members cannot necessarily be replaced. Padding or inactive positions may consume resources, and new work waits outside the batch.

**Continuous batching**, also called iteration-level batching, revisits membership between model iterations. Completed requests leave; waiting requests may enter when token, sequence, and memory budgets permit. The PagedAttention paper explains why this is a better fit for variable-length generation.[^paged]

Continuous batching is not equivalent to collecting more HTTP requests in a fixed waiting window. Nor does it mean interrupting an executing GPU kernel halfway through. Admission normally happens at scheduling boundaries. A request can still wait many iterations when the engine lacks capacity or policy favors other work.

| Question | Static batch | Continuous batch |
| --- | --- | --- |
| When can membership change? | Usually after the batch completes | Between scheduling iterations |
| What happens after a short response finishes? | Its position may remain unused | Capacity can be reassigned |
| What remains difficult? | Length mismatch and batch-level waiting | Fairness, KV growth, and prefill/decode interference |
| Where can it be sensible? | Predictable offline groups | Variable-length online arrivals |

### A tiny illustrative queue timeline

Assume two decode slots. A and B are ready before round 1 and need four and one **remaining** tokens respectively. C becomes ready before round 2 and needs two. Prompt processing is deliberately omitted. Each normalized round advances each scheduled sequence by one token; rounds are not equal-duration GPU measurements.

| Round | Static membership | C's state | Continuous membership | C's state |
| --- | --- | --- | --- | --- |
| 1 | A1, B1; B finishes | Not ready | A1, B1; B finishes | Not ready |
| 2 | A2, empty | Waiting | A2, C1 | Running |
| 3 | A3, empty | Waiting | A3, C2; C finishes | Done |
| 4 | A4, empty; A finishes | Waiting | A4, empty; A finishes | Done |
| 5 | C1, empty | Running | No work | Done |
| 6 | C2, empty; C finishes | Done | No work | Done |

Both policies produce seven useful token-slot advances. Static membership leaves five empty slot-rounds before all work finishes; continuous membership leaves one. This illustrates replacement, not a claimed speedup. In a real system, changing batch size changes iteration duration, and C's prefill also competes for resources.

## Chunked prefill limits uninterrupted work

Consider an existing stream waiting for its next decode step while a large prompt arrives. Processing that entire prompt in one iteration may create a long pause for the stream. **Chunked prefill** splits the prompt's new positions across several iterations so decode work can be scheduled between or alongside those chunks.

Chunking preserves attention to the earlier prefix. It does not truncate the prompt, reset positions, or divide the request into independent documents. Later chunks use cached earlier positions with the correct causal mask. The request generally cannot produce its first output until the necessary prompt processing finishes.

vLLM's V1 optimization guide describes a decode-prioritized policy that uses the remaining per-iteration token budget for prefill chunks.[^tuning] The exact policy and supported combinations depend on the installed version; the underlying tradeoff is broader than a particular default.

For a **hypothetical accounting example**, let the iteration budget be 512 new token positions. Thirty-two ordinary decode sequences consume 32 positions, leaving at most 480 for prefill. A 1,200-token uncached prompt could be processed as 480, 480, and 240 positions if those decode demands persist and no other constraint intervenes. It still performs 1,200 positions of prefill work. A smaller chunk bounds competing work per iteration but may postpone that prompt's first token.

A token budget is not a millisecond budget. One decode position attending to a long context can cost more than one attending to a short context. Batch shape, kernels, and communication also matter. Measure iteration duration and stream gaps rather than assuming every token has equal service time.

## Paging and FlashAttention solve different problems

These techniques both improve memory behavior, but at different levels:

| Technique | Main concern | What it does not provide |
| --- | --- | --- |
| Paged KV management / PagedAttention | Where persistent per-request KV blocks live and how attention accesses them | Free capacity or an automatic latency policy |
| FlashAttention | Moving data through the memory hierarchy during attention computation | Request admission, tenant isolation, or prefix eviction |
| Continuous batching | Which requests advance in an iteration | A guarantee that every request meets its deadline |
| Chunked prefill | How much prompt work runs before scheduling again | A smaller semantic context |

PagedAttention maps logical token blocks to physical KV blocks that need not be contiguous. Blocks can be allocated on demand, shared where valid, and reclaimed when safe. With a hypothetical 16-token block size, lengths 17 and 31 occupy 32 slots each: 64 allocated slots for 48 live positions. Paging limits this kind of tail waste; it does not eliminate it. The paper also discusses reference counting, copy-on-write, and preemption.[^paged]

FlashAttention computes dense attention using tiling and an online softmax reduction, avoiding materialization of the full quadratic attention-score matrix in high-bandwidth memory.[^flash] Its dense algorithm is exact attention rather than a context-dropping approximation, although floating-point operation order can affect numerical results. Dense arithmetic still grows quadratically during full-sequence attention. Paging and IO-efficient attention kernels can coexist; compatibility is an implementation question, not an either/or conceptual choice.

## Head-of-line blocking and fairness

**Head-of-line blocking** occurs when work at the front prevents other ready work from progressing. It appears at several levels: a static batch waits for its longest response, a long prefill delays decode, or a memory-hungry queued request prevents smaller ones from being admitted under strict FIFO.

Bypassing a large request can improve short-request latency but starve large requests. Decode priority can protect active streams while new requests accumulate. Priority classes, aging, bounded queues, and reserved service shares can help, but none create more compute. Cancellation must release state promptly; otherwise abandoned requests consume the very capacity intended for live users.

Memory pressure adds another feedback loop. Too many admitted sequences grow their KV caches, trigger preemption or recomputation, and extend latency. vLLM documents that recomputation can harm end-to-end performance.[^tuning] Raising the memory allocation ceiling blindly is not a substitute for checking physical headroom and co-located workloads.

## Design an experiment around an SLO

Define the service-level objective first. A **hypothetical** interactive objective might require p95 TTFT below 800 ms and p95 per-request TPOT below 50 ms, with a separately bounded failure rate. These are example product requirements, not recommended universal thresholds. Maximizing output tokens per second while missing either latency target is not success.

Use a fixed model, tokenizer, sampling policy, hardware allocation, and arrival trace. The following is a proposed experiment matrix, not benchmark data:

| Variable | Illustrative comparison | Keep fixed / observe |
| --- | --- | --- |
| Workload | 256 versus 4,096 input tokens; 128 versus 512 requested output tokens | Check context limits; record actual lengths and stopping |
| Active-sequence cap | 4, 8, then 16 if safe | Same arrival rate; observe queue wait and KV pressure |
| Prefill allowance | Small, medium, large supported token budgets | Same sequence cap; observe TTFT and decode-gap tails |
| Prefix reuse | Controlled cold versus reusable prefixes | Same trust scope; record reused tokens and residency |
| Arrival pattern | Steady arrivals versus a bounded burst | Same workload mixture; observe recovery and rejection |

Change one factor first, then test interactions near the useful operating region. Include short/long mixtures: uniform prompts can hide interference. Repeat runs and report request counts, percentiles, errors, preemptions, and memory, not only averages. Stop increasing load if queues grow without recovery, memory headroom disappears, or predefined error limits are crossed.

The desired result is a sustainable operating point with acceptable tails and explicit admission behavior, not the largest batch the engine can briefly survive.

## Primary references

[^paged]: Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/html/2309.06180v1), especially §§2.3 and 4.
[^flash]: Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/html/2205.14135v2), especially §§2–3.
[^tuning]: vLLM, [Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/), especially Preemption and Chunked Prefill. Consult documentation matching the deployed version.

**Previous:** [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/) · **Next:** [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/).
