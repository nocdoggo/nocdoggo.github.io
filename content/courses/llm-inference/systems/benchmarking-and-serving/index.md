---
title: "Benchmarking and Serving"
linkTitle: "Benchmarking and Serving"
type: docs
weight: 34
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Define streaming latency precisely, analyze synthetic traces offline, and report sustainable throughput, memory, and cost."
---

An inference benchmark is a contract about what was measured: workload, arrival process, observation boundary, and success criteria. A fast kernel is not necessarily a responsive service, and a service that finishes many tokens can still leave most users waiting. This chapter turns the preceding optimizations into falsifiable experiments without requiring a running model.

## Put names on timestamps

For one request, let `t0` be the client send time, `t1 ... tN` the arrival times of its output tokens, and `t_done` the protocol completion time. Use a monotonic clock such as Python's `time.perf_counter()` for durations. Do not subtract timestamps from unsynchronized client and server clocks.

| Metric | Definition here | Interpretation |
| --- | --- | --- |
| TTFT | `t1 - t0` | Time to first actual output token, including network and queueing |
| Inter-token gap | `t_i - t_(i-1)`, for i = 2 through N | One observed pause in the stream |
| TPOT | `(tN - t1) / (N - 1)`, for N > 1 | Mean time per output token after the first |
| End-to-end latency | `t_done - t0` | Time until the request is complete |

The first token is already counted in TTFT. There are **N minus one** subsequent gaps, not N. A single-token response has a TTFT but undefined TPOT; a zero-token response has neither. Do not turn missing values into zero-latency successes.

Completion may arrive after the last token. Thus `E2E = TTFT + (N - 1) × TPOT + completion_tail` for N > 1 under these definitions. Some tools use final-response time in their decode average; disclose that convention rather than silently mixing results.

Streaming protocols can deliver metadata-only events or chunks containing several tokens. A chunk arrival is not necessarily a token arrival. NVIDIA's GenAI-Perf documentation distinguishes request metrics from response-level, token-normalized inter-token latency.[^genai] If only chunks are available, report chunk timing and token counts; do not invent separate per-token timestamps. Record the tokenizer and whether special or end-of-sequence tokens are included.

### Worked hypothetical trace

Request A starts at 0 seconds, receives four tokens at 0.40, 0.46, 0.55, and 0.70, then completes at 0.72. Its TTFT is 400 ms. Its gaps are 60, 90, and 150 ms, giving TPOT `(700 - 400) / 3 = 100 ms`. Dividing by four would incorrectly report 75 ms. End-to-end latency is 720 ms, including a 20 ms completion tail.

Request B starts at 0.10, receives one token at 0.30, and completes at 0.31. Its TTFT is 200 ms and end-to-end latency is 210 ms; it contributes no TPOT value. Request C starts at 0.20 and fails at 0.80 without output. It must remain visible in failure accounting.

## A minimal offline metrics exercise

This standard-library example analyzes only those synthetic records. It performs no downloads, service calls, or model execution. `token_times` must represent individual token observations, not arbitrary stream events. Nondecreasing times allow simultaneous observed arrivals, but do not establish their internal generation timing.

```python
from fractions import Fraction
from math import ceil, isfinite


def nearest_rank(values, percentile):
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    samples = sorted(v for v in values if v is not None)
    if not all(isfinite(v) for v in samples):
        raise ValueError("non-finite metric")
    if not samples:
        return None
    rank = ceil(Fraction(str(percentile)) * len(samples) / 100)
    return samples[rank - 1]


def request_metrics(start, token_times, done):
    tokens = tuple(token_times)
    times = (start, *tokens, done)
    if not all(isfinite(t) for t in times):
        raise ValueError("non-finite timestamp")
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("timestamps must be ordered")
    n = len(tokens)
    return {
        "ttft": tokens[0] - start if n else None,
        "tpot": (tokens[-1] - tokens[0]) / (n - 1) if n > 1 else None,
        "e2e": done - start,
        "output_tokens": n,
    }


# (success, send time, individual token times, completion/failure time)
records = [
    (True, 0.00, (0.40, 0.46, 0.55, 0.70), 0.72),
    (True, 0.10, (0.30,), 0.31),
    (False, 0.20, (), 0.80),
]
metrics = [(ok, request_metrics(start, tokens, done))
           for ok, start, tokens, done in records]
successful = [m for ok, m in metrics if ok]
window_start, window_end = 0.0, 0.8  # Full experiment, including drain.
seconds = window_end - window_start
if seconds <= 0:
    raise ValueError("measurement window must be positive")


def p95_ms(field):
    value = nearest_rank((m[field] for m in successful), 95)
    return None if value is None else round(1000 * value, 3)


print({
    "successful_requests": len(successful),
    "failed_requests": sum(not ok for ok, _ in metrics),
    "requests_per_s": len(successful) / seconds,
    "output_tokens_per_s": sum(m["output_tokens"] for m in successful) / seconds,
    "p95_ttft_ms": p95_ms("ttft"),
    "p95_tpot_ms": p95_ms("tpot"),
    "p95_e2e_ms": p95_ms("e2e"),
})
```

Expected values are two successful requests, one failure, 2.5 successful requests/s, 6.25 successful output tokens/s, and p95 TTFT/TPOT/E2E of 400/100/720 ms. These tiny samples demonstrate arithmetic, not meaningful tail estimates or measured serving performance.

## Throughput and percentiles need denominators

**Request throughput** counts completed requests per wall-clock measurement second. **Output-token throughput** counts generated output tokens per second. Report input tokens separately; a long prompt and a long answer stress different phases. Aggregate throughput is not the reciprocal of mean request latency because requests overlap, and summing request durations is not elapsed time.

Declare how measurement boundaries treat requests already running at the start or unfinished at the end. The example uses an initially empty system and includes the final drain. A steady-state window needs a consistent boundary policy instead. Label successful-only token counts; failed partial streams still consume capacity and can be reported separately.

Report p50, p95, and p99 with sample counts and the quantile method. The code uses nearest rank: sort n values and select rank `ceil(p × n / 100)`. Request-level TPOT percentiles weight each eligible request equally; pooling every token gap weights long responses more heavily. Neither is interchangeable with the other. A low mean TPOT can also hide an isolated long stall.

Repeat runs and show variability. Do not average separate p99 values as though that produced a pooled p99. Timeouts are censored observations, not completed latencies to discard quietly: report timeout rates, observed timeout durations, and deadline violations alongside successful-request percentiles.

## Open and closed load answer different questions

A **closed-loop** test keeps a chosen number of requests outstanding, replacing them as they finish. If service slows, its arrival rate falls. This models a fixed population with completion-dependent demand, but can hide overload from independent arrivals.

An **open-loop** test schedules arrivals independently of completion, using fixed intervals, a stochastic process, or a recorded trace. It exposes queue growth when demand exceeds capacity. NVIDIA Perf Analyzer documents concurrency, request-rate, and fixed-schedule modes.[^load] Verify actual sends against scheduled sends: an overloaded load generator can under-drive the service and invalidate conclusions.

For a hypothetical sustained arrival rate of 12 requests/s and service capacity of 10 requests/s, an unbounded queue grows by roughly 120 requests in a minute. No batch policy makes that stable. Real tests should bound queue length and duration, report rejections, and avoid converting overload into an uncontrolled retry storm.

## Warmup and reproducibility

Separate startup, compilation, kernel initialization, and connection establishment from steady-state results. Warm representative shapes, not just one tiny prompt. Warmup also changes prefix-cache residency: disclose whether the test intentionally measures cold, warm, or mixed prefixes.

Record model and tokenizer revisions, chat template, quantization and cache formats, engine and kernel versions, device count and topology, memory limits, scheduler settings, sampling parameters, input/output length distributions, dataset provenance, and load-generator placement. Save seeds and actual outputs or privacy-safe identifiers where appropriate; a seed alone does not ensure identical parallel execution. Use approved or synthetic prompts, not private production content copied into logs.

## Memory, cost, and safe operating limits

Report peak and steady-state memory per device, not only checkpoint size. Separate weights, live and reserved KV, workspaces, and allocator reservation where observable. Include host/offload memory, preemptions, and sampling frequency: coarse telemetry can miss short peaks.

Cost should use an explicit denominator. In a **hypothetical** one-hour run costing 3 currency units, 900 successful requests that also meet the SLO imply `3 / 900 = 0.00333` units per SLO-compliant request. Include idle time and supporting resources if claiming service cost, and disclose exclusions. Cost per million output tokens needs actual delivered output counts, not configured maximum lengths.

Before load increases, set context and output caps, concurrency and queue limits, deadlines, retry budgets, a test-spend ceiling, and stop conditions for errors or memory pressure. Confirm cancellation releases resources. Prefer a sustainable rate with bounded tails and explicit rejections over a brief throughput peak that ends in failure.

## Primary references

[^genai]: NVIDIA, [GenAI-Perf documentation: Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html#metrics). The documentation notes that GenAI-Perf is being phased out; it is cited here for metric definitions, not as a new installation recommendation.
[^load]: NVIDIA, [Perf Analyzer: Inference Load Modes](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/inference_load_modes.html).

**Previous:** [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/) · **Next:** [Systems reading guide and review](/courses/llm-inference/systems/).
