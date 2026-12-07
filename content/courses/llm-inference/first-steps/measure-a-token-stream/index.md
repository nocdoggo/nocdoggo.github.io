---
title: "Measure a Token Stream: A No-GPU Exercise"
linkTitle: "Measure a Token Stream"
type: docs
weight: 7
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Read three fictional request logs, calculate waiting time and throughput, and learn which conclusions the numbers cannot support."
---

Someone says their language-model service is “fast.” Do they mean it starts answering quickly, produces later tokens quickly, or finishes many requests at once? Those are different claims. This exercise gives you a small set of numbers you can inspect yourself.

**The short version:** Measure the wait before the first token, the gaps after it, and the time until completion separately. Count failures. Divide throughput by elapsed experiment time, not by the sum of overlapping request durations.

There is **no model in this exercise**. The logs below are fictional, and the optional Python only does arithmetic. It downloads nothing, contacts no service, and needs no GPU or third-party packages. These numbers teach measurement; they do not benchmark your computer.

## Read the log before calculating

Imagine starting a stopwatch at zero and writing down events for three requests. All times below are milliseconds on that **same stopwatch**. One thousand milliseconds equals one second.

| Request | Sent | Output-token arrivals | Finished or failed | Result |
| --- | ---: | --- | ---: | --- |
| A | 0 | 400, 500, 600, 700 | 720 | Success |
| B | 100 | 550, 750 | 800 | Success |
| C | 200 | None | 1,000 | Failure |

The table assumes each recorded arrival represents exactly one output token. Real streaming events may contain multiple tokens or only metadata. Do not label those events “individual tokens” without checking what your client actually receives.

## Three clocks for one answer

Start with A. It was sent at 0 and received its first token at 400. Its **time to first token**, often shortened to **TTFT**, is therefore 400 ms. This is the user's initial wait, including any queueing or transport that happened before that observation.

Afterward, its four tokens have **three gaps**: 400 to 500, 500 to 600, and 600 to 700. Each gap is 100 ms. Its average **time per output token after the first**, or **TPOT**, is:

```text
(last token time - first token time) / (number of tokens - 1)
= (700 - 400) / 3
= 100 ms
```

The last token and the end of the response need not be the same event. A finishes at 720, so its total, **end-to-end latency** is 720 ms, including a 20 ms completion tail.

Now try B before looking at the answer. Remember that it starts at 100, not at zero.

**Answer:** B waits `550 - 100 = 450 ms` for its first token. Its one later gap is 200 ms. It finishes after `800 - 100 = 700 ms`. So B starts answering later relative to its send time, but completes sooner relative to that send time than A does. One “speed” score would hide that distinction.

## Count work across the whole experiment

We observe this experiment from 0 through 1,000 ms, including C's failure. That is one second of elapsed time.

- Two requests succeeded: **2 successful requests per second**.
- Those requests delivered four plus two tokens: **6 successful output tokens per second**.
- One of the three requests failed: **report that failure**, rather than removing it from the story.

A and B overlap. Adding their durations gives 1,420 ms, but that is not how long the experiment ran. Shared-service throughput uses the actual measurement window. In a real steady-state test, also specify how you handle requests that cross the start or end of that window.

## Optional: reproduce it with Python

You can skip this section and still understand the lesson. If you already have Python 3, run this as a single snippet. `None` means the metric is undefined, not zero.

```python
from math import isfinite


def summarize(start_ms, token_ms, end_ms):
    tokens = tuple(token_ms)
    times = (start_ms, *tokens, end_ms)
    if not all(isfinite(t) for t in times):
        raise ValueError("timestamps must be finite")
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("timestamps must be ordered")
    count = len(tokens)
    return {
        "ttft_ms": tokens[0] - start_ms if count else None,
        "tpot_ms": (tokens[-1] - tokens[0]) / (count - 1)
        if count > 1 else None,
        "total_ms": end_ms - start_ms,
        "output_tokens": count,
    }


records = [
    ("A", True, 0, (400, 500, 600, 700), 720),
    ("B", True, 100, (550, 750), 800),
    ("C", False, 200, (), 1000),
]
successful = []
failures = 0
for name, ok, start, tokens, end in records:
    metrics = summarize(start, tokens, end)
    print(name, "success" if ok else "failure", metrics)
    if ok:
        successful.append(metrics)
    else:
        failures += 1

window_start_ms, window_end_ms = 0, 1000
seconds = (window_end_ms - window_start_ms) / 1000
if seconds <= 0:
    raise ValueError("measurement window must be positive")
print("failed_requests:", failures)
print("successful_requests_per_s:", len(successful) / seconds)
print("successful_output_tokens_per_s:",
      sum(m["output_tokens"] for m in successful) / seconds)
```

A should report TTFT/TPOT/total of **400 / 100.0 / 720** ms. B should report **450 / 200.0 / 700** ms. C has no TTFT or TPOT; its 800 ms total is time until failure, not a successfully completed answer. The final lines report **1**, **2.0**, and **6.0** respectively.

## Change one thing and predict the result

**Try one output token.** Replace A's arrival list with `(400,)`, leaving its completion time unchanged. Its TTFT remains 400 ms; TPOT becomes undefined because there is no gap to average. Successful output throughput falls to 3 tokens/s. The unchanged completion time is an artificial exercise condition, not a prediction about shortening a real answer.

**Add a pause.** Instead, use A's arrivals `(400, 500, 600, 1000)` and completion 1020. Its first-token wait is unchanged, but its average later gap becomes 200 ms. Extend the experiment window to 1020 too. Forgetting to extend the window would mix completed work with an inconsistent observation boundary.

## What the exercise cannot tell you

Three made-up requests say nothing about the fastest model, reliable tail latency, or production capacity. They also say nothing about answer quality. A fast but incorrect response is not a useful result.

For a real experiment, record events with one monotonic elapsed-time clock, such as Python's `time.perf_counter()`; use differences between readings, not its absolute value.[^clock] Never subtract unsynchronized client and server timestamps. Keep prompts, output settings, and load comparable, and measure enough repeated requests to see variability.

**Quick check:** Does a one-token answer have zero TPOT? **No.** There is no second token and therefore no observed interval; the value is undefined.

**Keep this:** Ask which wait was measured, which requests counted, and which clock supplied the denominator. Those questions are more useful than accepting a single tokens-per-second headline.

## References and next steps

[^clock]: Python documentation, [`time.perf_counter()`](https://docs.python.org/3/library/time.html#time.perf_counter), for elapsed-time measurement and clock semantics.

For percentiles, open versus closed load, and reproducibility, continue to [Benchmarking and Serving](/courses/llm-inference/systems/benchmarking-and-serving/). It develops the same timing definitions into a more complete experiment.

**Previous:** [Retrieval Without Retraining](/courses/llm-inference/first-steps/retrieval-and-rag/) · **Next:** [Choose your serving-systems chapter](/courses/llm-inference/systems/).
