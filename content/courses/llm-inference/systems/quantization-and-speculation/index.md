---
title: "Quantization and Speculation"
linkTitle: "Quantization and Speculation"
type: docs
weight: 33
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Separate weight and KV quantization, derive exact speculative sampling, and evaluate acceptance against real overhead."
---

Two optimizations can reduce the cost of producing a response for very different reasons. **Quantization** represents selected tensors with fewer bits. **Speculative decoding** proposes several tokens cheaply and asks the target model to verify them together. Neither is a universal speed switch. The useful question is which resource is limiting the workload, and what correctness contract the optimization preserves.

## Quantize the right state

A statement such as “the model is four-bit” leaves important questions unanswered. It may describe only some stored weights, not activations, accumulators, or the KV cache.

| Choice | What becomes smaller? | What usually remains a separate decision? |
| --- | --- | --- |
| Weight-only quantization | Selected persistent parameter tensors | Activation precision and KV storage |
| Weight-and-activation quantization | Parameters and selected intermediate tensors | Accumulation, sensitive layers, and cache format |
| KV-cache quantization | Per-sequence cached keys and values | Model weights and most other activations |

Weight-only schemes map groups of weights to low-bit values plus metadata, such as scales and sometimes zero points. A kernel reconstructs approximate values or performs supported low-precision arithmetic. Storage precision and arithmetic precision need not match. Hugging Face's GPTQ guide describes calibration, group scales, unquantized modules, and backend selection.[^gptq]

KV quantization targets a different growth term: active sequences times retained tokens. A weight-only checkpoint can fit comfortably at startup and still exhaust memory during long conversations. Conversely, shrinking a small cache will not solve a weight-dominated footprint. Hugging Face's cache documentation explicitly warns that quantizing the cache can hurt latency for short contexts when memory is already sufficient.[^cache]

### Worked hypothetical storage budget

Suppose exactly eight billion eligible weights are stored at 16 bits each. Ignoring all other tensors, their payload is 16,000,000,000 bytes, or **16 GB** in decimal units. Four-bit packed values require 4 GB. With one two-byte scale per 128 weights, scales add:

```text
8,000,000,000 / 128 × 2 = 125,000,000 bytes = 0.125 GB
Packed weights plus these scales = 4.125 GB
```

This is not a measured checkpoint size. It excludes zero points, alignment, unquantized layers, temporary conversion buffers, and implementation metadata. The calculation explains why dividing the old total process memory by four is wrong.

Similarly, replacing a two-byte KV payload of 2 GiB with perfectly packed four-bit elements would reduce that payload to 0.5 GiB. Real quantized caches can keep recent states at higher precision and store per-group metadata, so their allocation will exceed this idealized payload. Keep decimal GB and binary GiB distinct when comparing budgets.

## Fewer bytes do not guarantee lower latency

Low-bit weights can reduce bandwidth demand when decoding repeatedly reads large parameter tensors. But unpacking, scaling, unsupported shapes, and kernel launches cost time. A backend that reconstructs large temporary tensors may lose much of the expected benefit. At higher batch sizes, computation or communication can become limiting instead of weight traffic.

The same reasoning applies to the cache. Reducing stored KV can allow more concurrent sequences, but those additional sequences may worsen per-user latency. Cache compression is a capacity change first; faster attention requires kernels that exploit the representation effectively. Test at both equal concurrency and equal latency objectives, and label which comparison is being made.

Quantization is generally an approximation to the original model. Calibration data should resemble the intended domain without leaking evaluation answers. Compare against an unquantized reference on held-out tasks, including long-context retrieval, structured output, rare vocabulary, and relevant languages. Inspect failures rather than relying only on an aggregate score. A small numerical perturbation can change a selected token and therefore the entire continuation.

## Draft, verify, commit

In the standard two-model speculative scheme, a cheaper **draft** model proposes a short continuation. The **target** model scores the candidate positions in a causal verification pass. Because those candidate token IDs are known, their conditional probabilities can be evaluated together, much like a short prefill. They are not all committed merely because they were scored.

Let `p(x)` denote the target's next-token distribution and `q(x)` the actual draft proposal distribution at the same prefix. This notation follows Leviathan et al.; Chen et al. use the opposite letter assignment.[^leviathan][^chen] For a candidate sampled from `q`, accept it with probability:

```text
a(x) = min(1, p(x) / q(x))
```

A sampled candidate has positive `q(x)`, so the ratio is defined. Check candidates left to right. At the first rejection, discard that candidate and all later draft candidates, then sample a replacement from:

```text
r(x) = max(p(x) - q(x), 0) / sum_y max(p(y) - q(y), 0)
```

If every candidate is accepted, sample one additional token from the target distribution following the whole accepted draft. Stop and length rules can end the round earlier. When rejection is impossible, the residual denominator is zero, but the residual branch is never needed.

### A three-token proof by arithmetic

For a **hypothetical** vocabulary containing A, B, and C, consider:

| Token | Target p | Draft q | Acceptance given this proposal | Accepted probability mass |
| --- | ---: | ---: | ---: | ---: |
| A | 0.60 | 0.50 | 1 | 0.50 |
| B | 0.30 | 0.20 | 1 | 0.20 |
| C | 0.10 | 0.30 | 1/3 | 0.10 |

Accepted mass totals 0.80, leaving rejection probability 0.20. The positive residual `p - q` is `(0.10, 0.10, 0)`, so the replacement distribution is `(0.50, 0.50, 0)`. Replacements contribute `(0.10, 0.10, 0)` unconditionally. Adding accepted and replacement mass yields `(0.60, 0.30, 0.10)`, exactly the target.

Resampling directly from `p` after rejection would instead yield `(0.62, 0.26, 0.12)` here. The correction is not an optional implementation detail. Applying this argument at each valid prefix is what preserves the target sequence distribution.

## Conditions behind the correctness claim

The primary papers establish distribution preservation for the specified sampling algorithm, not for every feature called “speculation.”[^leviathan][^chen] Check these conditions:

- **Define the target precisely.** Temperature, top-k/top-p filtering, penalties, and constraints must be reflected in the normalized target distribution. Use the actual proposal probabilities for `q`, not unrelated raw logits.
- **Use a common token space.** The simple equations assume matching token identities. Different tokenizers require a justified alignment algorithm, not direct comparison of vocabulary indices.
- **Preserve causality and state.** Target scores must use the correct candidate prefixes. Rejected suffix KV and any draft state must be rolled back or rebuilt before continuing.
- **Apply stopping consistently.** End-of-sequence, stop strings, grammar state, and output limits must not expose unverified tokens or accidentally retain a rejected branch.

For greedy decoding, accept the longest prefix matching the target's greedy choices and use the target choice at the first mismatch, with consistent tie-breaking. For stochastic decoding, identical distributions do not imply identical text from the same random seed: random-number consumption and numerical execution order can differ. Chen et al. explicitly discuss hardware numerics.[^chen]

A quantized target is still a different numerical target. Exact speculation around it does not recover the original full-precision model's distribution. Quantizing only the draft can change acceptance without changing the theoretical target distribution, provided verification remains correct.

## Acceptance must pay for overhead

With a fixed draft length `k` and a simplifying constant, independent acceptance probability `alpha`, expected committed tokens per round are:

```text
E[N] = 1 + alpha + alpha^2 + ... + alpha^k
```

The extra one accounts for the correction or bonus token. Ignoring early stopping, a hypothetical `k = 4` gives 3.3616 tokens at `alpha = 0.8`, but only 1.4251 at `alpha = 0.3`. These are probability calculations, not speed measurements.

The break-even condition is that drafting, verification, sampling, synchronization, and rollback together cost less than `E[N]` ordinary target-token steps under comparable conditions. Verification is not free, and its cost can rise with draft length. Later candidates are wasted whenever an earlier one is rejected. A higher acceptance rate from a larger draft model can still lose if drafting is expensive.

Measure committed tokens per round, proposed versus accepted tokens, draft and verify time, additional memory, stream gaps, and request-level tails. Compare speculation off and on at the same workload and load; repeat after changing quantization. Under heavy batching, spare compute may disappear and draft memory may reduce serving capacity. Accept a configuration only when its quality contract, sustainable throughput, and latency objective all hold.

## Primary references

[^gptq]: Hugging Face Transformers, [GPTQ](https://huggingface.co/docs/transformers/en/quantization/gptq), especially calibration, grouping, and kernel backends.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), especially Quantized cache.
[^leviathan]: Leviathan, Kalman, and Matias, [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html); [full text](https://arxiv.org/html/2211.17192v2), §§2–3 and Appendix A.1.
[^chen]: Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/html/2302.01318v1), especially §4, §6.3, and the correctness proof.

**Previous:** [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/) · **Next:** [Benchmarking and Serving](/courses/llm-inference/systems/benchmarking-and-serving/).
