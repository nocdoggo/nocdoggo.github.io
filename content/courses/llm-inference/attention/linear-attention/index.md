---
title: "Can a Running Sum Replace the KV Cache?"
linkTitle: "Linear and Recurrent Attention"
type: docs
weight: 24
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Derive a recurrent update, find two histories it confuses and compare feature maps, learned projections and hybrid models."
---

A [sparse head](/courses/llm-inference/attention/sparse-attention/) might skip most of the conversation but keep all the keys in case a later query needs them. Could we keep just two sums and throw away each key as soon as we’ve read it?

For a particular choice of weights, yes. Try the [four-score example](/courses/llm-inference/attention/) with one change. Use each positive score itself instead of its exponential. For now, let the query be the scalar 1 and the keys be those scores.

## Two numbers are enough for this rule

Multiply each key by its value and add. That gives `1 × 2 + 2 × 4 + 4 × 8 + 3 × 6 = 60`. Divide by the sum of the keys, `1 + 2 + 4 + 3 = 10`. The answer is **6**, rather than the softmax result of **6.985305**.

![Four key and value pairs update two sums from zero to 60 and 10. A query reads their ratio, 6.](state.svg)

*Each new pair updates the numerator and denominator once. Earlier pairs don’t have to be read again.*

There’s a catch in this scalar example. Any positive query multiplies both sums by the same amount and cancels out. To let queries ask different questions, give the features more than one coordinate.

## Factor the similarity

Softmax weights are proportional to \(\exp(q^\top k / \sqrt{d})\). Now suppose the unnormalized weight can be written as \(\phi(q)^\top \phi(k)\), where \(\phi\) maps a vector to `r` nonnegative features. We need a positive total weight for each query. Call the value width `v` and use column vectors.

For a causal sequence start with a zero matrix \(S\) of shape `r × v` and a zero vector \(z\) of length `r`. At position \(t\) update them with an outer product and a sum:

\[
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t)v_t^\top, \\
z_t &= z_{t-1} + \phi(k_t).
\end{aligned}
\]

Then read a row of output:

\[
o_t^\top = \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}.
\]

Expand the numerator. Each stored term becomes a scalar match \(\phi(q_t)^\top\phi(k_j)\) times a value row. That’s exactly what a direct implementation of **this** attention rule would compute. Updating before reading includes the current position. Reading before updating gives a different mask.

[Katharopoulos and colleagues](https://arxiv.org/abs/2006.16236) describe this connection between linear attention and recurrence. With fixed `r` and `v`, the work over `N` steps is proportional to `N × r × v` apart from feature computation. Decode state per head has `r × (v + 1)` elements independent of `N`. Training may need intermediate states for gradients. A Python loop also gives up the parallelism of a large matrix multiplication.

### Check the recurrence without a library

Take two key features, one for each of two kinds of information. These are already the outputs of the feature map. Use a scalar value so each row of the matrix holds just one number.

```python
from math import isclose

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

keys = [(1, 0), (0, 1), (1, 1), (2, 1)]
queries = [(1, 0), (1, 1), (0, 1), (1, 2)]
values = [2, 4, 8, 6]
S, z = [0, 0], [0, 0]
for t, (q, k, value) in enumerate(zip(queries, keys, values)):
    for i in range(2):
        S[i] += k[i] * value
        z[i] += k[i]
    recurrent = dot(q, S) / dot(q, z)
    weights = [dot(q, key) for key in keys[:t + 1]]
    direct = dot(weights, values[:t + 1]) / sum(weights)
    assert isclose(recurrent, direct)
    print(t, recurrent)
```

You should get 2, 3, 6 and 5.8. The last query gives weights `[1, 2, 3, 4]` and numerator `2 + 8 + 24 + 24 = 58`. Change the last query to `(1, 0)` and predict the result before running it. Only the first feature contributes, so it returns `22 / 4 = 5.5`.

### What did the sum forget?

Go back to scalar features with fixed keys `[1, 2]`. History A has values `[2, 4]`. History B has `[4, 3]`. Both give `S = 10` and `z = 3`. No future query of this rule can tell them apart. Softmax with unit query gives about 3.462 for A and 3.269 for B. A perfect reproduction of the recurrence will still differ from dense softmax.

This is why the familiar matrix identity `Q(KᵀV) = (QKᵀ)V` isn’t enough. It applies to plain matrix products. Applying row softmax to the middle scores changes the expression. [FlashAttention](/courses/llm-inference/systems/flashattention/) keeps a running state too, but its state belongs to a **particular query**. It must revisit the keys for another query.

## What gets compressed?

| Approach | What gets smaller and how to check it |
| --- | --- |
| [Linformer](https://arxiv.org/abs/2006.04768) | A learned projection reduces the number of sequence positions in K and V. Vary the projected length and measure error. Projecting a full document can leak future tokens in a decoder. |
| [Performer](https://arxiv.org/abs/2009.14794) | Random features approximate the exponential kernel. Compare with softmax across feature counts and seeds. Inspect rows with small denominators. |
| Positive features | A fixed matrix and a normalizer summarize a prefix. Check the direct feature rule, then the effect on the task. |
| [Latent attention](/courses/llm-inference/attention/sharing-keys/#check-the-compact-path) | Each token has a shorter representation. Compare compact and expanded outputs. State still grows with token count. |

A low-rank projection over positions and a low-dimensional representation **per** position solve different storage problems. Also, masking an arbitrary subset after forming one sum is hard. To remove an old key’s contribution from a window, you need that contribution again.

## When a fact changes

Suppose the user first says “Call me Jo” and later says “Actually, use Sam.” Simply adding both values to the same feature mixes the names. One way to update memory is to ask what the state currently predicts for that key and write back only the correction.

With a unit key `k` and an unnormalized matrix `S`, a simple delta update is

\[
S' = S + \beta k(v^\top - k^\top S).
\]

Read the same key back. Since \(k^\top k=1\), the new prediction equals the old one plus a fraction \(\beta\) of its error. At `β = 1` it returns the new value exactly. An orthogonal key is unaffected, but a similar key can change too. This toy update has no `z` denominator.

[Gated DeltaNet](https://arxiv.org/abs/2412.06464) also lets the model decay old state before making a targeted correction. [Kimi Linear](https://arxiv.org/abs/2510.26692) uses finer-grained gates in Kimi Delta Attention and mixes those layers with MLA. In a hybrid model, count the recurrent state and the growing cache of the remaining attention layers separately.

One name can hide several mechanisms. [Differential attention](https://arxiv.org/abs/2410.05258) subtracts a scaled second softmax map from the first. The resulting coefficients can be negative and sum to `1 − λ` before later normalization. A test that insists every attention output lie between its smallest and largest value would reject a valid implementation here.

Next, [choose the right reference and test it](/courses/llm-inference/attention/correctness/). We’ll compare full and cached execution, then try changes that should fail.
