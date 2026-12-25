---
title: "FlashAttention from Scratch"
linkTitle: "FlashAttention from Scratch"
type: docs
weight: 35
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Compute attention one tile at a time. Work through the numbers, write a small Python implementation and check it against ordinary attention."
---

Suppose a model reads 4,096 tokens. In one attention head, each token can have a score for every other token. That’s almost 17 million scores. Yet the next layer only needs the output vectors. Do we have to write all those scores to GPU memory just to read them back?

**FlashAttention** computes the same dense attention result without storing the entire score or probability matrix in the GPU’s main memory.[^flash] The hard part is that each probability depends on the rest of its row. How do you finish the first half of a row when you haven’t seen the second half yet?

We’ll answer that question with four numbers. Then we’ll implement attention using only Python’s standard library. The last section includes an optional PyTorch check. If queries, keys and values are new to you, start with [what a key and a value do](/courses/llm-inference/systems/prefill-and-kv-cache/#what-a-key-and-a-value-do).

## 1. Compute one row by hand

Consider one head in one layer. A position has a **query** `q`. Every position it can see has a **key** `k` and a **value** `v`. Three calculations turn those vectors into an output.[^attention]

1. **Score.** Take the dot product of the query and each key. Divide by the square root of the key dimension `d`.
2. **Normalize.** Apply softmax to the scores. The resulting weights are nonnegative and sum to one.
3. **Mix.** Multiply each value by its weight and add the results.

For a full sequence we can stack the vectors into matrices. With `N` positions and head dimension `d`, the usual notation is:

```text
S = Q Kᵀ / √d      scores          N × N
P = softmax(S)     row weights     N × N
O = P V            output          N × d
```

The superscript `T` means transpose. For now, ignore masking and dropout. We’ll handle the causal mask later.

### Four scores and four values

Take `q = [√2, 0]` and keys `[1, 0]`, `[2, 0]`, `[4, 0]` and `[3, 0]`. The first dot product is `√2`. Dividing by `√2` gives `1`. The same calculation across all four keys gives `[1, 2, 4, 3]`.

Focus on one coordinate of the value vectors: `[2, 4, 8, 6]`. We’ll start by computing the ordinary answer so we know what the tiled version must produce.

Softmax exponentiates each score and divides by the sum of those exponentials. To avoid overflow, subtract the largest score first. This multiplies the numerator and denominator by the same positive constant, so their ratio stays the same. Here the maximum is `4`.

The first column pairs each score `s` with its value `v`.

| (s, v) | exp(s − 4) | Weight | Weight × v |
| ---: | ---: | ---: | ---: |
| (1, 2) | 0.049787 | 0.032059 | 0.064117 |
| (2, 4) | 0.135335 | 0.087144 | 0.348577 |
| (4, 8) | 1.000000 | 0.643914 | 5.151314 |
| (3, 6) | 0.367879 | 0.236883 | 1.421297 |

The third position receives about 64% of the weight. Sum the last column to get **6.985305**. We rounded only for display. The same weights apply to every other coordinate of the value vectors.

## 2. Find the expensive memory traffic

A GPU has several places to keep numbers. **High-bandwidth memory** (HBM) holds large tensors and is accessible across the device. Registers and shared memory sit on the chip. They are fast to access but can hold much less data. A **kernel** is a function that runs on the GPU across many threads.

A straightforward implementation launches separate kernels for the matrix product, softmax and value mixing. One kernel writes `S` to HBM. Another reads `S` and writes `P`. The last reads `P` to compute `O`. The intermediate matrices move between the chip and HBM even though we don’t need them after the calculation.

![Separate operations write scores and probabilities to main memory. A tiled kernel holds small score tiles and running sums on the chip, then writes the result.](memory-traffic.svg)

*The top path shows two large intermediates. The bottom path keeps a small piece of the calculation close to the arithmetic units. Both paths still read inputs and write outputs.*

### How big is the difference?

For `N = 4,096`, `d = 128` and two bytes per element, one materialized score matrix uses `4,096 × 4,096 × 2 = 32 MiB`. The probability matrix has the same shape. A single output matrix uses `4,096 × 128 × 2 = 1 MiB`.

| Positions | One score matrix | One output matrix |
| ---: | ---: | ---: |
| 2,048 | 8 MiB | 0.5 MiB |
| 4,096 | 32 MiB | 1 MiB |
| 8,192 | 128 MiB | 2 MiB |

At 4,096 positions, writing and reading each of `S` and `P` once would move **128 MiB per head** for those two intermediates alone. That’s traffic, not peak allocation. An implementation can reuse a buffer, fuse stages or use a different precision. This arithmetic describes the simple baseline, not a measurement of your GPU.

A **tile** is a small rectangle of a matrix. FlashAttention computes one tile of scores, uses it to update the output and discards it. For example, a 64 by 64 score tile at two bytes per element occupies 8 KiB. The actual kernel also needs room for input tiles, accumulators and other working data. Larger tiles can reduce repeated reads but leave fewer resources for other groups of threads.

## 3. Why averaging two tiles fails

Split our row into two tiles, `[1, 2]` and `[4, 3]`. Apply softmax separately and combine each tile with its values. The first gives `3.462117`. The second gives `7.462117`.

Their average is `5.462117`, far from `6.985305`. The two local softmax calculations each assigned their own tile a total weight of one. We lost the information that the second pair of scores was much larger.

What if we keep the **sum before division**? We need two sums, one for the weights and one for the weighted values. We also need to know which maximum we subtracted when computing them.[^online]

## 4. Carry three quantities across tiles

For the positions processed so far, keep these quantities for each query row:

| State | Meaning | Size per row |
| --- | --- | --- |
| `m` | Largest score seen so far | One number |
| `z` | Sum of `exp(score − m)` | One number |
| `u` | Sum of `exp(score − m) × value` | One vector |

The output is `u / z`. For the first tile, the maximum is `2`. With just our chosen value coordinate:

```text
m = 2
z = exp(1 − 2) + exp(2 − 2)         = 1.367879
u = exp(1 − 2) × 2 + exp(2 − 2) × 4 = 4.735759
```

Now the second tile arrives. Its maximum is `4`. We need the old sums expressed relative to `4` rather than `2`. For any previous score `s`, we can factor the exponential:

```text
exp(s − 4) = exp(s − 2) × exp(2 − 4)
```

The second factor is identical for every old score. Multiply the two old sums by `exp(−2)`, about `0.135335`. We don’t need to recover any individual old scores.

![The first tile uses maximum 2. When maximum 4 arrives, multiplying the two old sums by exp of negative 2 puts them on the same scale as the new tile.](online-softmax.svg)

*The maximum changes, so both sums must change scale. Rescaling the denominator alone would give the wrong answer.*

| Contribution at maximum 4 | Weight sum `z` | Weighted value sum `u` |
| --- | ---: | ---: |
| First tile, rescaled | 0.185122 | 0.640915 |
| Second tile | 1.367879 | 10.207277 |
| Combined, before rounding | 1.553002 | 10.848192 |

Divide once: `10.848192 / 1.553002 ≈ 6.9853`. This agrees with the ordinary calculation. The first tile accounts for about 12% of the final weight, which explains why assigning it half was such a large mistake.

### The general update

Start with `m = −∞`, `z = 0` and a zero vector `u`. For each tile with at least one allowed key in this row, compute:

```text
new_m = max(m, largest allowed score in this tile)
alpha = exp(m − new_m)
w     = exp(tile_scores − new_m)
z     = alpha × z + sum(w)
u     = alpha × u + w @ tile_values
m     = new_m
```

Here `@` means matrix multiplication. Masked entries have zero weight. If the tile doesn’t raise the maximum, `alpha = 1`. On the first nonempty tile, `alpha = 0`. A completely masked tile contributes nothing. Skip it instead of evaluating `−∞ − (−∞)`, which produces an undefined result.

After each update the three quantities describe **all** allowed keys seen so far, relative to the same maximum. This is the reason splitting a row anywhere gives the same result in real arithmetic. In floating point, summing in a different order can change the last few digits.

## 5. Schedule tiles and mask future tokens

So far we have kept one query in view. A GPU kernel usually handles a block of query rows together. Each row gets its own maximum, denominator and output accumulator. The rows can all reuse the same tile of keys and values.

Imagine six tokens split into groups of two. In a causal model, a query at position `i` may attend only to key positions `j ≤ i`. The first two queries have no use for the last four keys.

![A six by six causal matrix split into two by two tiles. Three tiles below the diagonal are fully valid, three diagonal tiles need a mask and three above the diagonal can be skipped.](causal-tiles.svg)

*Look at query 3, counting from 1. Keys 1 and 2 come from a full tile. Only key 3 survives in the diagonal tile. The final tile never needs to run.*

The six queries have `1 + 2 + 3 + 4 + 5 + 6 = 21` valid pairs. A causal implementation can skip three entire tiles here. It may still compute the masked entries inside a diagonal tile before zeroing their weights. Dense causal attention still grows quadratically with sequence length.

For a cached prefix, count **absolute positions**. If four tokens are already cached and you submit two more, the new queries are at positions 5 and 6. They can see five and six keys respectively, not one and two. A mask drawn from the top left of a two-by-six rectangle would silently hide most of the history. Check the alignment used by your attention library.

## 6. Implement it from scratch in Python

The following program uses one query row at a time to keep the state visible. `reference` builds a full row of scores. `streaming` keeps only one tile plus the running sums. Both accept a starting query position so we can test a cached prefix as well as a square causal mask.

The inputs are small, finite vectors. Each key has one corresponding value. We use zero-based positions in code and disable dropout. If no keys are visible, this example returns a zero vector by convention.

```python
from math import exp, isclose, sqrt


def score(q, k):
    return sum(x * y for x, y in zip(q, k)) / sqrt(len(q))


def reference(q, keys, values, limit):
    scores = [score(q, k) for k in keys[:limit]]
    if not scores:
        return [0.0] * len(values[0])
    maximum = max(scores)
    weights = [exp(s - maximum) for s in scores]
    z = sum(weights)
    return [sum(w * x for w, x in zip(weights, column)) / z
            for column in zip(*values[:limit])]


def streaming(q, keys, values, limit, tile):
    m, z = -float('inf'), 0.0
    u = [0.0] * len(values[0])
    for start in range(0, limit, tile):
        stop = min(start + tile, limit)
        scores = [score(q, k) for k in keys[start:stop]]
        new_m = max(m, max(scores))
        alpha = exp(m - new_m)
        weights = [exp(s - new_m) for s in scores]
        z = alpha * z + sum(weights)
        for j in range(len(u)):
            update = sum(w * v[j] for w, v in zip(weights, values[start:stop]))
            u[j] = alpha * u[j] + update
        m = new_m
    return [x / z for x in u] if z else u


def check(queries, keys, values, causal=False, offset=0):
    for i, q in enumerate(queries):
        limit = min(len(keys), offset + i + 1) if causal else len(keys)
        expected = reference(q, keys, values, limit)
        for tile in (1, 2, 3, 8):
            actual = streaming(q, keys, values, limit, tile)
            assert len(actual) == len(expected)
            assert all(isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
                       for a, b in zip(actual, expected))


q = [sqrt(2), 0]
keys = [[1, 0], [2, 0], [4, 0], [3, 0]]
values = [[2, 0], [4, 1], [8, 0], [6, 1]]
print([round(x, 6) for x in streaming(q, keys, values, 4, 2)])
check([q], keys, values)
check([q] * 4, keys, values, causal=True)
check([q] * 2, keys, values, causal=True, offset=2)
check([q], [[1001, 0], [1002, 0], [1004, 0], [1003, 0]], values)
assert streaming(q, keys, values, 0, 2) == [0.0, 0.0]
print('All comparisons passed')
```

Expected output:

```text
[6.985305, 0.324027]
All comparisons passed
```

The second value coordinate is one at positions 2 and 4 and zero elsewhere. Add the two weights from the first table: `0.087144 + 0.236883 = 0.324027`. You now have an independent check on both coordinates.

**Try breaking it.** Replace `alpha = exp(m - new_m)` with `alpha = 1.0`. The first tile still works because its old sums were zero. The next tile raises the maximum, so the stale sums receive too much weight. The comparisons should fail. Restore the original line and change the tile size to `3` to exercise a final tile with only one key.

## 7. From Python to a GPU kernel

Python is useful here because you can print every intermediate. It does not model GPU performance. In a fused kernel, groups of threads compute many dot products at once, reduce across each row and keep the partial outputs in registers while the next tile comes through shared memory.

The versions of FlashAttention make different decisions about this work:

* **FlashAttention** shows how tiling and recomputation reduce transfers between HBM and on-chip memory. Its original forward algorithm loops over blocks of keys and values, updating blocks of query rows.[^flash]
* **FlashAttention-2** reorganizes the work to give more thread blocks independent query rows. It also reduces operations outside the matrix multiplications and communication between groups of threads. Our example follows the convenient convention of delaying division until the end.[^fa2]
* **FlashAttention-3** uses features of Hopper GPUs to overlap data movement, matrix multiplication and softmax work. It also studies lower-precision computation. The numerical effects of lower precision are separate from the exact softmax identity above.[^fa3]
* [**FlashAttention-4**](https://arxiv.org/abs/2603.05451) targets Blackwell GPUs. Matrix multiplication got faster relative to exponentials and shared memory transfers. The authors overlap larger matrix operations with other work, approximate some exponentials in software and rescale the accumulator only when needed. When they keep the old reference maximum, they also compute the new weights relative to that same reference. That’s different from dropping `alpha` while changing the reference in our exercise.

The tiled identity still targets dense softmax. A kernel’s arithmetic can introduce additional error. For example, the separate [FP4 study](https://arxiv.org/html/2609.04105v1) quantizes probabilities in one inference path. The authors also report divergence in their distributed training runs with MXFP4 probabilities and values. A fast forward pass doesn’t establish that a precision choice works for training.

### What about the backward pass?

Training needs the attention probabilities again to compute gradients. Keeping every probability would bring back the large matrix. Instead, save the output and a small amount of information per row, such as the log of the softmax denominator `L = m + log(z)`. During the backward pass, recompute the scores for one tile and recover its probabilities as `exp(score − L)` for allowed entries.

For a row with output `o` and upstream gradient `g`, the gradient of a score is `p_j × dot(g, v_j − o)` when dropout is off. The saved output lets us evaluate that expression locally. We spend extra arithmetic to avoid writing the full probability matrix during the forward pass and reading it back during the backward pass.[^flash]

## 8. Check a real implementation

PyTorch’s `scaled_dot_product_attention` can choose among several backends. Calling it alone doesn’t tell you which one ran. This optional example checks the hand calculation on CPU. If the installed build includes the CUDA FlashAttention backend, it also compares that backend against the math implementation on a larger, square causal input.

```python
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

q = torch.tensor([[[[2.0 ** 0.5, 0.0]]]])
k = torch.tensor([[[[1., 0.], [2., 0.], [4., 0.], [3., 0.]]]])
v = torch.tensor([[[[2., 0.], [4., 1.], [8., 0.], [6., 1.]]]])
out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
torch.testing.assert_close(out.flatten(), torch.tensor([6.985305, 0.324027]))
print('CPU example passed')

if torch.cuda.is_available() and torch.backends.cuda.is_flash_attention_available():
    torch.manual_seed(7)
    args = [torch.randn(1, 4, 256, 64, device='cuda', dtype=torch.float16)
            for _ in range(3)]
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(*args, is_causal=True, dropout_p=0.0)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        actual = F.scaled_dot_product_attention(*args, is_causal=True, dropout_p=0.0)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    print('CUDA comparison passed')
else:
    print('CUDA FlashAttention backend unavailable, comparison skipped')
```

The dimensions above are batch, heads, positions and head width. The CPU query can see all four keys. We deliberately leave causal masking off for that single query. The GPU test uses equal query and key lengths, where the usual triangular mask applies. A CUDA build can still reject a specific device, dtype or shape. Forcing one backend makes that limitation visible rather than timing a different implementation by accident.

## 9. When should you expect a difference?

During **prefill**, a long prompt gives attention many query rows. Avoiding a large temporary matrix can matter a great deal. During **single-token decode**, there is just one new query per head. Its scores form a row, not a square. Reading the growing KV history can dominate the cost instead.

| Question | What to inspect |
| --- | --- |
| Why does processing a long prompt need so much temporary memory? | Attention intermediates, the selected kernel and the prompt length |
| Why does memory stay occupied between tokens? | The [KV cache calculator](/courses/llm-inference/systems/prefill-and-kv-cache/#kv-cache-calculator) and active sequences |
| Can requests share earlier work? | [Prefix matching and block ownership](/courses/llm-inference/systems/kv-cache-graphs/) |
| Why do short replies stall when a long prompt arrives? | [Batching and scheduling](/courses/llm-inference/systems/batching-and-scheduling/) |

To benchmark, keep the inputs, mask, dtype, device and dropout setting fixed. Check the outputs first. Warm up each backend, synchronize GPU work at the timing boundaries and repeat the measurement. Report median time and peak allocated memory separately for prefill and decode. Include the actual backend and software versions. For an end-to-end test, also measure the [delay before the first token and the gaps that follow](/courses/llm-inference/systems/benchmarking-and-serving/).

For a runnable comparison, try the [attention benchmark](/courses/llm-inference/attention/efficiency/#benchmark). The [correctness lab](/courses/llm-inference/attention/correctness/) also checks non-square masks and gradients.

**One last check.** If the prompt doubles from 4,096 to 8,192 tokens, a full score matrix grows fourfold. The output grows twofold. FlashAttention avoids storing the full matrix, but ordinary dense attention still evaluates roughly four times as many query and key pairs.

## Primary references

[^attention]: Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), section 3.2 on scaled dot-product attention.
[^online]: Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867), on updating a running maximum and denominator.
[^flash]: Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/html/2205.14135v2), algorithm 1 and appendix B. The diagrams here use the small examples in this lesson.
[^fa2]: Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691).
[^fa3]: Shah et al., [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608).

**Previous:** [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/) · **Next:** [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/).
