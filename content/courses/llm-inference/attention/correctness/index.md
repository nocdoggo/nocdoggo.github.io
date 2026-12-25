---
title: "How to Test an Attention Layer"
linkTitle: "Testing Attention"
type: docs
weight: 25
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Check outputs, gradients, grouped heads and cached chunks in PyTorch. Separate a broken implementation from a change in model quality."
---

An attention kernel passes a test on 128 tokens. Then you run the same prompt one token at a time and get a different answer. I’d look at the last score row before I looked at the generated text. One changed sample feeds a different token back into the model and makes every later comparison harder.

## Pick the reference that could prove you wrong

| Change under test | What should agree? | Separate question |
| --- | --- | --- |
| Dense tiling or fusion | Same inputs, mask, scale and softmax in higher precision | Does it move fewer bytes? |
| GQA kernel | Ordinary attention with the model’s shared keys and values explicitly repeated | Did converting a different checkpoint hurt quality? |
| Latent projections | [Expand the latent vectors](/courses/llm-inference/attention/sharing-keys/#check-the-compact-path) and use the same positional keys | How does the trained model compare with MHA? |
| Sparse kernel | Dense arithmetic with the **same** allowed pairs | Did the selector omit useful evidence? |
| Recurrent feature rule | [Direct pairwise feature weights](/courses/llm-inference/attention/linear-attention/#check-the-recurrence-without-a-library) | How different is the result from softmax? |

An exact rearrangement in real arithmetic needn’t give identical bits on a computer. Floating-point addition depends on order. An approximation has another source of error even in exact arithmetic. Keep the two comparisons separate.

## A small CPU lab

{{< lesson-script "check_attention.py" >}}

Run the three blocks in order with PyTorch. They use float64 on CPU, finite inputs and no dropout. We’ll compare [grouped heads](/courses/llm-inference/attention/sharing-keys/) with a simple implementation that expands the keys and values. The test shapes are deliberately small enough to inspect.

### Build a slow reference

In `[B, H, M, D]`, the axes are batch, query head, query position and width. Keys and values have `G` heads and `N` positions. The boolean mask has shape `[B, 1, M, N]`. It can also have a batch dimension of one when every example uses the same mask.

```python
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

torch.manual_seed(17)
torch.set_num_threads(1)

def reference(q, k, v, keep):
    copies = q.size(1) // k.size(1)
    keys = k.repeat_interleave(copies, dim=1)
    values = v.repeat_interleave(copies, dim=1)
    scores = (q @ keys.transpose(-1, -2)) / q.size(-1)**0.5
    scores = scores.masked_fill(~keep, -torch.inf)
    empty = ~keep.any(-1, keepdim=True)
    p = scores.masked_fill(empty, 0).softmax(-1)
    return p.masked_fill(~keep, 0) @ values

def grouped(q, k, v, keep):
    groups = k.size(1)
    qg = q.unflatten(1, (groups, q.size(1) // groups))
    out = sdpa(qg, k.unsqueeze(2), v.unsqueeze(2),
               attn_mask=keep.unsqueeze(2), dropout_p=0.)
    return out.flatten(1, 2)

def close(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)
```

The grouped path splits the head axis into `G` groups with `H / G` queries each. K and V have a singleton axis there, so the library can broadcast them. This is an independent way to express the mapping, not evidence about physical memory traffic. The reference defines an empty row to be zero. We’ll test that convention explicitly.

### Compare the forward and backward passes

Use two examples with different padding. The second has one left pad and one right pad. Its first and last output rows must be zero. A width-three window lets us check a second mask without changing any of the layer math.

```python
pos = torch.arange(7)
distance = pos[:, None] - pos[None, :]
causal = (distance >= 0)[None, None]
valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1],
                      [0, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
padding = valid[:, None, :, None] & valid[:, None, None, :]

def sample(heads):
    return torch.randn(2, heads, 7, 8, dtype=torch.float64,
                       requires_grad=True)

for g in (1, 2, 4):
    q, k, v = sample(4), sample(g), sample(g)
    for pattern in (causal, causal & (distance < 3)):
        keep = pattern & padding
        expected = reference(q, k, v, keep)
        actual = grouped(q, k, v, keep)
        close(actual, expected)
        assert actual[1, :, [0, 6]].count_nonzero() == 0
        upstream = torch.randn_like(actual)
        def gradients(out):
            return torch.autograd.grad(out, (q, k, v), upstream)
        for a, b in zip(gradients(actual), gradients(expected)):
            close(a, b)
```

The same random upstream gradient asks both implementations how changing Q, K or V changes the same scalar loss. Shared KV heads must collect contributions from several queries. A backward pass that forgets one group could still give the right forward result.

**Try breaking the reference.** Replace both `repeat_interleave(copies, dim=1)` calls with `repeat(1, copies, 1, 1)`. The one-head and four-head cases can’t distinguish the two orderings. The two-head case should fail. Restore the reference before continuing.

### Split the sequence and change the future

Use fresh inputs without padding. Keep the full result, then process chunks of lengths 3, 1 and 3. The cache below is a growing view of precomputed keys and values. The test isolates [query offsets](/courses/llm-inference/attention/masks-and-positions/) from the machinery of a real allocator.

```python
with torch.no_grad():
    q, k, v = sample(4), sample(2), sample(2)
    full = reference(q, k, v, causal)
    chunks = []
    for start, stop in [(0, 3), (3, 4), (4, 7)]:
        visible = pos[:stop] <= pos[start:stop, None]
        chunks.append(grouped(q[:, :, start:stop], k[:, :, :stop],
                              v[:, :, :stop], visible[None, None]))
    close(torch.cat(chunks, dim=2), full)
    changed = v.clone()
    changed[:, :, 4:] += 1000
    after = grouped(q, k, changed, causal)
    close(after[:, :, :4], full[:, :, :4])
    assert not torch.allclose(after[:, :, 4:], full[:, :, 4:])
print('Outputs, gradients, chunks and causality passed')
```

The final assertion checks that the perturbation actually reached a visible row. Now change `pos[start:stop, None]` to `pos[:stop-start, None]`. You’ve reset the query positions to zero for each chunk. The first chunk is still right. The one-token chunk can now see only key zero.

## Take the test into a real model

Turn off training behavior and pass `dropout_p=0` to functional SDPA. Feed the same token IDs in both runs, even if one would sample a different continuation. This is called **teacher forcing**. Compare the logits, the model’s scores before sampling, at matching positions. Then find the first layer and token where the outputs differ.

| Case | What to vary | What a failure suggests |
| --- | --- | --- |
| Lengths 1, 15, 16, 17 for a 16-slot block | Change chunk boundaries and reorder physical pages | Wrong offset or partial block handling |
| One request alone and in a padded batch | Change neighbor lengths and fill unused slots with large finite values | Padding or request isolation error |
| A rotating cache | Cross a wrap boundary and compare with full recomputation using the same window | Slot index mistaken for rotary position |
| Sparse retrieval | Hold selected indices fixed, then test selection separately | Gather error versus ranking or tie policy |
| Scores near 1,000 or all equal | Add the same finite constant to all visible scores | Overflow or incorrect normalization |

For lower precision, form the reference from the **same rounded inputs** cast up to float64. Otherwise input quantization and kernel error get mixed together. Check infinities and NaNs first. Report maximum absolute error and a relative norm such as \(\lVert y-r\rVert_2 / \max(\lVert r\rVert_2, \epsilon)\). Inspect near-zero rows in absolute units. The tolerances above are for these tiny double-precision tests. Calibrate new ones on a trusted implementation across lengths, dtypes and head widths before judging a candidate.

## Did the model get worse? {#quality}

A correct window can still forget a name. For a change to the model, I’d start with a paired test. Give both versions the same documents and ask for a detail placed near the beginning, middle or end. Keep the question at the end and vary the distance and number of plausible distractors. Record exact match in each bucket, including unanswered questions. [Lost in the Middle](https://arxiv.org/abs/2307.03172) shows why placement matters. [RULER](https://arxiv.org/abs/2404.06654) adds tasks such as following linked facts and aggregating information.

For language modeling, sum the negative log probabilities of the held-out target tokens, divide by the number of scored tokens and exponentiate to get perplexity. Keep tokenization, targets, truncation, window overlap and context policy comparable. If one segment has 10 tokens with mean loss 1 and another has 90 with mean loss 2, the combined mean is 1.9, not 1.5. Perplexity is about 6.69.

Compare trained architectures at stated training budgets. If you changed the mask only at inference, say so. Report seeds and variation. For a paired accuracy difference, resample whole documents with replacement, keep each model pair together and report the middle 95% of the bootstrap differences. Don’t treat overlapping spans from a single document as independent trials.

### Compare at the same budget

A small example from [our N-gram Transformer study](https://arxiv.org/html/2612.37972v1) shows why matching the amount of work matters. Table 13 compares policies that skip an average of 2.1 layers per token in the same 1.3 billion parameter model. This is a decision about skipping layers, not a comparison of attention kernels.

| Policy | Reported speedup | Perplexity increase |
| --- | ---: | ---: |
| Learned certainty | 10.7% | 0.16 |
| Random | 10.7% | 0.41 |
| Token frequency | 10.8% | 0.27 |

The baseline is the same model without skipping. Lower perplexity is better. If we’d only reported time, random and learned selection would look interchangeable. For a sparse head, you can ask the same question by holding the number of retained keys fixed and changing how you choose them. Include the time spent selecting keys.

Decide in advance which quality loss would matter for your application. If uncertainty still spans that limit, collect more examples before declaring a win. Then [time the two phases separately](/courses/llm-inference/attention/efficiency/).
