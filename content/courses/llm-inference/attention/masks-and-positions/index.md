---
title: "Which Tokens Can a Query See?"
linkTitle: "Masks and Positions"
type: docs
weight: 21
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Draw a mask for a cached prefix, then see how RoPE and ALiBi use the distance between two tokens."
---

You’ve processed three tokens and saved their keys and values. Two more arrive together. You ask a library for causal attention and the first new token reads only the very first key. No exception, no strange shape. Why is most of the conversation missing?

## Draw the rows before writing code

A row belongs to a **query**. A column belongs to a **key** and its matching value. Before computing softmax, cross out any column the row must not see. In [scaled dot-product attention](/courses/llm-inference/getting-started/attention/#scaled-dot-product-attention) we do this by setting its score to negative infinity.

| Situation | What can each query read? |
| --- | --- |
| Bidirectional self-attention | Each input position sees all real tokens in the same example. |
| Causal self-attention | Each decoder position sees real tokens up to and including itself. |
| Translation cross-attention | A decoder query sees the whole source sentence, even beyond the current target index. |
| Prefix language model | Prompt rows see the full prompt. Continuation rows see the prompt and their causal history. |

Self and cross describe where the vectors come from. Causal and bidirectional describe visibility. You can have causal cross-attention, for example when translating live speech that hasn’t finished yet. There the source cutoff follows the available audio, not necessarily the target word number.

### A rectangle with two possible alignments

For a complete five-token sequence, key `j` is allowed if `j ≤ i`. Now keep only query rows 3 and 4. Their *local* row numbers are 0 and 1. The first still needs keys 0 through 3.

![Rows 3 and 4 of a five by five causal mask contain four and five allowed keys. An upper left two by five triangle contains only one and two.](offset.svg)

*Reusing a prefix removes query rows from the top. It doesn’t remove key columns from the left.*

For `P` cached tokens followed by a contiguous chunk, row `i` has position `P + i`. Use `j ≤ P + i` when the key array starts at position zero. The shortcut `P = key length − query length` works only if the queries are the final positions of that array, with no spare capacity or padding. A cache with room for 2,048 entries might contain just three.

Here’s a small test. Set all scores to zero. Every output is now the mean of the visible values, which makes an alignment mistake easy to spot.

```python
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

q = torch.zeros(1, 1, 2, 1)
k = torch.zeros(1, 1, 5, 1)
v = torch.arange(1., 6.).view(1, 1, 5, 1)
qpos = torch.tensor([3, 4])
kpos = torch.arange(5)
keep = kpos[None, :] <= qpos[:, None]
out = sdpa(q, k, v, attn_mask=keep, dropout_p=0.)
upper_left = sdpa(q, k, v, is_causal=True, dropout_p=0.)
torch.testing.assert_close(out.flatten(), torch.tensor([2.5, 3.]))
torch.testing.assert_close(upper_left.flatten(), torch.tensor([1., 1.5]))
```

[PyTorch 2.7 SDPA](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.scaled_dot_product_attention.html) aligns its built-in non-square causal mask at the upper left. Other APIs may align differently. Here `True` in the explicit boolean mask means **keep**. In [nn.MultiheadAttention](https://docs.pytorch.org/docs/2.7/generated/torch.nn.MultiheadAttention.html) a `True` in `key_padding_mask` means **ignore**. A floating mask in SDPA is added to scores, so a floating 0 or 1 won’t hide a key.

For one new query and only valid past and current keys, every key is allowed. You can omit the mask in that case. Include one future token, an unused slot or the wrong request’s keys and that shortcut fails.

## Put padding and document boundaries back

Suppose a training batch packs two short documents into one row to avoid padding. A plain causal mask lets the second document read the first. If the examples should be independent, require equal document IDs **and** causal order. When you pad a shorter example, require valid keys too. For a batch of heads, a mask of shape `[batch, 1, queries, keys]` shares the rule across heads without treating batch indices as head indices.

Left padding gives a useful test. Store two pads followed by tokens A, B and C. The query for C must read A, B and C, regardless of where the pads sit. Give the pads extreme values. If the answer changes, the key mask failed. Drop padded query rows or explicitly return zero for them [as in the reference](/courses/llm-inference/getting-started/attention/#reference-implementation). Don’t define a probability distribution by dividing zero by zero.

## How far away is a key?

A mask tells us whether a pair is legal. If two legal keys contain the same word, we might still care which one came last. [Absolute position embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/) add a vector to the token representation. Here are two ways to put distance into the score itself.

### ALiBi adds a cost for distance

For a causal head with positive slope `a`, [ALiBi](https://arxiv.org/abs/2108.12409) subtracts `a × (query position − key position)` from each allowed score. Heads can have different slopes. At position 4, take equally good keys at 1 and 3. With slope 0.5, their penalties are 1.5 and 0.5. The nearer key gets `exp(1)` times the weight of the other. A sufficiently good content match can still win from far away.

### RoPE rotates pairs of coordinates

[Rotary position embedding](https://arxiv.org/abs/2104.09864), or RoPE, rotates each pair in the rotary part of a query or key by an angle proportional to position. Different pairs use different frequencies. For one pair at frequency \(\theta\), call the rotation at position \(p\) the matrix \(R_p\). Then

\[
(R_i q)^\top(R_j k) = q^\top R_{j-i} k.
\]

Transposing the first rotation reverses its angle. With two identical unit vectors `[1, 0]` and a toy angle of 90 degrees per token, the unscaled dot product is 1 at distance zero, 0 one step away and −1 two steps away. Move both positions forward by ten and the relative angle is unchanged. Unlike the ALiBi penalty, this contribution needn’t decrease steadily with distance.

This identity assumes the same rotation schedule and the same unrotated vectors. It doesn’t guarantee good predictions beyond the lengths seen in training.

## A cache slot is not a position

A ring buffer of length four can put token 6 in slot 2. If a key was rotated for position 6 before you stored it, don’t rotate it again for slot 2. Track logical positions, lengths and document IDs independently of the memory layout. A useful check is to permute the physical slots, carrying the keys, values and their metadata together. The output should stay the same up to rounding.

We’ve fixed which columns one query may read. What if several heads need those same columns? Next, [let four heads share keys and values](/courses/llm-inference/attention/sharing-keys/).
