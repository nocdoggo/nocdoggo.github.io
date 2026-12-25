---
title: "How Many Keys Do Four Heads Need?"
linkTitle: "Shared and Latent Keys"
type: docs
weight: 22
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Compare MHA, GQA, MQA and multi-head latent attention. Calculate what each design saves between tokens."
---

A decoder has four heads. Each produces a different query for the next step. Does that mean it needs four copies of the conversation?

With ordinary **multi-head attention** (MHA), each head learns its own key and value projections. Those four histories can be different. During generation the server keeps them in the **KV cache** so it doesn’t have to run the whole prompt again. Every new token adds another entry to each history.

## Share the projections, keep the questions

[Multi-query attention](https://arxiv.org/abs/1911.02150) (MQA) gives all the query heads one set of keys and values. [Grouped-query attention](https://arxiv.org/abs/2305.13245) (GQA) puts the heads in groups. Each group gets one KV head. Nothing requires the queries in a group to agree.

![Four query heads use four different KV heads in MHA, two shared heads in GQA and one shared head in MQA.](heads.svg)

*Read down a column. The number of queries stays at four while the number of stored histories falls from four to two to one.*

Consider just two scalar keys, `[1, −1]`, with values `[8, 2]`. A query of `1` assigns the first key about 88% of the weight and returns about 7.285. A query of `−1` reverses those weights and returns about 2.715. Sharing the values still leaves room for very different answers.

### Which KV head does a query use?

Write `H` for the number of query heads and `G` for the number of KV heads. In equal contiguous groups, `H` must be divisible by `G`. Query head `h`, starting from zero, uses KV head `h // (H // G)`. Four queries and two KV heads give `[0, 0, 1, 1]`. Repeating the entire list of heads twice would give `[0, 1, 0, 1]`, a different model.

| Tensor | Shape for one batch of size B |
| --- | --- |
| Queries | `[B, H, new positions, key width]` |
| Keys | `[B, G, visible history including new positions, key width]` |
| Values | `[B, G, same history, value width]` |
| Head outputs before concatenation | `[B, H, new positions, value width]` |

To get a simple reference, repeat each KV head with `repeat_interleave` along the head axis. [The correctness lab](/courses/llm-inference/attention/correctness/) compares that calculation with a grouped one. Physically repeating a large cache can eat up the memory savings you meant to measure.

## Count bytes per token

For a uniform stack, multiply the layers by the KV heads per layer, the sum of key and value widths, and bytes per element. Let’s use 32 layers, 32 query heads, width 128 for both K and V, and two bytes per element. With eight KV heads the calculation is `32 × 8 × (128 + 128) × 2 = 131,072 bytes`, or 128 KiB per token.

Each request below has processed 4,096 tokens. The number in parentheses is the KV head count.

| Layout | Per token | One request | Four requests |
| --- | ---: | ---: | ---: |
| MHA (32) | 512 KiB | 2 GiB | 8 GiB |
| GQA (8) | 128 KiB | 512 MiB | 2 GiB |
| MQA (1) | 16 KiB | 64 MiB | 256 MiB |

Try it in the [KV cache calculator](/courses/llm-inference/systems/prefill-and-kv-cache/#kv-cache-calculator). Start from the defaults, keep the shared prefix at zero and change only the KV head count. The table counts raw payload, before allocator overhead or replication across devices.

The first change cuts the payload to a quarter. It does **not** cut the number of query and key comparisons to a quarter. All 32 query heads still score the same positions. Whether a kernel can reuse the shared bytes across those heads determines how much traffic it saves.

### Can I convert a checkpoint?

Say two heads disagree on which key matches a word. Averaging the projection weights can remove that distinction. Ainslie and colleagues initialized groups by pooling KV projections and then trained the model further. They evaluated the resulting checkpoints. That’s a different experiment from asking if a kernel implements an existing GQA checkpoint correctly.

## Store a latent vector instead

[DeepSeek-V2](https://arxiv.org/html/2405.04434v5) takes another route with **multi-head latent attention** (MLA). It learns a shorter vector, or latent, for each position. Head-specific linear maps turn that latent into the content portions of keys and values. The heads can recover different features from the same stored vector.

Take one head and write vectors as columns. Let \(c_j\) be the latent at position \(j\). If the content key is \(U_K c_j\), its dot product with a query can be rearranged:

\[
q^\top (U_K c_j) = (U_K^\top q)^\top c_j.
\]

Project the new query once instead of expanding every old key. For the values, once we know the weights \(p_j\), we can also move the projection outside the sum:

\[
\sum_j p_j U_V c_j = U_V \left(\sum_j p_j c_j\right).
\]

Try `c = [2, 1]`, a content key map with diagonal `[3, 4]` and query `[1, 2]`. Expanding the key gives `[6, 4]`, so the score before scaling is 14. Moving the map to the query gives `[3, 8]` and the same 14. We changed the order of operations within this model. We haven’t recovered arbitrary MHA weights.

### Why the position key stays separate

Put a different [RoPE rotation](/courses/llm-inference/attention/masks-and-positions/) after each expanded key and suddenly the map we’d like to move depends on `j`. DeepSeek-V2 separates out a shared rotary key. The score combines a content dot product with a positional dot product before scaling and softmax. The compact cache needs **both** the latent and that positional key.

For example, with a 512-element latent and a 64-element rotary key, one layer needs `(512 + 64) × 2 = 1,152` bytes per token at two bytes each. Across our hypothetical 32 layers that’s 36 KiB per token, or 144 MiB for 4,096 tokens. This example isn’t a model configuration or a promise of lower latency. The projections cost work, and an implementation may store expanded tensors. Don’t enter the latent width as a KV head count in the calculator.

### Check the compact path

Here’s one head with three stored positions. Use the same positional term in both calculations. The first path expands every key and value. The second projects one query, mixes the latents and only then expands the output. Each latent is a row in the code, so the transposes move to the other side.

```python
import torch

torch.manual_seed(5)
def draw(*shape):
    return torch.randn(*shape, dtype=torch.float64)

c = draw(3, 2)
uk, uv = draw(4, 2), draw(5, 2)
q = draw(4)
rotary_keys, rotary_query = draw(3, 2), draw(2)
position = rotary_keys @ rotary_query
scale = (q.numel() + rotary_query.numel()) ** -0.5

def weights(content):
    return ((content + position) * scale).softmax(dim=0)

expanded = weights((c @ uk.T) @ q) @ (c @ uv.T)
compact = (weights(c @ (uk.T @ q)) @ c) @ uv.T
torch.testing.assert_close(compact, expanded)
```

The positional vectors stand in for already rotated coordinates. The scale uses the combined query width, not the latent width. This checks the two rearrangements in isolation. It doesn’t test a checkpoint’s rotation schedule or other layers.

All these designs can still read every position. In [sparse attention](/courses/llm-inference/attention/sparse-attention/), we’ll keep the head fixed and change which positions it reads.
