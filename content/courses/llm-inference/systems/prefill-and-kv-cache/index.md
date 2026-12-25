---
title: "Prefill and KV Cache"
linkTitle: "Prefill and KV Cache"
type: docs
weight: 31
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Follow four input tokens through attention and two decode steps. Work out what the model saves and how much memory it takes."
---

Suppose you ask a model a question and it starts to answer. By the time it writes the tenth word, does it have to read your whole question again?

In a sense, yes. Each new word can still depend on the first. But the model can save some of the work it did when it first read your question. Those saved numbers are the **key and value cache**, or **KV cache**.

This is the first of three lessons. We’ll follow one reply, [fit two replies into a small memory pool](/courses/llm-inference/systems/kv-cache-management/), then [use graphs to decide which work they can share](/courses/llm-inference/systems/kv-cache-graphs/). You can do the examples on paper.

## What a key and a value do

A **token** is one unit of input. It might be a word, part of a word or even punctuation. A tokenizer assigns each token an ID. The model converts these IDs into lists of numbers called vectors. Each **layer** updates the vectors and passes them to the next layer.

Think about the sentence “I left the keys on the table because it was empty.” To make sense of *it*, the model can draw information from *table*. **Attention** is the calculation that decides how much information to take from each available position. Within one attention head, the model makes three vectors for each position:

* A **query** represents what this position is looking for.
* A **key** gives other positions something to compare their queries with.
* A **value** carries the information a position contributes if it gets attention.

For a tiny numerical example, suppose two positions receive attention weights of 0.75 and 0.25. If their values are `[4, 0]` and `[0, 8]`, the result is `0.75 × [4, 0] + 0.25 × [0, 8] = [3, 2]`. The keys helped choose the weights. The values supplied the numbers we added.

In scaled dot-product attention, the model takes the dot product of the current query with each allowed key, divides by the square root of the head dimension and uses softmax to turn those scores into weights. For the vector math, see [Attention Mechanisms](/courses/llm-inference/getting-started/attention/).

### Why the old keys and values still work

We’ll use a decoder-only Transformer with ordinary causal attention and fixed model settings. The **causal mask** prevents a position from seeing tokens that come after it. Adding *empty* cannot change what *table* saw in any earlier layer. Each layer can therefore keep the keys and values it computed for *table*.[^cache]

The next position has its own query. It compares that new query with the stored keys and its own key. It needs the old values to compute the answer, but it has no use for the old queries or their attention weights. That’s why the cache keeps K and V at each layer instead of a growing square table of attention scores.

## Two phases, one growing sequence

Take the invented token IDs from [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/). Our prompt is `[11, 22, 33, 44]`. Assume the reply consists of `[71, 72, 73]`. These are examples, not a real tokenizer’s vocabulary.

**Prefill.** The model knows all four prompt tokens up front. It can process their positions in parallel within a layer while respecting the causal mask. It saves four pairs of keys and values per KV head. The final position produces scores for possible next tokens, and the selection rule picks `71`.

**Decode.** Feed `71` back in. The model computes its new key and value, appends them to the four saved pairs and attends to all five positions. This pass selects `72`. Feeding in `72` selects `73`, and we stop.[^paged]

![The three passes store four, five and six positions. Each selected token enters the cache only if it becomes input on the next pass.](kv-timeline.svg)

*The reply contains three tokens, but only two have gone back through the model. Token 73 is visible to the reader and still absent from the cache.*

Without a cache, a simple implementation would process `4 + 5 + 6 = 15` positions across the three passes. With a cache it processes `4 + 1 + 1 = 6` new positions. That ratio is **not a speedup estimate**. In the last pass each new query still reads six keys and six values. For dense attention the work of that read grows with context length.

This distinction matters when you measure a service. A long prompt can delay the first token. A long history can also slow the tokens that follow, even with a warm cache. Queueing and network delays contribute to the time a reader sees.

## Derive the memory budget

Start with a single token. Each layer saves a key and a value for each KV head. Multiply by the number of elements in each vector and the bytes per element.

```text
bytes per token = 2 × L × H_kv × d_h × s
KV payload      = bytes per token × B × T
```

| Symbol | What to count |
| --- | --- |
| L | Attention layers |
| H_kv | Key and value heads per layer |
| d_h | Elements in one key or value vector |
| s | Bytes per element, typically 2 for FP16 or BF16 |
| B | Independent sequences, including separate candidate replies |
| T | Positions already processed per sequence |

This calculation assumes uniform full-attention layers, equal key and value sizes, equal lengths and no sharing. For different lengths, replace `B × T` with the sum of the retained lengths. For different layer types, calculate their storage separately and add it up.

### Worked hypothetical example

Consider 32 layers, 8 KV heads, 128 elements per head and two bytes per element. Each of four independent requests has processed 4,096 tokens.

```text
One token:     2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB
One request:   4,096 × 128 KiB = 512 MiB
Four requests: 4 × 512 MiB = 2 GiB
```

KiB, MiB and GiB use powers of 1,024. If every request grows by another 1,024 positions, add `4 × 1,024 × 128 KiB = 512 MiB`. That brings the total to 2.5 GiB. The weights and temporary working memory still have to fit somewhere.

## Why GQA changes the answer

With **multi-head attention**, every query head has its own KV head. **Grouped-query attention** (GQA) lets several query heads use one KV head. In **multi-query attention**, all query heads use a single KV head.[^gqa] Here is what happens if we change only the number of KV heads in our example.

| Layout | Query heads | KV heads | Four requests |
| --- | ---: | ---: | ---: |
| Multi-head | 32 | 32 | 8 GiB |
| Grouped-query | 32 | 8 | 2 GiB |
| Multi-query | 32 | 1 | 256 MiB |

Read the KV head count from the model configuration. Changing it in a memory estimate won’t turn an existing checkpoint into a GQA model. Even when several heads share keys and values, each query still computes its own attention weights.

For the head mapping and a different way to store keys, see [shared and latent keys](/courses/llm-inference/attention/sharing-keys/). The calculator below counts separate K and V vectors. A latent cache or a recurrent state needs a different formula.

## KV cache calculator

Start with the four requests above. The **KV budget** is the memory you have left for the cache after allowing for weights, temporary buffers and other work. Change the number of KV heads from 8 to 32 and watch the same requests exceed a 3 GiB budget.

{{< kv-calculator >}}

**Try sharing a prompt.** Reset the example and set the shared prefix to `1024`. The four requests now need only 1.625 GiB. One copy of the prefix replaces four copies, saving `3 × 1024 × 128 KiB = 384 MiB`. Try `1030` instead. The extra six tokens don’t fill another 16-token block, so the savings stay the same.

Start with the raw payload, subtract the shared savings and add unused space to get the block allocation. The estimate assumes equal lengths, uniform full-attention layers and a common prefix that all requests are allowed to reuse. It rounds each sequence up to whole blocks and shares only complete prefix blocks. Set the block size to `1` for a slot-by-slot estimate. Cache formats count payload bytes only. Quantization scales, block metadata and reserved spare capacity cost extra. The next lesson explains [how a block table works](/courses/llm-inference/systems/kv-cache-management/#build-a-block-table).

## Logical contents versus physical allocation

Our six processed tokens need `6 × 128 KiB = 768 KiB` of KV data. If the server hands out space in groups of four tokens, it must reserve eight slots, or 1 MiB. The two spare slots explain the gap. We’ll see how the server uses them in [KV Cache Management](/courses/llm-inference/systems/kv-cache-management/).

## Prefix reuse is also an isolation decision

A second request with the same opening may be able to reuse the first request’s work. Matching words are only a starting point. The token IDs, model, positions and other inputs must agree, and the service must permit sharing. [Prefix Trees and Cache Graphs](/courses/llm-inference/systems/kv-cache-graphs/) shows why even identical text can miss the cache.

## Diagnostic checklist

* **Which tokens have actually run?** For 100 prompt tokens and four selected outputs, the last pass may leave only 103 positions in the cache. Budget for 104 if the service might continue.
* **Where is the wait?** Separate the wait for the first token from gaps later in the reply.
* **What does the memory number include?** Compare the calculated KV payload with the allocated slots before counting model weights and other buffers.

**Quick check.** If we continue our example for one more output, what do we feed in? Token `73`. Its query attends to seven positions, including itself, and the model selects the eighth token.

## Primary references

[^cache]: Hugging Face Transformers, [How caching works](https://huggingface.co/docs/transformers/cache_explanation), on causal attention, per-layer storage and mask length.
[^paged]: Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/html/2309.06180v1), sections 2 to 4.
[^gqa]: Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/).

**Previous:** [Systems reading guide](/courses/llm-inference/systems/) · **Next:** [KV Cache Management](/courses/llm-inference/systems/kv-cache-management/).
