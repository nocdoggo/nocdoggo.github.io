---
title: "KV Cache Management"
linkTitle: "KV Cache Management"
type: docs
weight: 32
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Fit two replies into four blocks. Trace each allocation and decide what the server can release when a request ends."
---

The [first lesson](/courses/llm-inference/systems/prefill-and-kv-cache/) ended with six cached positions. Now imagine two people ask the same question and get different replies. The server has eight slots left for their KV data. Can it hold two histories of six tokens each?

Yes, if both requests can share the first four positions. To see how, give each request a row on paper and draw four boxes for the server. Each box holds two positions. We’ll call a box a **block** and number the blocks P0 through P3.

## Three ways to make room

A **dynamic cache** grows as the model processes new tokens. A simple implementation appends new keys and values to tensors. If that involves copying the old tensors at every step, long replies get expensive.

A **static cache** reserves a maximum length up front and writes to known positions. Fixed shapes help some compilers. A short request may leave much of its reservation idle, and an attention implementation may still do work on masked positions.[^hf]

A **paged cache** allocates fixed-size blocks from a pool. The request sees a sequence in order even if its blocks sit far apart in memory. A server can reserve the pool up front and still assign blocks to individual requests as they grow. The size of the pool and the space a request currently uses are different measurements.[^paged]

## Build a block table

Request A has processed `[11, 22, 33, 44, 71, 72]`. Suppose the allocator handed out P2, P0 and P3, in that order. A’s **block table** is `[P2, P0, P3]`.

| Logical block | Token IDs | Physical block |
| --- | --- | --- |
| 0 | 11, 22 | P2 |
| 1 | 33, 44 | P0 |
| 2 | 71, 72 | P3 |

Where does token `72` live? Its position is 5 when we start at 0. Integer division gives `5 // 2 = 2`, the logical block number. The remainder `5 % 2 = 1` selects the second slot. Look up entry 2 in A’s table to find P3. Attention can now read the right value without rearranging the other blocks.

Request B has processed `[11, 22, 33, 44, 81, 82]`. Assume the requests belong to the same authorized cache scope and used the same model and input settings. B can point to P2 and P0 for its first four positions. It needs just P1 for its own ending.

![A maps to P2, P0 and P3. B maps to P2, P0 and P1. Both use the same physical blocks for the first four tokens.](block-table.svg)

*Read each row from left to right. The lower row of boxes shows what actually occupies memory. Physical order never changes the order of the tokens.*

There are six entries across the two tables but only four distinct blocks. At [128 KiB per position](/courses/llm-inference/systems/prefill-and-kv-cache/#worked-hypothetical-example), the server stores 1 MiB instead of 1.5 MiB. That saving assumes both requests are resident at the same time. A later request might save prefill work even if the two never overlap.

## What if a branch starts in the middle of a block?

Rewind to when A has only processed `71` after the prompt. Its last block is `[71, empty]`. Fork A into two candidates. One wants to append `72`, the other `82`.

Both cannot write to the same empty slot. In a **copy-on-write** design, the server copies the partial block for one branch before writing. The two branches now have `[71, 72]` and `[71, 82]` in separate blocks. They still share the two full blocks.[^paged]

This example concerns a fork of a running request. A server that looks up previously completed prefixes may admit only full blocks to that lookup. In that case a five-token match with a two-token block size can supply four cached positions. The server processes the fifth again.[^apc]

## When all four blocks are busy

Return to the original A and B with different endings. A **reference count** records how many live requests use a block. P2 and P0 each have two references. P3 and P1 each have one.

1. A third request C arrives with the same first four tokens and a new ending. It needs one more block. All four have live readers, so C waits.
2. A finishes or is cancelled. Once outstanding reads complete, the server releases A’s references. P2 and P0 each drop to one. P3 drops to zero.
3. P3 can stay indexed for a future hit while idle. When C needs the space, the manager removes the old mapping before overwriting P3. B’s table still works.

**Release** ends a request’s claim on a block. **Eviction** removes cached contents from consideration for reuse. They need not happen at the same moment. A block with zero live readers may still contain useful data.

If no block is available, the scheduler can delay admission or pause a request and save or recompute its state later. Discarding part of a running request’s history without restoring it changes what a full-attention model can see.

## Reconcile the memory numbers

To reproduce the example in the [KV cache calculator](/courses/llm-inference/systems/prefill-and-kv-cache/#kv-cache-calculator), enter six tokens per sequence, two sequences, two tokens per block and four shared prefix tokens. Leave the model settings unchanged. The result should be 1 MiB across four blocks.

For a block size of `S` positions, a private sequence of length `T` needs `ceil(T / S)` blocks. With 33 positions and 16 slots per block, the server assigns three blocks. That’s 48 slots with 15 unused. Smaller blocks can reduce this waste, but they require more table entries and may change how efficiently the kernel reads memory.

When requests share blocks, count distinct physical IDs instead of adding the lengths of their tables. Then distinguish three quantities:

* **Live KV data:** the occupied positions that running requests need, counting shared positions once.
* **Assigned capacity:** all slots in their blocks, including unused space in the last block of each branch.
* **Reserved pool:** memory held for active, idle and empty blocks. Device telemetry can show the pool as allocated even when the server can admit more work.

Model weights, temporary tensors, communication buffers and allocator overhead also use device memory. If the measured total looks high, compare the pool’s free-block count with the number of active requests before changing the model.

## Choices under memory pressure

| Choice | What it costs or changes |
| --- | --- |
| Recompute a paused request | Replay the missing prefix before resuming. This costs compute and can delay other requests. |
| Offload KV to host memory | Move the same bytes back before attention needs them. The transfer can become the bottleneck. |
| Quantize the cache | Store fewer bits per element. Account for scales and any full-precision region, then measure changes in output quality. |
| Use a model with sliding-window layers | Retain only the window those layers require. Full-attention layers in a hybrid model still need their longer history. |

These choices are not interchangeable.[^hf] In particular, imposing a short window on a model trained to use full attention can change its predictions. Offloading unchanged values, by contrast, changes their location.

To compare two policies, replay the same arrivals, prompts and generation limits. Record queue time, time to first token, gaps during decode, free blocks, reused positions and recomputations. Separate cold runs from runs with a matching prefix already resident. A fast first token can hide a pause later in the reply.

**Quick check.** If B finishes first, which block could C take? P1. P2 and P0 still belong to A, and A’s final two positions still occupy P3.

## Primary references

[^hf]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/kv_cache), on dynamic, static, offloaded, sliding-window and quantized caches.
[^paged]: Kwon et al., [PagedAttention](https://arxiv.org/html/2309.06180v1), section 4 on block tables, parallel sampling and copy on write.
[^apc]: vLLM, [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/), on full blocks, allocation and eviction. Check the documentation for your engine version.

**Previous:** [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/) · **Next:** [Prefix Trees and Cache Graphs](/courses/llm-inference/systems/kv-cache-graphs/).
