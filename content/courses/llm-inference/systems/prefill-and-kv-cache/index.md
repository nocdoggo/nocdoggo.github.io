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
summary: "Follow a request through prefill and decode, estimate KV memory, and reuse prefixes without crossing trust boundaries."
---

A language model does not perform the same work before and after its first output token. Understanding that boundary explains why shortening a prompt, reducing output length, and changing concurrency solve different problems. This chapter follows a decoder-only, causal Transformer with ordinary full attention. Sliding-window and other architectures need adjustments described below.

## Two phases, one growing sequence

During **prefill**, all prompt token IDs are already known. The model processes their positions in parallel within each layer, subject to a causal mask: a position cannot attend to later positions. It computes keys and values for the prompt and produces the logits used to select the first output token. Parallel processing does not mean removing the causal dependency between layers.

During ordinary **decode**, the newly selected token becomes the next input. Its keys and values are appended to the cache, and its query attends to the preceding cached state and its own position. The resulting logits select another token. Future output tokens are unknown, so these decode iterations are sequential within a request. The PagedAttention paper describes this prompt/generation split explicitly.[^paged]

| Property | Prefill | Ordinary decode |
| --- | --- | --- |
| New positions processed | Many known prompt positions | Usually one per active sequence per iteration |
| Main opportunity | Large matrix operations and efficient attention | Reuse weights across requests and reuse past KV |
| User-visible effect | A major contributor to first-token delay | A major contributor to gaps between output tokens |
| State growth | Populate prompt KV | Append processed output-token KV |

Prefill often has higher arithmetic intensity; small-batch decode often encounters memory-bandwidth limits. These are tendencies, not universal laws. Long-context attention, large batches, communication, and CPU scheduling can change the bottleneck. A long time to first token also includes queueing and transport, not just prefill.

For a prompt of 100 tokens and a response of 4 tokens, ordinary generation can use one prefill plus three subsequent decode passes. Immediately after selecting the fourth output, the cache may contain only 103 processed positions: the last selected token need not have been fed back. Capacity planning can conservatively reserve all 104 positions. This distinction prevents both timing and cache-accounting off-by-one errors.

## Derive the memory budget

A KV cache stores **keys and values**, not a saved attention-score matrix. For uniform layers, equal sequence lengths, no sharing, and equal key/value dimensions, its logical payload is:

```text
M_KV = 2 × B × L × H_kv × d_h × T × s  bytes
```

| Symbol | Meaning |
| --- | --- |
| 2 | Separate key and value tensors |
| B | Number of live sequences, including separate candidate branches |
| L | Number of attention layers |
| H_kv | KV heads per layer, not necessarily query heads |
| d_h | Elements per head for each key or value |
| T | Cached token positions per sequence, prompt plus processed continuation |
| s | Bytes per stored element; 2 for FP16 or BF16 payload |

Multiply the elements for one token by the number of retained tokens. For unequal lengths, replace `B × T` by `sum(T_i)` over live sequences. For heterogeneous layers, sum each layer's head count, dimension, storage size, and retained length separately. Encoder-decoder cross-attention and model-specific compressed states require their own accounting.

This equation is **not total device memory**. Add model weights, temporary activations, attention workspaces, communication buffers, graph allocations, allocator overhead, and safety headroom. Quantized caches also need scales and sometimes unquantized residual regions. A preallocated pool may look full in device telemetry while many blocks remain available to the serving engine.

### Worked hypothetical example

Assume four independent sequences, 32 full-attention layers, 8 KV heads, head dimension 128, and two-byte cache elements. Each sequence currently retains 4,096 positions. These are teaching assumptions, not specifications or measurements of a named model.

```text
One cached token across all layers:
2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB

One sequence:
131,072 × 4,096 = 536,870,912 bytes = 512 MiB

Four sequences:
4 × 536,870,912 = 2,147,483,648 bytes = 2 GiB
```

Here KiB, MiB, and GiB mean powers of 1,024. Extending every sequence by another 1,024 cached positions adds `4 × 1,024 × 128 KiB = 512 MiB`. The total becomes 2.5 GiB before overhead. If there were exactly 3 GiB available **for payload alone**, 24,576 positions would fit across these sequences. That arithmetic ceiling is not a safe admission limit: unfinished requests can grow, and physical blocks round allocations upward.

## Why GQA changes the answer

In multi-head attention, each query head has its own KV head. **Grouped-query attention (GQA)** lets several query heads share a KV head; multi-query attention uses only one KV head. The GQA paper defines this intermediate grouping.[^gqa] Read the checkpoint configuration rather than inferring cache size from hidden width alone.

Holding everything else in the example fixed gives:

| Attention layout | Query heads | KV heads | Four-sequence KV payload |
| --- | ---: | ---: | ---: |
| Multi-head | 32 | 32 | 8 GiB |
| Grouped-query | 32 | 8 | 2 GiB |
| Multi-query | 32 | 1 | 0.25 GiB |

Fewer KV heads reduce storage and potential KV traffic, not all model computation by the same factor. GQA is an architectural property, not permission to discard heads from an existing checkpoint at serving time. Quality and kernel efficiency still depend on the model and implementation.

## Logical contents versus physical allocation

Hugging Face distinguishes caches that grow dynamically from static caches that reserve a maximum shape.[^hf] Static shapes can help compilation but may reserve unused positions. For sliding-window layers, retained KV stops growing at the window limit; do not multiply every layer by the full conversation length. A hybrid model may have both windowed and full-attention layers.

Paged allocation instead assigns fixed-size physical blocks as needed. For a hypothetical 16-token block size, 33 cached positions require 3 blocks, or 48 slots. Fifteen slots remain unused in the last block. Paging reduces reservation waste and supports sharing; it does not make a cached token's key and value vectors disappear.

## Prefix reuse is also an isolation decision

A prefix cache reuses earlier prefill work when a new request has the same computational prefix. It is not a cache of complete answers. The new suffix still needs processing, and subsequent decode still attends to the prefix.

Matching visible text is insufficient. Reuse requires compatible token IDs, positions, masks, model weights, adapters, and other inputs affecting the cached states. A different chat template can change tokenization; a matching image placeholder cannot stand in for a different image. Keep cache namespaces tied to model and input-processing revisions, and invalidate incompatible entries after updates.

vLLM's design hashes full blocks with their preceding prefix and additional identifiers, including adapter or multimodal information and an optional cache salt.[^prefix] Treat shared blocks as immutable until a safe copy-on-write operation; one continuation must not overwrite another's history.

There is also a privacy issue: a cache hit can reveal information through timing even if no cache tensor is returned. Scope reuse to an authorized tenant or trust group. A trusted gateway should assign and enforce isolation identifiers rather than trusting arbitrary caller-chosen values. Salting is not encryption, authentication, or a retention policy. Restrict cache telemetry and storage access, define eviction and deletion behavior, and test that unrelated tenants cannot obtain cross-tenant hits.

## Diagnostic checklist

1. **Count actual tokens.** Include templates, retrieval context, and output limits; characters are not tokens.
2. **Identify the phase.** Separate queue wait, prefill, first-token delivery, and later decode gaps before selecting an optimization.
3. **Reconcile memory.** Compare predicted live KV payload with allocated blocks, reusable prefix blocks, and total device usage.
4. **Check growth.** Record active sequences, candidate branches, context lengths, and preemptions over time, not just at startup.
5. **Test reuse honestly.** Compare cold and warm prefixes while keeping suffixes and output limits comparable; report reused tokens, not merely hit requests.
6. **Inspect correctness and isolation.** Verify masks, positions, revision invalidation, and trust-boundary separation before relying on cache savings.

The next step is deciding which requests get access to that finite cache and to each model iteration.

## Primary references

[^paged]: Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/html/2309.06180v1), especially §§2–4.
[^gqa]: Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/).
[^hf]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), including dynamic, static, sliding-window, and quantized cache behavior.
[^prefix]: vLLM, [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/), including hashing and cache isolation. Implementation details are version-dependent.

**Previous:** [Systems reading guide](/courses/llm-inference/systems/) · **Next:** [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/).
