---
title: "Prefix Trees and Cache Graphs"
linkTitle: "Prefix Trees and Cache Graphs"
type: docs
weight: 33
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Find a reusable prefix, track who still needs each block and run a small Python cache simulator without a GPU."
---

Two requests end with exactly the same question: “How much does it cost?” One starts with a description of a bicycle, the other with a description of a laptop. Could a server compute the question once and reuse those keys and values for both?

In an ordinary causal Transformer, **no**. At later layers the question already carries information about what came before it. The word *it* has different context in the two requests. A cache that matches only the last few tokens can silently substitute the wrong state.

Graphs help with three separate decisions. A prefix tree tells us **what matches**. A graph of requests and blocks tells us **what is in use**. A graph of future work can suggest **what to keep**. We'll draw all three for the [four-block server](/courses/llm-inference/systems/kv-cache-management/).

## Find the longest matching prefix

A graph consists of nodes and the edges that connect them. A **tree** is a graph with a single path from the root to each node. In a **trie**, or prefix tree, following a path spells out a sequence of token IDs. A **radix tree** compresses a run of edges without branches into one edge labeled with several tokens.

Suppose we have processed request A. Start with a single edge labeled `[11, 22, 33, 44, 71, 72]`. Now B arrives with `[11, 22, 33, 44, 81, 82]`.

1. Walk from the root until `81` fails to match `71`.
2. Split the old edge after `44`. The shared path now represents four tokens.
3. Keep the old ending under one branch. Process B’s two new tokens and attach their state to a second branch.

![The path from the root through 11, 22, 33 and 44 branches to 71 and 72 for A or 81 and 82 for B. A different opening cannot take either shortcut.](prefix-tree.svg)

*The shared path represents the same history. A branch point marks the first decision that differs, even if the paths later contain some of the same token IDs.*

Try `[11, 22, 99, 44, 71, 72]`. The longest matching prefix ends at `22`. The last three IDs match A again, but we cannot jump back onto A’s branch. Even the key for `44` can depend on `99` at a deeper layer.

### Two ways to index the same history

**SGLang.** The RadixAttention paper describes a radix tree whose paths index cached KV tensors. When memory fills, the policy evicts the least recently used eligible leaf. Removing a leaf can leave its shared ancestors available. Nodes used by running requests stay protected.[^radix]

**vLLM.** The documented prefix cache identifies a full block by its parent’s hash, the block’s own token IDs and extra context such as adapter or image identity. The parent links the block to all earlier blocks without storing a literal tree. With two-token blocks, `[71, 72]` following `[11, 22, 33, 44]` has a different parent from `[71, 72]` following `[11, 22, 99, 44]`.[^vllm]

A tree might match five tokens while an index that admits only full two-token blocks can reuse four. Also, a complete KV hit need not include the final scores for predicting a new token. Some engines recompute the last position or block to recover those scores. Check what the engine actually reports as reused.

## Track ownership separately

Turn the drawing around. Put requests on the left and physical blocks on the right. Draw an edge for each block a request uses. This is a **bipartite graph**: the edges join two different kinds of nodes. The ordered list of neighbors for a request is its block table. The number of incoming edges to a block is its live reference count in this example.

![A and B both point to P2 and P0. A alone points to P3 and B alone points to P1. After A finishes, only P3 has no remaining reader.](block-owners.svg)

*Remove A’s three edges. The shared blocks still have one reader each. Only P3 can be reassigned.*

You can store this graph using arrays and counters. The prefix index answers a different question: it can still find P3 while the block is idle, even after its last live edge disappears. Before writing new data there, remove the old index entry. A production server also has to wait for any outstanding GPU reads to finish.

## Use future work as a hint

Suppose a document assistant first extracts a common passage and then sends it to two reviewers. A final step compares their answers.

```text
                     reviewer A
                   ↗            ↘
read passage                        compare answers
                   ↘            ↗
                     reviewer B
```

Here an arrow means “must finish before.” This workflow is a directed acyclic graph because no arrow leads back to an earlier step. If the reviewers use the same prompt opening, the server might keep that prefix resident until both have started. If memory is tight, it might move an idle block for a later step to host memory.

KVFlow uses an agent step graph to estimate how soon an agent will run and to guide eviction and prefetching.[^flow] The estimate can be wrong if a branch never runs. It also says nothing about whether a cached prefix is valid. The comparison step may depend on both reviews, but concatenating their two KV caches would not reproduce the attention history of a combined prompt.

## Try it with four blocks

Here’s a small exercise you can run with ordinary Python. We model **block ownership and exact prefix lookup**, not attention or GPU timing. The pool starts with free blocks in the order `2, 0, 3, 1` to match the [block table](/courses/llm-inference/systems/kv-cache-management/#build-a-block-table). Each block holds two positions.

The dictionary keys contain entire token prefixes for readability. A real index avoids copying those increasingly long tuples. This example accepts whole blocks only, counts matched positions and reclaims idle blocks in release order. It does not claim to reproduce either engine’s eviction policy.

Before running the code, predict whether C can start while A and B are active. Which entry in `refs`, ordered P0 through P3, will reach zero first?

```python
from collections import deque

size = 2
idle = deque([2, 0, 3, 1])
refs = [0] * 4
index = {}
keys = [None] * 4
live = {}


def lookup(tokens, scope):
    blocks = []
    for end in range(size, len(tokens) + 1, size):
        key = (scope, tokens[:end])
        if key not in index:
            break
        blocks.append(index[key])
    return blocks


def start(name, tokens, scope="team"):
    assert name not in live and len(tokens) % size == 0
    blocks = lookup(tokens, scope)
    hits = len(blocks)
    needed = len(tokens) // size - hits
    available = len(idle) - sum(refs[b] == 0 for b in blocks)
    if needed > available:
        return None

    for b in blocks:
        if refs[b] == 0:
            idle.remove(b)
        refs[b] += 1
    for end in range((hits + 1) * size, len(tokens) + 1, size):
        b = idle.popleft()
        if keys[b] is not None:
            del index[keys[b]]
        keys[b] = (scope, tokens[:end])
        index[keys[b]] = b
        refs[b] = 1
        blocks.append(b)
    live[name] = blocks
    return hits * size


def finish(name):
    for b in reversed(live.pop(name)):
        refs[b] -= 1
        if refs[b] == 0:
            idle.append(b)


prompt = (11, 22, 33, 44)
a = prompt + (71, 72)
b = prompt + (81, 82)
c = prompt + (91, 92)
print("A matched", start("A", a))
print("B matched", start("B", b))
print(live, refs)
assert lookup(a, "team") == [2, 0, 3]
assert lookup((11, 22, 99, 44, 71, 72), "team") == [2]
assert lookup(a[:5], "team") == [2, 0]
assert lookup(a, "other") == []
assert start("C", c) is None
finish("A")
print("After A", refs)
print("C matched", start("C", c))
print(live, refs)
assert lookup(a, "team") == [2, 0]
finish("B")
finish("C")
assert refs == [0, 0, 0, 0] and len(set(idle)) == 4
```

Expected output:

```text
A matched 0
B matched 4
{'A': [2, 0, 3], 'B': [2, 0, 1]} [2, 1, 2, 1]
After A [1, 1, 1, 0]
C matched 4
{'B': [2, 0, 1], 'C': [2, 0, 3]} [2, 1, 2, 1]
```

**What happened?** C needed one private block, so the first attempt returned `None` without changing any counts. Once A finished, C reused the two shared blocks and replaced A’s old ending in P3. Looking up A now returns only the first four positions. Its old ending must no longer point at P3.

**Change one input.** Replace `c` with `(11, 22, 99, 44, 91, 92)`. After A finishes there is still just one idle block. C matches only two positions and needs two more blocks, so it still cannot start. If you try this variant, release B before retrying C and adjust the last assertions for the changed trace.

## Before sharing a real cache

Use a cache scope that binds the model revision, adapter, position and masking rules, token IDs and any additional inputs such as image features. A different chat template can change the IDs even when the displayed text looks identical. Changing model weights invalidates old state.

A service should enforce tenant boundaries before lookup. A faster response can reveal that a prefix was already present. A server-assigned cache salt can separate authorized groups in systems that support it, but cannot replace access control or a deletion policy.[^vllm]

For a real comparison, record the number of prompt positions actually reused, distinct live blocks, evictions and time to first token. Four matched positions in the toy trace do not tell you how many milliseconds a machine will save. The [next lesson](/courses/llm-inference/systems/batching-and-scheduling/) looks at the work competing for that time.

## Primary references

[^radix]: Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/html/2312.07104v2), section 5.1 and figure 3.
[^vllm]: vLLM, [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/), on block identity, cache isolation, reference counting and eviction.
[^flow]: [KVFlow](https://arxiv.org/html/2507.07400v1), sections 3.1 and 3.2 on workflow-aware eviction and prefetching.

**Previous:** [KV Cache Management](/courses/llm-inference/systems/kv-cache-management/) · **Next:** [Batching and Scheduling](/courses/llm-inference/systems/batching-and-scheduling/).
