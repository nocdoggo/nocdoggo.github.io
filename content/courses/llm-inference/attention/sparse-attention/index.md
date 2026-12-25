---
title: "When Can Attention Skip a Key?"
linkTitle: "Sparse Attention"
type: docs
weight: 23
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Compare windows, global tokens and learned selection. Measure the weight a sparse pattern leaves out and count the cost of finding keys."
---

Suppose a user writes “Please call me Jo” at the start of a conversation. Several thousand tokens later, the user asks, “What’s my name?” If the last layer can read only the previous 512 tokens and the current one, can it answer?

It can’t read the original name directly in that layer. Earlier layers might have passed the information forward. Whether that happened depends on the model and what came between the two messages.

## Count connections first

In **sparse attention**, each query reads a subset of keys. Start with a causal window of width `W` including the current token. Query `i` reads positions `max(0, i − W + 1)` through `i`. At width two, the six rows of a short prompt read 1, 2, 2, 2, 2 and 2 keys. Full causal attention would read 1 through 6.

![Four six-by-six patterns. Full causal attention uses 21 pairs. A width-two window uses 11. Keeping the first key or selecting a distant key adds four more pairs.](patterns.svg)

*Read each row from left to right, with the earliest key on the left. Brown squares add a distant connection. Both bottom patterns use 15 pairs but can retrieve different information.*

For `N ≥ W`, the first `W` rows form a triangle and the remaining rows have width `W`. That’s `NW − W(W − 1)/2` pairs per head. If every layer uses this window, information can travel back at most `L × (W − 1)` positions through `L` layers, assuming no other way to mix tokens. That’s a path length bound, not a guarantee the model remembers Jo.

[Mistral 7B v0.1](https://arxiv.org/abs/2310.06825) combines windows with [grouped queries](/courses/llm-inference/attention/sharing-keys/). They save different things. A window limits positions per head. Sharing limits the number of KV heads at each position.

### Fixed shortcuts and blocks

[Longformer](https://arxiv.org/abs/2004.05150) adds global positions to local windows. In a bidirectional encoder, a global token can gather information from the document and other tokens can read it in the next layer. In a causal decoder, keeping the first key visible lets later queries read that position. It can’t summarize future tokens that weren’t there when it was computed.

A **block-sparse** kernel chooses whole rectangles of the score matrix. One block may contain a useful key and many weak ones. The extra arithmetic can be worth it if a GPU reads contiguous memory and skips entire empty blocks. A diagonal block still needs its internal causal mask. Applying a sparse mask after evaluating a dense score matrix saves no dot products.

## How much did we throw away?

Take the [four scores](/courses/llm-inference/attention/) `[1, 2, 4, 3]` and values `[2, 4, 8, 6]`. Keep the last two positions. Their scores are 4 and 3, so their new weights are `1 / (1 + exp(−1))` and the remainder. The result is `0.731059 × 8 + 0.268941 × 6`, about **7.462117** with unrounded weights.

| Kept positions | Full weight omitted | Output after renormalizing |
| --- | ---: | ---: |
| 0, 1, 2, 3 | 0% | 6.985305 |
| 2, 3 | 11.92% | 7.462117 |
| 0, 2, 3 | 8.71% | 7.270293 |
| 0, 1, 3 | 64.39% | 5.150421 |

The last row keeps more keys than the window but loses the strongest match. Here’s a small way to reproduce the table. We deliberately compute all the scores so we can inspect the ones the window would miss.

```python
from math import exp, isclose

scores = [1, 2, 4, 3]
values = [2, 4, 8, 6]
w = [exp(s - max(scores)) for s in scores]

def inspect_row(keep):
    mass = sum(w[i] for i in keep)
    out = sum(w[i] * values[i] for i in keep) / mass
    return 1 - mass / sum(w), out

for keep in ([0, 1, 2, 3], [2, 3], [0, 2, 3], [0, 1, 3]):
    lost, out = inspect_row(keep)
    print(keep, f'{lost:.2%}', f'{out:.6f}')

lost, local = inspect_row([2, 3])
_, missing = inspect_row([0, 1])
_, full = inspect_row(range(4))
assert isclose(full, (1 - lost) * local + lost * missing)
```

The assertion gives us a diagnostic. If the omitted probability is \(r\), the dense answer is a mixture of the two separate averages:

\[
o_{full} = (1-r)o_{kept} + r o_{missing}.
\]

The error is therefore \(r(o_{missing}-o_{kept})\) when subtracting the sparse output from the dense one. Dropping mass matters more when the missing values point somewhere different. If all values are identical, even a terrible selector gets the output right. Don’t test it on that case alone.

This identity assumes unchanged scores and values on a nonempty retained set. It doesn’t describe what happens after retraining or adding a learned compression branch.

## Who chooses the distant keys?

A window is cheap to locate. Searching for “Jo” is harder. If you compute every full score to find the best 128, you’ve already paid for every query and key dot product. The following designs move some of the search to a cheaper representation.

| Design | What work belongs in the timing? |
| --- | --- |
| [Native Sparse Attention](https://arxiv.org/html/2502.11089v1) (2025) | Compress blocks, select detailed blocks and read a local window. Learned gates mix the three results. Time all three paths. |
| [DeepSeek Sparse Attention](https://arxiv.org/html/2512.02556v1) (2025) | A smaller indexer scores earlier tokens. Count that scan, the choice of top candidates and the gather before the main attention call. |
| [LongCat Recall Sparse Attention](https://arxiv.org/html/2611.27233v1) (November 2026 preprint) | Group keys within time buckets, score group centers to choose pages and refine the candidates. Include index updates and the mapping back to token positions. |

The DeepSeek indexer can still compare every query with its history. With fixed selection budget `k`, the expensive attention stage may take work proportional to `N × k` while a cheaper search stage still grows quadratically during prompt processing. Also, a key skipped **now** may be needed by the next query. Selection alone doesn’t let you evict it.

An index page here groups candidates for retrieval. A [KV cache block](/courses/llm-inference/systems/kv-cache-management/) groups storage for allocation. Reordering storage is safe if you preserve the mapping. Changing the candidates usually changes the answer.

### Compress before selecting

The [DeepSeek-V4 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) describes a hybrid of two kinds of attention. The [technical report](https://arxiv.org/html/2606.19348v1) explains why both keep a local window.

* **Compressed Sparse Attention (CSA)** combines groups of tokens into fewer KV entries, then ranks the compressed entries. Choosing one entry now means reading a summary rather than an individual token.
* **Heavily Compressed Attention (HCA)** represents much longer stretches with a single entry. The history it reads has fewer positions to start with.

Imagine compressing tokens 8 through 11 into one entry. Can query 9 read it? No. Even if the mask hides raw keys 10 and 11, their information could reach the query through the summary. Both designs use earlier compressed blocks and keep recent uncompressed tokens available in a sliding window.

This gives us a sharper test than checking the final mask. Change tokens 10 and 11, rebuild the compressed cache and the index, and check that query 9 hasn’t changed. If you reuse the old summaries, the test misses exactly the error you’re looking for.

## A bias, a gate or a hard cutoff?

You can encourage locality by reducing a distant key’s score, as [ALiBi](/courses/llm-inference/attention/masks-and-positions/#alibi-adds-a-cost-for-distance) does. The key can still win. A hard cutoff removes it from the denominator entirely. A [gate after attention](https://arxiv.org/abs/2505.06708) changes how much of the result reaches the next layer, after the work of reading the keys.

In [our work on N-gram Transformers](/publications/ngram-context-control/), we used local context to estimate how certain the model was at each position. The estimate influenced the attention span, distance penalty and output gate, among other choices. One helpful experiment was to restrict the available context and check which predictions suffered. An improvement in perplexity on that model doesn’t tell us how many blocks a serving kernel can skip.

For a new selector, first compare its chosen indices with a slow implementation of the same rule. Force a tie, a partial block and a query near a document boundary. Mask future positions **before** selection so they can’t displace valid keys. Check that overlapping windows and retrieved blocks don’t accidentally count a key twice in one softmax. Then measure quality with the clue near the start, middle and end.

If we want to avoid searching the history at all, what could we save in its place? Next, [turn the history into a running state](/courses/llm-inference/attention/linear-attention/).
