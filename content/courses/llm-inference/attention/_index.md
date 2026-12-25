---
title: "How to Compare Attention Designs"
linkTitle: "Attention Design"
type: docs
weight: 20
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
sidebar:
  open: true
summary: "Follow one query through different attention layers. Decide what should stay the same, then test the outputs and time the work."
---

Two programs read the same four values. One returns 6.985305. The other returns 7.462117. Would you file a bug?

I’d first ask which keys the second program was supposed to read. If it reads just the last two, I’d expect 7.462117. If it reads all four in two batches, something went wrong.

If you’re new to attention, start with [why a translator might keep more than one vector](/courses/llm-inference/getting-started/attention/#why-keep-more-than-one-vector). That chapter introduces the query, key and value. Here we’ll change one part of the calculation at a time and see what breaks. You can do the arithmetic on paper. The code runs locally with Python and, for the tensor examples, PyTorch. No model download is needed.

## Keep one row handy

The query is `[√2, 0]`. The keys are `[1, 0]`, `[2, 0]`, `[4, 0]` and `[3, 0]`. Divide each dot product by √2. That gives scores `[1, 2, 4, 3]` for values `[2, 4, 8, 6]`. Number the positions from 0 to 3. Think of this as the last row of a four-token prompt.

| What the head does | Output | What to check |
| --- | ---: | --- |
| Reads all four with softmax | 6.985305 | [Ordinary weighted average](/courses/llm-inference/getting-started/attention/#scaled-dot-product-attention) |
| Reads two tiles of two | 6.985305 | [Same denominator across both tiles](/courses/llm-inference/systems/flashattention/#3-why-averaging-two-tiles-fails) |
| Reads only the last two | 7.462117 | [Normalize over the window](/courses/llm-inference/attention/sparse-attention/) |
| Uses the positive scores themselves as weights, then normalizes | 6.000000 | [A different similarity rule](/courses/llm-inference/attention/linear-attention/) |

None of these numbers measures how well a model writes. They let us check a small piece of code before we trust it with a whole prompt.

## Follow the query

1. [Masks and positions](/courses/llm-inference/attention/masks-and-positions/). Process two tokens after a cached prefix. See why the wrong triangle can pass a test on square inputs.
2. [Shared and latent keys](/courses/llm-inference/attention/sharing-keys/). Give four queries fewer sets of keys and values, then work out what stays in memory.
3. [Sparse attention](/courses/llm-inference/attention/sparse-attention/). Narrow the window, add a distant key and count the work it takes to find that key.
4. [Linear and recurrent attention](/courses/llm-inference/attention/linear-attention/). Replace the growing list of keys with a running sum. Find a pair of histories the sum can’t distinguish.
5. [Testing attention](/courses/llm-inference/attention/correctness/). Compare outputs and gradients against a reference. Try to make a future token change a past answer.
6. [Measuring efficiency](/courses/llm-inference/attention/efficiency/). Separate the cost of reading a prompt from the cost of generating one more token. Choose a design for a memory limit, then time it.

## Where the lesson changes scale

If you have a trained checkpoint and need the same predictions, look first at [tiled execution](/courses/llm-inference/systems/flashattention/) and [cache allocation](/courses/llm-inference/systems/kv-cache-management/). A different head layout or a shorter window can change the predictions. That calls for [task evaluation](/courses/llm-inference/attention/correctness/#quality) as well as a code check.

Once the layer works, follow its keys and values into [a server handling several conversations](/courses/llm-inference/systems/). The server can reuse a prefix, move blocks of memory and choose which request runs next. None of that shows up in the four numbers above.
