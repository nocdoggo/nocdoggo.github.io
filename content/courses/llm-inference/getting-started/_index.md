---
title: "Model Foundations"
type: docs
weight: 10
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
sidebar:
  open: true
---

Take the sentence “The dog is asleep.” A tokenizer turns it into a sequence of IDs. How does a model get from those numbers to a prediction about the next word?

These five chapters follow that calculation. If you prefer to start without equations or code, try [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/).

## About Transformers

A **Transformer** is a neural network architecture. **Transformers** is also the name of the Hugging Face library we use to load models and tokenizers. The examples focus on text. Basic Python will help with the code, but you can follow the diagrams without knowing PyTorch.

### License

The original tutorial uses the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). The credits beside each figure explain where it came from. The tutorial license does not transfer rights to third-party images.

## Five chapters {#five-stage-learning-path}

1. [Natural language processing](/courses/llm-inference/getting-started/what-is-nlp/) looks at how models use nearby words to interpret a sentence.
2. [Transformer models](/courses/llm-inference/getting-started/transformer-models/) compares encoders and decoders.
3. [Attention](/courses/llm-inference/getting-started/attention/) works through the calculation for one head and combines several heads in PyTorch.
4. [Tokens and embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/) follows an ID into a vector and shows how position matters.
5. [Models and tokenizers](/courses/llm-inference/getting-started/models-and-tokenizers/) shows how to load a checkpoint and prepare the input it expects.

## Follow one sentence {#key-takeaways-from-each-step}

### Which tokens represent the sentence? {#tokens-speak-the-models-language}

A tokenizer might put the space before “dog” in the same token as the word. Another might treat that space separately. A token count only makes sense if you know which tokenizer produced it.

### What does prefill save? {#prefill-prime-the-memory}

During prefill, each attention layer computes a key and a value for every prompt position in each KV head. If the model continues our sentence, it can reuse those vectors. The [KV cache tutorial](/courses/llm-inference/systems/prefill-and-kv-cache/) shows exactly when the next token joins them.

### What changes when the sentence grows? {#attention-keep-the-conversation-coherent}

Suppose the next word is “It.” The new position can draw on “dog.” In a causal model, the earlier position for “dog” cannot look forward at “It.” That asymmetry is what makes the cache useful.

## Check your understanding {#checklist-before-moving-on}

Can you explain why two models might count the same sentence differently? Which vectors can the model keep when you add a word? Which calculation has to run again?

Next, [compare attention designs](/courses/llm-inference/attention/). Try giving “It” access only to its nearest neighbor. Can the last layer still read “dog” directly?

For practical decisions, see the [overview](/courses/llm-inference/overview/), [Latency Tuning](/courses/llm-inference/overview/latency/) and [Cost Management](/courses/llm-inference/overview/cost/).

*Adapted from my [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started.html). See the [figure credits](#license).*
