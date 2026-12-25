---
title: "Chapter 2: Transformer Models"
linkTitle: "Transformer Models"
type: docs
summary: "Compare how BERT fills a gap, GPT continues a sentence and an encoder and decoder translate it."
weight: 2
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

BERT can read both sides of a missing word. GPT generates a continuation using only what it has seen so far. Both use the Transformer architecture.

![An Introduction to the Transformer Model, illustrated with a glowing brain and network connections](transformer-cover.png)

*An Introduction to the Transformer Model. [Source](https://www.cs.umb.edu/~doggo/images/transformer-cover.png).*

The difference comes down to which positions each token can attend to and what the model learns to predict.

---

## Origin and Development

In 2017, [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762) introduced the Transformer for sequence modeling and demonstrated it on machine translation. A different line of work asked how much labeled data a new task requires. [“Universal Language Model Fine-tuning for Text Classification”](https://arxiv.org/abs/1801.06146) adapted a pretrained LSTM to text classification.

Two influential models from 2018 combined pretraining with different parts of the Transformer:

- **[GPT](https://openai.com/blog/language-unsupervised/)** (the Generative Pretrained Transformer).
- **[BERT](https://arxiv.org/abs/1810.04805)** (Bidirectional Encoder Representations from Transformers).

Both models can reuse what they learned from unlabeled text. A new task no longer has to start with randomly initialized weights.

This timeline puts GPT and BERT alongside some of the models that followed.

![Transformer models timeline](transformers-chrono.svg)

*Transformer models timeline. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers_chrono.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/transformers_chrono.svg).*

A useful way to compare the models is to look at which parts of the original Transformer they use:

- **Encoder-only models** such as BERT build a representation of the input.
- **Decoder-only models** such as GPT, which generate tokens autoregressively.
- **Encoder-decoder models** such as BART and T5 read one sequence and generate another.

---

## How does a Transformer learn from text? {#what-is-transformer}

### Language Models

A sentence can supply its own training examples. Cover up one word, or stop reading halfway through, and you already know what the model should predict.

> In **self-supervised learning**, the training target comes from the input itself.

The difference between two common objectives is what the model gets to see:

- In **causal language modeling**, the model predicts the next token from the tokens so far.

  ![Causal language modeling](causal-modeling.svg)

  *Causal language modeling. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/causal_modeling.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/causal_modeling.svg).*

- In **masked language modeling**, the model uses the surrounding text to predict a hidden token.

  ![Masked language modeling](masked-modeling.svg)

  *Masked language modeling. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/masked_modeling.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/masked_modeling.svg).*

Predicting a hidden word is useful practice, but it doesn’t directly teach a model to classify a review or answer a question.

> A causal model predicts the next token from earlier tokens. A masked model can use context on both sides of a hidden token. The latter resembles the context prediction task in Word2Vec’s CBOW, though the architectures and objectives differ.

To teach that task, we can start with the pretrained weights and fine-tune them on labeled examples.

### Large Models and Carbon Emissions

Many Transformer models grew in parameter count and training data over the period shown below. Others, such as DistilBERT, were designed to be smaller.

![NLP model parameter counts from 2018 to 2020, contrasting compact DistilBERT with models up to 17-billion-parameter Turing-NLG](nlp_models_size.png)

*NLP model size trends. [Source](https://www.cs.umb.edu/~doggo/images/nlp_models_size.png).*

Training consumes electricity. The emissions depend on the hardware, the length of the run and how the electricity is generated. The estimates below are for specific training runs.

![Carbon footprint of different models](carbon-footprint.svg)

*Carbon footprint of different models. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/carbon_footprint.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/carbon_footprint.svg).*

Sharing trained weights lets other teams adapt a model without repeating the original training run.

> **Distillation** trains a smaller model to match some of a larger model’s behavior. Whether the smaller model is good enough depends on what you need it to do.

---

### Transfer Learning

In the example below, pretraining starts with random weights and a large collection of text.

![Pre-training process](pretraining.svg)

*Pre-training process. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/pretraining.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/pretraining.svg).*

**Transfer learning** starts from a model that has already learned something useful. In fine-tuning, you update its weights with examples of the new task.

What can you reuse?

- Pretraining exposes the model to patterns it can reuse on a new task.
- Fine-tuning can require fewer labeled examples than training from scratch.
- The time and compute saved depend on how closely the new task matches what the model learned during pretraining.

For example, you could adapt an English language model to scientific writing using papers from arXiv. To check whether the extra training helped, compare the two models on papers you left out.

![Fine-tuning process](finetuning.svg)

*Fine-tuning process. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/finetuning.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/finetuning.svg).*

Before you choose a checkpoint, try it on a few examples from your task. How well does it handle the vocabulary and the kind of answer you need?

## Transformer Structure

The standard Transformer model consists of two main modules:

- **Encoder (left):** Reads the input and produces a representation for each position.
- **Decoder (right):** Uses the encoder output and the tokens generated so far to predict the next token.

![Transformer blocks](transformers-blocks.svg)

*Transformer blocks. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers_blocks.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/transformers_blocks.svg).*

These two modules can be used independently according to task requirements:

- **Encoder-only models:** Often used to classify sentences or identify named entities.
- **Decoder-only models:** Commonly used to generate text.
- **Encoder-decoder models:** Often used to translate or summarize input text.

---

### Attention Layers

An **attention layer** assigns weights to the positions a token can use. The weights depend on the input, as described in [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762).

Take “You like this course.” To translate “like” into French, the verb form depends on whether “you” means *tu* or *vous*. To translate “this,” the model needs the gender of the noun that follows. Here, *cours* is masculine, so the phrase is *ce cours*.

The relevant clue may be a neighbor or a word much further away.

> Recall “apple” from the previous chapter. A static Word2Vec lookup gives the same vector in each sentence. Attention can change its representation using the other words.

### Original Structure

In the original translation model, the encoder reads the source sentence. The decoder uses that representation and the translation so far to predict the next token.

After three target tokens, for example, the decoder can use all three to predict the fourth.

> During training we already know the translation, so we can process many positions at once. The targets are shifted by one position, and a causal mask keeps each prediction from seeing the answer or any later token.

The encoder is on the left and the decoder is on the right.

![Original Transformer architecture](transformers.svg)

*Original Transformer architecture. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers.svg) · [original article figure](https://www.cs.umb.edu/~doggo/images/transformers.svg).*

The decoder first uses masked self-attention over the target tokens. Cross-attention then lets it draw on the entire source sentence. This matters when a word near the end of the source determines a word near the start of the translation.

> A padding mask serves a different purpose. It keeps the model from using filler positions added to make sequences the same length.

## Transformer Family

The three architectures differ in what the model reads and what it predicts.

![Transformer family tree groups BERT variants as encoders, GPT variants as decoders, and T5 and BART as encoder-decoder models](main_transformer_architectures.png)

*Main Transformer architectures. [Source](https://www.cs.umb.edu/~doggo/images/main_transformer_architectures.png).*

## Summary

For a classification task, try an encoder first. For a continuation, a causal decoder is a natural starting point. When you have a separate source and target, an encoder-decoder model can read the full source before it writes.

[Hugging Face](https://huggingface.co/) maintains the [Transformers library](https://huggingface.co/docs/transformers/index). You can find checkpoints for these architectures on the [Hugging Face Hub](https://huggingface.co/models).

The [attention chapter](/courses/llm-inference/getting-started/attention/) works through the calculation inside each block.

## References

[[1]](https://huggingface.co/course/chapter1/1) HuggingFace Online Tutorial\
 [[2]](https://transformersbook.com/) Lewis Tunstall et al. "Natural Language Processing with Transformers"

---

*Source and credits: [Original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/transformer-models.html). The eight SVG diagrams retain Hugging Face LLM Course attribution under [Apache 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt), also the [tutorial's license](/courses/llm-inference/getting-started/#license). Other figures are credited to their original sources. Third-party rights remain with their owners.*
