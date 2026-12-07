---
title: "Chapter 2: Transformer Models"
linkTitle: "Transformer Models"
type: docs
weight: 2
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Original source: <https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/transformer-models.html>.

[An Introduction to the Transformer Model — source figure](https://www.cs.umb.edu/~doggo/images/transformer-cover.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/transformer-models.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

As mentioned in the previous chapter, since the tremendous success of BERT and GPT models, the Transformer architecture has replaced recurrent neural networks (RNN) and convolutional neural networks (CNN), becoming the standard configuration for current NLP models.

This chapter will briefly introduce the definition and development of Transformer models, hoping it can serve as a map for exploring Transformers.

---

## Origin and Development

In 2017, Google proposed the Transformer architecture in ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) for sequence labeling, surpassing the previous best recurrent neural network models on translation tasks. At the same time, Fast AI proposed a transfer learning method called ULMFiT in ["Universal Language Model Fine-tuning for Text Classification"](https://arxiv.org/abs/1801.06146), which transferred LSTM models pre-trained on large-scale data for text classification, achieving the best performance with very little labeled data.

These groundbreaking works led to the emergence of two famous Transformer models:

- **[GPT](https://openai.com/blog/language-unsupervised/)** (the Generative Pretrained Transformer);
- **[BERT](https://arxiv.org/abs/1810.04805)** (Bidirectional Encoder Representations from Transformers).

By combining the Transformer architecture with unsupervised learning, we no longer need to train models from scratch for each task, and achieve far superior performance compared to previous best benchmarks on almost all NLP tasks.

After GPT and BERT were proposed, more and more Transformer-based models appeared in the NLP field, including notable ones shown in this timeline:

![Transformer models timeline](transformers-chrono.svg)

*Transformer models timeline. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers_chrono.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/transformers_chrono.svg).*

Although new Transformer models continue to emerge, trained with different pre-training objectives on different datasets, they can still be roughly categorized into three types based on model architecture:

- **Pure Encoder models** (e.g., BERT), also known as auto-encoding Transformer models;
- **Pure Decoder models** (e.g., GPT), also known as auto-regressive Transformer models;
- **Encoder-Decoder models** (e.g., BART, T5), also known as Seq2Seq (sequence-to-sequence) Transformer models.

This chapter will provide more detailed introductions to these three model frameworks below.

---

## What is Transformer

### Language Models

Transformer models are essentially pre-trained language models, mostly trained using self-supervised learning on large amounts of raw text, meaning that training these Transformer models requires no manual data annotation.

> Self-supervised learning is a training method where the training objective can be automatically computed from the model's input.

For example, the following two common pre-training tasks:

- Predicting the next word based on the first n words in a sentence. Since the output depends on past and current inputs, this task is called **causal language modeling**.

  ![Causal language modeling](causal-modeling.svg)

  *Causal language modeling. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/causal_modeling.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/causal_modeling.svg).*

- Predicting masked words in a sentence based on context (surrounding words). This task is called **masked language modeling**.

  ![Masked language modeling](masked-modeling.svg)

  *Masked language modeling. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/masked_modeling.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/masked_modeling.svg).*

Although these language models can develop a statistical understanding of the trained language, such as predicting masked words based on context, their direct performance on specific tasks is often not good.

> Recall that "causal language modeling" is the statistical language model mentioned in the previous chapter, using only preceding words to predict the current word, first applied by NNLM; while "masked language modeling" is actually the CBOW proposed by the Word2Vec model.

Therefore, we usually employ transfer learning methods, using task-specific labeled data to fine-tune pre-trained model parameters in a supervised manner to achieve better performance.

### Large Models and Carbon Emissions

Except for a few models like DistilBERT, most Transformer models continuously increase model size (parameter count) and pre-training data to achieve better performance. The following figure shows the trend of model size changes in recent years:

[NLP model size trends — source figure](https://www.cs.umb.edu/~doggo/images/nlp_models_size.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/transformer-models.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

However, training a pre-trained language model from scratch, especially large models, requires massive amounts of data, not only with very high time and computational costs but also significant environmental impact:

![Carbon footprint of different models](carbon-footprint.svg)

*Carbon footprint of different models. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/carbon_footprint.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/carbon_footprint.svg).*

Imagine if every researcher or company wanting to use language models had to train from scratch based on massive data, it would consume enormous and unnecessary global costs. Therefore, sharing language models is very important. Building models on pre-trained model weights can significantly reduce computational costs and carbon emissions.

> There are now some works dedicated to significantly reducing parameter count while maintaining model performance as much as possible, achieving "small model" effects comparable to "large models" (e.g., model distillation).

---

### Transfer Learning

As mentioned earlier, pre-training is a way of training models from scratch: all model weights are randomly initialized, and training begins without any prior knowledge:

![Pre-training process](pretraining.svg)

*Pre-training process. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/pretraining.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/pretraining.svg).*

This process not only requires massive training data but also has very high time and economic costs.

Therefore, in most cases, we don't train models from scratch, but apply pre-trained model weights from others to our own models through transfer learning, using our task-specific data to "re-train" the model, fine-tuning parameters to make the model suitable for new tasks.

The benefits of this transfer learning approach are:

- During pre-training, the model may have already seen datasets similar to our task. Fine-tuning can activate the knowledge the model gained during pre-training, applying statistical understanding capabilities based on massive data to our task;
- Since the model has already been pre-trained on large amounts of data, fine-tuning requires only a small amount of data to achieve good performance;
- In other words, the time and computational costs required to achieve excellent performance on our own tasks can be very small.

For example, we can choose a model pre-trained on large-scale English corpora and fine-tune it using arXiv data to generate a model for the academic/research domain. This fine-tuning process requires very little data: we essentially "transfer" the knowledge already acquired by the pre-trained model to a new domain, hence called **transfer learning**.

![Fine-tuning process](finetuning.svg)

*Fine-tuning process. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/finetuning.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/finetuning.svg).*

Compared to training from scratch, fine-tuning requires much lower time, data, economic, and environmental costs. Fine-tuning has fewer constraints compared to full pre-training, making iterative attempts at different fine-tuning schemes faster and easier. Practice shows that even for custom tasks, unless you have large amounts of data, fine-tuning based on pre-trained models is a better choice than training a specialized model.

**In most cases, we should try to find a pre-trained model as close as possible to our task and then fine-tune it**, which is the so-called "standing on the shoulders of giants."

## Transformer Structure

The standard Transformer model consists of two main modules:

- **Encoder (left):** Responsible for understanding input text, constructing corresponding semantic representations (semantic features) for each input;
- **Decoder (right):** Responsible for generating output, using the Encoder's semantic representations combined with other inputs to generate target sequences.

![Transformer blocks](transformers-blocks.svg)

*Transformer blocks. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers_blocks.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/transformers_blocks.svg).*

These two modules can be used independently according to task requirements:

- **Pure Encoder models:** Suitable for tasks that only need to understand input semantics, such as sentence classification and named entity recognition;
- **Pure Decoder models:** Suitable for generative tasks, such as text generation;
- **Encoder-Decoder models** or **Seq2Seq models:** Suitable for generative tasks based on input, such as translation and summarization.

This chapter will specifically introduce each framework later.

---

### Attention Layers

The hallmark of Transformer models is the adoption of **attention layers**. As mentioned earlier, the paper proposing the Transformer architecture is called ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762). As the name suggests, the role of attention layers is to let the model focus attention only on certain words when processing text.

For example, when translating the English "You like this course" into French, since the conjugation of "like" in French varies with the subject, it's necessary to pay attention to the adjacent word "You". Similarly, when translating "this", attention to "course" is needed because the French translation of "this" changes according to the gender of the related noun. For complex sentences, correctly translating a word may even require attention to words very far from it.

The same concept applies to other NLP tasks: although words have inherent semantics, they are greatly influenced by context. The same word appearing in different contexts may have completely different meanings (e.g., "apple" in "I bought an apple" vs. "I bought an Apple phone").

> We discussed the polysemy problem in the previous chapter, which static models like Word2Vec cannot solve.

### Original Structure

The Transformer model was originally designed for translation tasks. During training, the Encoder receives sentences in the source language as input, while the Decoder receives translations in the target language as input. In the Encoder, since translating a word depends on context, attention layers can access all words in the sentence. The Decoder decodes sequentially, and when generating each word, attention layers can only access previously generated words.

For example, suppose the translation model has currently predicted three words. We feed these three words as input to the Decoder, which then combines all the Encoder's source language inputs to predict the fourth word.

> In actual training, for speed, the entire target sequence is fed to the Decoder, then attention layers use masks to hide future words to prevent information leakage. For example, when predicting the third word, we should only access the first two generated words. If the Decoder could access the third (or later) words in the sequence, it would be cheating.

The original Transformer model structure is shown below, with Encoder on the left and Decoder on the right:

![Original Transformer architecture](transformers.svg)

*Original Transformer architecture. Source: [Hugging Face LLM Course](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/en/chapter1/transformers.svg), [Apache License 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt); [original article figure](https://www.cs.umb.edu/~doggo/images/transformers.svg).*

The first attention layer in the Decoder focuses on all past inputs of the Decoder, while the second attention layer uses the Encoder's output, allowing the Decoder to predict the current word based on the entire input sentence. This is very useful for translation tasks because word order may not be consistent across different languages (cannot translate word by word), so words appearing later in the source language sentence may be very important for predicting words earlier in the target language sentence.

> In Encoder/Decoder attention layers, we also use Attention Masks to hide certain words to prevent the model from focusing on them, such as padding characters added to sequences to process data of the same length.

## Transformer Family

Although new Transformer models continue to emerge, they can still be categorized into the following three architectures:

[Main Transformer architectures — source figure](https://www.cs.umb.edu/~doggo/images/main_transformer_architectures.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/transformer-models.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

The chapter will cover these three model frameworks in detail, but due to length constraints, please refer to the full tutorial for comprehensive coverage of Encoder, Decoder, and Encoder-Decoder architectures with their respective model examples.

## Summary

Through this chapter, you should now have a general understanding of the definition and development of Transformer models. You can now explore Transformer models of interest in greater depth according to your needs.

Fortunately, [Hugging Face](https://huggingface.co/) has written a specialized [Transformers library](https://huggingface.co/docs/transformers/index) for using Transformer models. All the Transformer models introduced in this chapter can be found and loaded for use in the [Hugging Face Hub](https://huggingface.co/models).

Don't worry—in later chapters, I will guide you step by step to write and train your own Transformer models to complete tasks.

## References

[[1]](https://huggingface.co/course/chapter1/1) HuggingFace Online Tutorial\
 [[2]](https://transformersbook.com/) Lewis Tunstall et al. "Natural Language Processing with Transformers"

---

*Migration and license: Reformatted from the original HTML article into Markdown, with local course links and figure-source notices. Shared navigation and decorative placeholders are omitted. The [Getting Started introduction](/courses/llm-inference/getting-started/#license) states that this tutorial is open sourced under the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). This does not grant rights to third-party figures; individual figure notices apply.*
