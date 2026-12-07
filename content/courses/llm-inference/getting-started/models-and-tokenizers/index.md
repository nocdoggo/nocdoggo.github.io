---
title: "Chapter 5: Models and Tokenizers"
linkTitle: "Models and Tokenizers"
type: docs
weight: 5
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Original source: <https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/models-and-tokenizers.html>.

[Transformer models and task heads — source figure](https://www.cs.umb.edu/~doggo/images/transformer_and_head.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/models-and-tokenizers.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

This chapter introduces two important components in the Transformers library: **models** and **tokenizers**.

---

## 5.1 Models

In addition to using `AutoModel` to automatically load models based on checkpoints as we did before, we can also directly use the corresponding `Model` class for specific models. For example, BERT corresponds to `BertModel`:

```python
from transformers import BertModel

model = BertModel.from_pretrained("bert-base-cased")
```

**Note: In most cases, we should use `AutoModel` to load models.** This way, if we want to use another model (such as switching from BERT to RoBERTa), we only need to modify the checkpoint, and other code can remain unchanged.

### Loading Models

All models stored on the HuggingFace [Model Hub](https://huggingface.co/models) can be loaded through `Model.from_pretrained()`. The parameter can be a checkpoint name as shown above, or a local path (pre-downloaded model directory), for example:

```python
from transformers import BertModel

model = BertModel.from_pretrained("./models/bert/")
```

`Model.from_pretrained()` automatically caches downloaded model weights, defaulting to save them at *~/.cache/huggingface/transformers*. We can also customize the cache directory through the HF\_HOME environment variable.

> **Tip:** Since checkpoint name loading requires network connection, in most cases we use the local path method to load models.
>
>
>
> Some models' Hub pages contain many files, but we typically only need to download the model's corresponding *config.json* and *pytorch\_model.bin*, as well as the tokenizer's corresponding *tokenizer.json*, *tokenizer\_config.json*, and *vocab.txt*.

### Saving Models

Saving models is accomplished by calling the `Model.save_pretrained()` function. For example, to save a loaded BERT model:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("bert-base-cased")
model.save_pretrained("./models/bert-base-cased/")
```

This creates two files in the save path:

- *config.json*: Model configuration file that stores model structure parameters, such as the number of Transformer layers, feature space dimensions, etc.
- *pytorch\_model.bin*: Also called the state dictionary, stores the model's weights.

Simply put, the configuration file records the model's **structure**, while the model weights record the model's **parameters**. Both files are indispensable. Models we save ourselves can also be loaded through `Model.from_pretrained()` by passing the path to the save directory.

---

## 5.2 Tokenizers

Since neural network models cannot directly process text, we need to first convert text to numbers. This process is called **encoding**, which includes two steps:

1. Use a tokenizer to split text into tokens by words, subwords, or characters;
2. Map all tokens to their corresponding token IDs.

### Tokenization Strategies

Based on different granularities of segmentation, tokenization strategies can be divided into the following types:

#### Word-based Tokenization

[Word-based tokenization illustration — source figure](https://www.cs.umb.edu/~doggo/images/full_nlp_pipeline.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/models-and-tokenizers.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

For example, directly using Python's `split()` function to tokenize by spaces:

```python
tokenized_text = "Jim Henson was a puppeteer".split()
print(tokenized_text)
```

```text
['Jim', 'Henson', 'was', 'a', 'puppeteer']
```

The problem with this strategy is that it treats all independent segments that appear in the text as different tokens, resulting in a huge vocabulary. In reality, many words are related, such as "dog" and "dogs", "run" and "running". If we assign them different IDs, we cannot represent this correlation.

> **Note:** A vocabulary is a mapping dictionary that maps tokens to corresponding IDs (starting from 0). Neural network models distinguish each token through these token IDs.

When encountering words not in the vocabulary, the tokenizer uses a special `[UNK]` token to indicate that it is unknown. Obviously, if the tokenization results contain many `[UNK]` tokens, it means a lot of text information is lost. Therefore, a good tokenization strategy should minimize the occurrence of unknown tokens.

#### Character-based Tokenization

This strategy splits text into characters rather than words, producing a very small vocabulary with few out-of-vocabulary tokens.

However, intuitively, characters themselves don't carry much meaning, so splitting text into characters makes it less interpretable. This is also language-dependent; for example, Chinese characters contain more information than Latin characters, so the impact is relatively smaller. Additionally, this method produces many tokens - a word composed of 10 characters would output 10 tokens, when they actually represent just one word.

Therefore, a widely adopted approach now combines both word-based and character-based tokenization: **subword tokenization**.

#### Subword Tokenization

Subword tokenization strategies are based on the principle that frequently used words should not be split into smaller subwords, while rare words should be decomposed into meaningful subwords.

For example, "annoyingly" might be considered a rare word and could be decomposed into "annoying" and "ly". Both "annoying" and "ly" appear more frequently as standalone subwords while providing semantic meaning.

Here's an example showing how subword tokenization handles "Let's do tokenization!":

```text
['Let', "'", 's', 'do', 'token', 'ization', '!']
```

We can see that the semantically meaningful word "tokenization" is split into two tokens: "token" and "ization", while preserving the meaning of the original word. This approach allows us to have relatively good coverage with small vocabularies, while rarely encountering unknown tokens.

---

## 5.3 Processing Multiple Text Segments

Many NLP tasks require processing pairs or multiple sequences of text. For example:

- **Text Classification:** Is this review positive or negative?
- **Natural Language Inference:** Does hypothesis follow logically from premise?
- **Question Answering:** Does this context contain the answer to the question?

For such tasks, we need to process multiple text segments simultaneously. This is handled by separating different segments with special tokens.

### Sequence Pair Processing

When processing a pair of sequences, the tokenizer automatically adds special tokens to separate them:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

sequence_a = "This is the first sentence."
sequence_b = "This is the second sentence."

encoded = tokenizer(sequence_a, sequence_b)
print(tokenizer.decode(encoded['input_ids']))
```

Output:

```text
[CLS] This is the first sentence. [SEP] This is the second sentence. [SEP]
```

The tokenizer automatically:

- Adds `[CLS]` at the beginning
- Adds `[SEP]` between the two sequences
- Adds `[SEP]` at the end

---

## 5.4 Adding Tokens

Sometimes we need to add new tokens to a pre-trained model's vocabulary. This is useful when:

- Working with domain-specific text that contains special terminology
- Adding special tokens for new tasks
- Handling new entities or concepts not in the original vocabulary

### Adding Special Tokens

We can add special tokens to the tokenizer's vocabulary:

```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
model = AutoModel.from_pretrained("bert-base-cased")

# Add new special tokens
special_tokens = ["<SPECIAL>", "<DOMAIN>"]
tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

# Resize model's token embeddings
model.resize_token_embeddings(len(tokenizer))
```

After adding new tokens, it's important to resize the model's token embeddings to accommodate the new vocabulary size.

---

## 5.5 Token Embedding Initialization

When we add new tokens to a pre-trained model, these tokens don't have pre-trained embeddings. The model initializes their embeddings randomly, which may not be optimal.

### Strategies for Initialization

There are several strategies for initializing new token embeddings:

1. **Random Initialization:** The default approach where new embeddings are initialized randomly
2. **Mean Initialization:** Initialize new embeddings as the mean of existing embeddings
3. **Similar Token Initialization:** Initialize based on semantically similar existing tokens

### Custom Initialization Example

```python
import torch

# Get the model's token embeddings
embeddings = model.get_input_embeddings()

# Initialize new token with mean of existing embeddings
with torch.no_grad():
    new_token_id = tokenizer.convert_tokens_to_ids("<SPECIAL>")
    embeddings.weight[new_token_id] = embeddings.weight[:-len(special_tokens)].mean(dim=0)
```

This approach often leads to better performance compared to random initialization, especially when fine-tuning on domain-specific tasks.

---

## Summary

In this chapter, we covered the fundamentals of models and tokenizers in the Transformers library:

- **Models:** How to load, save, and manage transformer models
- **Tokenizers:** Different tokenization strategies and their trade-offs
- **Multiple Text Processing:** Handling sequence pairs and multiple segments
- **Vocabulary Extension:** Adding new tokens and initializing their embeddings

Understanding these concepts is crucial for effectively working with transformer models and adapting them to specific tasks and domains.

---

*Migration and license: Reformatted from the original HTML article into Markdown, with local course links and figure-source notices. Shared navigation and decorative placeholders are omitted. The [Getting Started introduction](/courses/llm-inference/getting-started/#license) states that this tutorial is open sourced under the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). This does not grant rights to third-party figures; individual figure notices apply.*
