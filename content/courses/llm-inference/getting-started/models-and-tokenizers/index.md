---
title: "Chapter 5: Models and Tokenizers"
linkTitle: "Models and Tokenizers"
type: docs
summary: "Load a checkpoint with its tokenizer and check what changes when you add a token."
weight: 5
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

A **tokenizer** turns text into IDs. A **model** turns those IDs into predictions. Using the tokenizer that belongs to the model matters because the same ID can stand for different pieces of text in two vocabularies.

![Model input passes through embeddings and Transformer layers to hidden states, then a task head produces the output](transformer_and_head.png)

*Transformer models and task heads. [Source](https://www.cs.umb.edu/~doggo/images/transformer_and_head.png).*

---

## 5.1 Models

`AutoModel` selects a class from the checkpoint configuration. If you already know the architecture, you can load the class directly. For BERT, use `BertModel`:

```python
from transformers import BertModel

model = BertModel.from_pretrained("bert-base-cased")
```

`AutoModel` is handy when you’re comparing checkpoints. To switch from BERT to RoBERTa, change the checkpoint and load the corresponding tokenizer too.

### Loading Models

`from_pretrained()` accepts a compatible checkpoint name from the Hugging Face [Model Hub](https://huggingface.co/models) or the path to a local model directory:

```python
from transformers import BertModel

model = BertModel.from_pretrained("./models/bert/")
```

The library caches downloaded files. Set `HF_HOME` to choose where Hugging Face stores its local data.

> **Working offline?** Save the checkpoint and its tokenizer locally while you have a connection.
>
> The files depend on the model. Look for its configuration, weights and tokenizer files. Some checkpoints split the weights across several files.

### Saving Models

Use `save_pretrained()` to save the model:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("bert-base-cased")
model.save_pretrained("./models/bert-base-cased/")
```

The directory contains the model configuration and weights:

- `config.json` describes the architecture, including dimensions and layer counts.
- The weights may be in `model.safetensors`, `pytorch_model.bin` or a set of shards.

To reload the model, pass the directory to `from_pretrained()`. Save the tokenizer separately if you changed it.

---

## 5.2 Tokenizers

A model takes numbers as input. **Encoding** the text has two steps:

1. Split the text into words, subwords or characters using the tokenizer.
2. Map all tokens to their corresponding token IDs.

### Tokenization Strategies

Compare three ways to split the same text.

#### Word-based Tokenization

![An NLP pipeline converts raw text into token IDs, model logits and post-processed sentiment predictions](full_nlp_pipeline.png)

*Word-based tokenization illustration. [Source](https://www.cs.umb.edu/~doggo/images/full_nlp_pipeline.png).*

Start with Python’s `split()` method, which splits on whitespace by default:

```python
tokenized_text = "Jim Henson was a puppeteer".split()
print(tokenized_text)
```

```text
['Jim', 'Henson', 'was', 'a', 'puppeteer']
```

“Dog” and “dogs” get separate entries. A word-level vocabulary grows quickly when it has to store every form of every word.

> The vocabulary maps each token to an integer ID. The model uses that ID to look up an embedding.

A tokenizer that maps unfamiliar words to `[UNK]` loses the distinction between them. If you see many unknown tokens, check which parts of your text the vocabulary misses.

#### Character-based Tokenization

A character tokenizer uses a small vocabulary, but it usually needs more tokens to represent the same sentence.

A character tokenizer needs ten positions for a ten-letter word. That can make a sentence much longer than a subword tokenizer would. The size of the difference depends on the writing system and the vocabulary.

Subwords offer a compromise.

#### Subword Tokenization

A subword tokenizer can keep a frequent word intact and split a less familiar one into pieces that appear elsewhere.

For example, one vocabulary might split “annoyingly” into “annoying” and “ly.” Another might keep the whole word.

Here's an example showing how subword tokenization handles "Let's do tokenization!":

```text
['Let', "'", 's', 'do', 'token', 'ization', '!']
```

Here “tokenization” becomes “token” and “ization.” The tokenizer can represent a word even if the whole word has no entry of its own.

---

## 5.3 Processing Multiple Text Segments

Many NLP tasks require processing pairs or multiple sequences of text. For example:

- **Text Classification:** Is this review positive or negative?
- **Natural language inference:** Does a hypothesis follow from a premise?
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

After adding tokens, resize the model’s embedding table so every new ID has a row.

---

## 5.5 Token Embedding Initialization

A new token has no pretrained row of its own. The initialization method gives it a starting point before training.

### Strategies for Initialization

There are several strategies for initializing new token embeddings:

1. **Random:** Draw new values from a distribution.
2. **Mean:** Start from the mean of existing rows.
3. **Similar tokens:** Use rows for tokens that play a related role.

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

To see whether this helps, compare the initializations on held-out examples that actually contain the new tokens.

---

## Summary

When you switch checkpoints, check these parts of the input pipeline:

- Did you load the model and tokenizer from compatible checkpoints?
- How does the tokenizer split a word it hasn’t seen?
- Which tokens separate the two parts of a sequence pair?
- Does every ID have a row in the embedding table?

Next, [compare attention designs](/courses/llm-inference/attention/). We’ll start with a batch of tokens like the ones above and check which positions the model can actually use.

---

*Source and credits: [Original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/models-and-tokenizers.html). Figures are credited to their original sources. Third-party rights remain with their owners. The [tutorial's license](/courses/llm-inference/getting-started/#license), [Apache 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt), does not relicense third-party figures.*
