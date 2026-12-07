---
title: "Chapter 3: Attention Mechanisms"
linkTitle: "Attention Mechanisms"
type: docs
weight: 3
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Original source: <https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html>.

[Attention conceptual diagram — source figure](https://www.cs.umb.edu/~doggo/images/attentions/attention.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

As mentioned in the previous two chapters, since Google released ["Attention is All You Need"](https://arxiv.org/abs/1706.03762) in 2017, various Transformer-based models and methods have emerged continuously. Especially in 2018, OpenAI's [GPT](https://openai.com/blog/language-unsupervised/) and Google's [BERT](https://aclanthology.org/N19-1423/) models achieved performance far exceeding previous strongest baselines on almost all NLP tasks, pushing the popularity of Transformer models to new heights.

[Transformer models timeline — source figure](https://www.cs.umb.edu/~doggo/images/transformers_timeline.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The source image is unavailable (HTTP 404); no replacement has been fabricated.*

Transformer models are so powerful because they abandon the widely adopted recurrent networks and convolutional networks, and instead use a special structure—attention mechanisms—to model text.

This chapter will introduce the most common Multi-Head Attention and implement a Transformer block using the PyTorch framework.

### Plain-language intuition

Think of attention as a spotlight. At each step, the model “re-reads” the sequence and shines its light on the most relevant words to decide what to say next.

### Quick glossary

- **Q/K/V**: queries, keys, values (learned projections of token embeddings).
- **Head**: one attention subspace; multiple heads capture diverse relations.
- **Causal mask**: lower-triangular matrix that hides future tokens during generation.
- **FFN**: position-wise feed-forward network mixing features after attention.

### Note

If you are not familiar with PyTorch, you can skip the code sections of this chapter. Later, with the help of the Transformers library, we can conveniently call any Transformer model without having to write code by hand as in this chapter.

---

## Attention {#attention}

The essence of neural NLP models is to encode input text. The conventional approach is to first tokenize the sentence, then convert each token into corresponding token embeddings, thus transforming the text into a matrix composed of token vectors \( \mathbf{X} = (x_1, x_2, \ldots, x_n) \), where \( x_i \) represents the token vector of the \( i \)-th token with dimension \( d \), so \( \mathbf{X} \in \mathbb{R}^{n \times d} \).

Before the Transformer model was proposed, the conventional encoding methods for token sequences \( \mathbf{X} \) were through Recurrent Neural Networks (RNNs) and Convolutional Neural Networks (CNNs).

- **RNN (e.g., LSTM)**: The approach is simple - the encoding result \( \mathbf{y}_t \) corresponding to each token \( \mathbf{x}_t \) is computed recursively:

  \[
  \mathbf{y}_t = f(\mathbf{y}_{t-1}, \mathbf{x}_t)
  \]

  Although RNN's sequential modeling approach is similar to human reading, the recursive structure makes it impossible to compute in parallel, resulting in slower speed. Moreover, RNN is essentially a Markov decision process, making it difficult to learn global structural information.

- **CNN**: Uses sliding windows based on local context to encode text. For example, a convolution operation with kernel size 3 uses each word itself along with the previous and next words to generate embeddings:

  \[
  \mathbf{y}_t = f(\mathbf{x}_{t-1}, \mathbf{x}_t, \mathbf{x}_{t+1})
  \]

  CNN can compute in parallel, so it's fast, but because it encodes through windows, it focuses more on capturing local information and has difficulty modeling long-distance semantic dependencies.

Google's "Attention is All You Need" provided a third solution: **directly using Attention mechanisms to encode the entire text**. Compared to RNNs that need gradual recursion to obtain global information (thus generally using bidirectional RNNs), and CNNs that can only capture local information and need stacking to increase receptive field, Attention mechanisms obtain global information in one step:

\[
\mathbf{y}_t = f(\mathbf{x}_t, \mathbf{A}, \mathbf{B})
\]

Where \( \mathbf{A}, \mathbf{B} \) are other token sequences (matrices). If we set \( \mathbf{A} = \mathbf{B} = \mathbf{X} \), this is called Self-Attention, which directly compares \( \mathbf{x}_t \) with each token in its own sequence to compute \( \mathbf{y}_t \).

### Scaled Dot-Product Attention {#scaled-dot-product-attention}

Although there are many implementations of Attention, the most common is still Scaled Dot-Product Attention.

[Scaled dot-product attention — source figure](https://www.cs.umb.edu/~doggo/images/attention.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Scaled Dot-Product Attention consists of 2 main steps:

1. **Compute attention weights**: Use some similarity function to measure the correlation between each query vector and all key vectors. For a Query sequence of length \( m \) and a Key sequence of length \( n \), this step generates an attention score matrix of size \( m \times n \).

   Specifically, Scaled Dot-Product Attention uses dot product as the similarity function, so similar queries and keys will have larger dot products.

   Since dot products can produce arbitrarily large numbers, which would disrupt training stability, attention scores also need to be multiplied by a scaling factor to normalize their variance, then normalized with softmax. This gives us the final attention weights \( w_{ij} \), representing the correlation between the \( i \)-th query vector and the \( j \)-th key vector.

2. **Update token embeddings**: Multiply the weights \( w_{ij} \) with corresponding value vectors \( \mathbf{v}_1, \ldots, \mathbf{v}_n \) to obtain the updated semantic representation \( \mathbf{x}'_i = \sum_j w_{ij} \mathbf{v}_j \) for the \( i \)-th query vector.

The formal representation is:

\[
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right) \mathbf{V}
\]

1. Compute scores: `scores = (Q @ K^T) / sqrt(d)`
2. Apply masks: padding masks and, in decoders, a causal lower-triangular mask
3. Softmax to weights over keys
4. Weighted sum: `output = weights @ V`

#### Reference implementation

```python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(query, key, value, query_mask=None, key_mask=None, mask=None):
    dim_k = query.size(-1)
    scores = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(dim_k)
    # Build mask from query/key padding if provided
    if query_mask is not None and key_mask is not None:
        mask = torch.bmm(query_mask.unsqueeze(-1), key_mask.unsqueeze(1))
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    return torch.bmm(weights, value)
```

#### Decoder causal mask

```python
import torch

seq_len = inputs.input_ids.size(-1)
mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0)  # [1, T, T]
scores = scores.masked_fill(mask == 0, float('-inf'))
```

Example causal mask for a sequence of length 5:

\[
\begin{bmatrix}
1 & 0 & 0 & 0 & 0 \\
1 & 1 & 0 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 1 & 0 \\
1 & 1 & 1 & 1 & 1
\end{bmatrix}
\]

```text
tensor([[1., 0., 0., 0., 0.],
        [1., 1., 0., 0., 0.],
        [1., 1., 1., 0., 0.],
        [1., 1., 1., 1., 0.],
        [1., 1., 1., 1., 1.]])
```

Applying the mask via `masked_fill` prevents attention from “peeking” ahead:

```python
scores = scores.masked_fill(mask == 0, float('-inf'))
print(scores)
```

```text
tensor([[[26.8082,    -inf,    -inf,    -inf,    -inf],
         [-0.6981, 26.9043,    -inf,    -inf,    -inf],
         [-2.3190,  1.2928, 27.8710,    -inf,    -inf],
         [-0.5897,  0.3497, -0.3807, 27.5488,    -inf],
         [ 0.5275,  2.0493, -0.4869,  1.6100, 29.0893]]],
       grad_fn=<MaskedFillBackward0>)
```

- Masking prevents information leakage, e.g., a lower-triangular mask in decoders hides future tokens.
- Scaling by √d stabilizes gradients when dimensions are large.

### Multi-head Attention {#multi-head-attention}

Instead of a single attention map, Transformers split the embedding dimension into multiple heads. Each head projects its own Q, K, V and focuses on different relationships (syntax, coreference, etc.). Head outputs are concatenated and linearly projected back to the model dimension.

Formally, for head \(i\): \( \mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V) \). Then \( \mathrm{MHA}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h) W^O \).

[Multi-head attention — source figure](https://www.cs.umb.edu/~doggo/images/attentions/multi_head_attention.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Rule of thumb

Choose `head_dim` as a divisor of `embed_dim`. For example, BERT-base has 12 heads and 768-d embeddings, so each head has 64 dimensions (768/12 = 64).

#### PyTorch implementation

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionHead(nn.Module):
    def __init__(self, embed_dim, head_dim):
        super().__init__()
        self.q = nn.Linear(embed_dim, head_dim)
        self.k = nn.Linear(embed_dim, head_dim)
        self.v = nn.Linear(embed_dim, head_dim)

    def forward(self, query, key, value, query_mask=None, key_mask=None, mask=None):
        Q = self.q(query)
        K = self.k(key)
        V = self.v(value)
        scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(Q.size(-1))
        if query_mask is not None and key_mask is not None:
            mask = torch.bmm(query_mask.unsqueeze(-1), key_mask.unsqueeze(1))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        return torch.bmm(weights, V)

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        head_dim = embed_dim // num_heads
        self.heads = nn.ModuleList([
            AttentionHead(embed_dim, head_dim) for _ in range(num_heads)
        ])
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, query_mask=None, key_mask=None, mask=None):
        x = torch.cat([
            h(query, key, value, query_mask, key_mask, mask) for h in self.heads
        ], dim=-1)
        return self.out(x)
```

**Shapes** (for a batch size B and sequence length T): inputs are `[B, T, embed_dim]`; each head projects to `head_dim = embed_dim // num_heads` and computes attention on `[B, T, head_dim]` tensors. Masks are typically `[B, T]` (padding) or `[1, T, T]` (causal).

#### Minimal usage with a BERT config

```python
from transformers import AutoConfig, AutoTokenizer
import torch.nn as nn

model_ckpt = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
config = AutoConfig.from_pretrained(model_ckpt)

text = "time flies like an arrow"
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
token_emb = nn.Embedding(config.vocab_size, config.hidden_size)
inputs_embeds = token_emb(inputs.input_ids)

attn = MultiHeadAttention(config.hidden_size, config.num_attention_heads)
out = attn(inputs_embeds, inputs_embeds, inputs_embeds)
print(out.size())  # torch.Size([1, T, 768])
```

```text
torch.Size([1, 5, 768])
```

---

## Transformer Encoder {#transformer-encoder}

The encoder maps an input token sequence to a sequence of contextual vectors. A standard block stacks:

- Multi-head self-attention + residual + layer norm
- Position-wise feed-forward network + residual + layer norm

[Transformer architecture — source figure](https://www.cs.umb.edu/~doggo/images/attentions/transformer.jpeg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

In a sequence-to-sequence example (e.g., translation), the encoder produces keys and values that the decoder will later attend to:

[Encoder-decoder architecture — source figure](https://www.cs.umb.edu/~doggo/images/attentions/encoder_decoder_architecture.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### The Feed-Forward Layer {#the-feed-forward-layer}

A two-layer MLP applied at each position: expand (usually 4× hidden size), apply a nonlinearity (GELU/ReLU), then project back. This mixes features learned by attention.

```python
class PositionwiseFFN(nn.Module):
    def __init__(self, hidden, intermediate, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden, intermediate)
        self.fc2 = nn.Linear(intermediate, hidden)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.fc1(x))))
```

### Layer Normalization {#layer-normalization}

LayerNorm can be placed *before* sublayers (pre-norm) or *after* them (post-norm). Pre-norm often trains more stably at depth; post-norm matches the original paper. The diagram contrasts these arrangements:

[Pre-norm vs post-norm — source figure](https://www.cs.umb.edu/~doggo/images/attentions/arrangements_of_layer_normalization.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Positional Embeddings {#positional-embeddings}

Because attention is order-agnostic, Transformers add position information:

- **Absolute positions**: sinusoidal or learned embeddings added to token embeddings.
- **Relative positions**: modify attention to encode distances directly (e.g., in DeBERTa).

For sinusoidal encodings (from the original paper):

\[
\begin{aligned}
\mathrm{PE}(pos, 2i) &= \sin\!\left( pos / 10000^{\frac{2i}{d_{\text{model}}}} \right),\\
\mathrm{PE}(pos, 2i+1) &= \cos\!\left( pos / 10000^{\frac{2i}{d_{\text{model}}}} \right).
\end{aligned}
\]

```python
class Embeddings(nn.Module):
    def __init__(self, vocab_size, hidden_size, max_len=512, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, hidden_size)
        self.pos = nn.Embedding(max_len, hidden_size)
        self.ln = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, input_ids):
        bsz, seqlen = input_ids.size()
        pos_ids = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.tok(input_ids) + self.pos(pos_ids)
        return self.drop(self.ln(x))
```

#### Transformer encoder layer

```python
class TransformerEncoderLayer(nn.Module):
    def __init__(self, hidden, heads, intermediate, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(hidden, heads)
        self.ln1 = nn.LayerNorm(hidden)
        self.ffn = PositionwiseFFN(hidden, intermediate, dropout)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        h = self.attn(x, x, x, mask=mask)
        x = self.ln1(x + self.drop(h))
        h = self.ffn(x)
        x = self.ln2(x + self.drop(h))
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, hidden, heads, layers, intermediate):
        super().__init__()
        self.emb = Embeddings(vocab_size, hidden)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(hidden, heads, intermediate) for _ in range(layers)
        ])

    def forward(self, input_ids, mask=None):
        x = self.emb(input_ids)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x
```

#### Quick sanity check

```python
from transformers import AutoConfig, AutoTokenizer
config = AutoConfig.from_pretrained("bert-base-uncased")
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
inputs = tok("time flies like an arrow", return_tensors="pt", add_special_tokens=False)
enc = TransformerEncoder(config.vocab_size, config.hidden_size, config.num_attention_heads, config.num_hidden_layers, config.intermediate_size)
print(enc(inputs.input_ids).size())  # [1, T, hidden]
```

```text
torch.Size([1, 5, 768])
```

### Why scale by \(\sqrt{d_k}\)?

Without scaling, dot products grow with the key dimensionality \(d_k\). The softmax then saturates, producing very peaky distributions and small gradients. Dividing by \(\sqrt{d_k}\) keeps scores in a numerically stable range so training converges reliably.

### Complexity note

Self-attention over a length-\(T\) sequence costs \(\mathcal{O}(T^2 d)\) in compute/memory. Multi-head splits the feature dimension but not the \(T^2\) term. Encoder–decoder attention is \(\mathcal{O}(T_{src} T_{tgt} d)\). These costs drive many inference optimizations.

---

## Transformer Decoder {#transformer-decoder}

The decoder stacks two attention sublayers per block:

- **Masked self-attention**: future tokens are masked so each step only sees past outputs.
- **Encoder–decoder attention**: decoder queries attend to the encoder’s keys and values to align source and target tokens.

[Transformer decoder — source figure](https://www.cs.umb.edu/~doggo/images/attentions/transformer_decoder.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Mask intuition

Imagine covering the right-hand side of a sentence with paper. At time t, the model can only “peek” at tokens up to t and must guess the next one without seeing the future.

---

## References

- Vaswani et al., Attention Is All You Need (2017)
- Lewis et al., Natural Language Processing with Transformers (O’Reilly)
- Andrej Karpathy, minGPT: https://github.com/karpathy/minGPT
- Chapter code gist: https://gist.github.com/jsksxs360/3ae3b176352fa78a4fca39fff0ffe648
- “Attention is All You Need” deep dive (Chinese): https://kexue.fm/archives/4765

---

*Migration and license: Reformatted from the original HTML article into Markdown, with local course links and figure-source notices. Shared navigation and decorative placeholders are omitted. The [Getting Started introduction](/courses/llm-inference/getting-started/#license) states that this tutorial is open sourced under the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). This does not grant rights to third-party figures; individual figure notices apply.*
