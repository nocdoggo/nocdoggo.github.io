---
title: "Chapter 3: Attention Mechanisms"
linkTitle: "Attention Mechanisms"
type: docs
summary: "Calculate the attention weights for one head, then combine several heads in PyTorch."
weight: 3
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

In the [translation example](/courses/llm-inference/getting-started/transformer-models/#attention-layers), we wanted to say “You like this course” in French. To choose *ce* rather than *cette*, it helps to know that the noun will be *cours*. The clue comes **after** “this” in the English sentence. How can a decoder use it before it has written the noun?

## Why keep more than one vector?

An early approach to translation was to read the whole sentence into one fixed-size vector. The decoder could use that vector to start writing, but it had no direct way to revisit “course.” The longer the sentence, the more details had to survive the same handoff.

[Bahdanau, Cho and Bengio](https://arxiv.org/abs/1409.0473) proposed keeping a representation for each source position. At each step, the decoder scores those representations and takes a weighted average. When it moves on to the next word, it can ask a different question of the same sentence. This is **soft alignment**. Training on translations lets the model learn the weights without a person labeling every word pair.

![The same source sentence feeds one fixed summary in the first model. In the second, the decoder can weight the four source positions differently at each step.](alignment.svg)

*The decoder can reread a different mix of source positions for each prediction. The weights are illustrative, not a trace from a trained model.*

This example uses **cross-attention**. The query comes from the decoder and the information comes from the encoder. The [Transformer](https://arxiv.org/abs/1706.03762) also uses **self-attention** within a sequence. In [BERT](https://aclanthology.org/N19-1423/), a position can use ordinary input tokens on either side. In a causal [GPT](https://openai.com/blog/language-unsupervised/) decoder, it can use the current token and earlier ones.

### Plain-language intuition

In “The bird spread its wings,” the representation of *its* can draw on *bird*. Each head assigns its own weights to the positions it can see.

### Quick glossary

- **Q/K/V**: queries, keys and values. A query describes what to look for. Keys are what it checks. Values are what it reads. The model learns separate projections from the input to this layer.
- **Head**: one set of attention calculations. Different heads can learn different relationships.
- **Causal mask**: a rule that hides future tokens. It forms a lower triangle when the query and key positions start together.
- **FFN**: position-wise feed-forward network mixing features after attention.

### Note

If you’re new to PyTorch, follow the diagrams first. In the [models and tokenizers lesson](/courses/llm-inference/getting-started/models-and-tokenizers/), we’ll load an existing model without writing each layer ourselves.

---

## Attention {#attention}

After tokenization, we look up a vector for each token. Stack the vectors as rows to get \(\mathbf{X} \in \mathbb{R}^{n \times d}\), with one row \(\mathbf{x}_i\) for each of the \(n\) positions and \(d\) features per row.

How can a token use information from its neighbors? Compare two approaches that were common before the Transformer.

- **Recurrent neural network (RNN):** An RNN such as an LSTM updates its state using the current input and the previous state. In simplified notation:

  \[
  \mathbf{y}_t = f(\mathbf{y}_{t-1}, \mathbf{x}_t)
  \]

  Each step needs the state from the previous step. That dependency limits how much work we can do in parallel along a single sequence.

- **Convolutional neural network (CNN):** A convolution with a window of three can combine the current token with its two immediate neighbors:

  \[
  \mathbf{y}_t = f(\mathbf{x}_{t-1}, \mathbf{x}_t, \mathbf{x}_{t+1})
  \]

  The windows can run in parallel. To connect more distant tokens with a fixed local window, we can stack layers.

Dense self-attention gives any two allowed positions a direct connection in one layer. A longer sequence now costs more comparisons. Before counting them, we need to decide what makes a good match.

### How to score a match

Call the current query \(q\) and a source key \(k\). We need one number per pair. These are common choices, with biases omitted. Here the vectors are columns.

| Score | Calculation | What the model compares |
| --- | --- | --- |
| Additive | \(u^\top \tanh(Aq + Bk)\) | Project both vectors into the same space, then let a small neural network score the pair. |
| Dot product | \(q^\top k\) | Multiply matching coordinates and add. The widths must agree. |
| Bilinear | \(q^\top Wk\) | Learn how coordinates on one side correspond to the other. |
| Scaled dot product | \(q^\top k / \sqrt{d_k}\) | Control how widely the scores spread as the head gets wider. |

The first row follows the alignment network of Bahdanau and colleagues. [Luong, Pham and Manning](https://aclanthology.org/D15-1166/) compared dot and bilinear scores, among others, and studied whether to search globally or locally. These are separate decisions. You can use the same scoring rule over four nearby positions or a whole sentence.

For a dot product, a large vector norm can increase the score even if the angle stays the same. A high weight alone doesn’t establish which word caused the model’s final prediction.

### Scaled Dot-Product Attention {#scaled-dot-product-attention}

Stack the projected vectors as rows. For one head, \(Q\) has shape \(m \times d_k\), \(K\) has shape \(n \times d_k\) and \(V\) has shape \(n \times d_v\). Each of the \(m\) queries gets its own row of \(n\) scores and returns \(d_v\) numbers.

![Scaled dot-product attention applies scaling, optional masking and softmax to query-key scores before multiplying by values](attention.png)

*Scaled dot-product attention. [Source](https://www.cs.umb.edu/~doggo/images/attention.png) and [original chapter copy](https://www.cs.umb.edu/~doggo/images/attentions/attention.png).*

For allowed pairs set \(M_{ij}=0\). For every other pair set it to negative infinity. Softmax runs **across the keys** of each row:

\[
\begin{aligned}
S &= QK^\top / \sqrt{d_k} + M, \\
O &= \mathrm{softmax}(S)V.
\end{aligned}
\]

Try one query `[√2, 0]` and four keys `[1, 0]`, `[2, 0]`, `[4, 0]`, `[3, 0]`. Scaling cancels the factor of √2. For now, all four positions are visible. Subtract the largest score before exponentiating so the largest exponential is 1. We’ve divided every term by the same constant, so the normalized weights don’t change.

| Score | Exponential after shifting | Weight | Value |
| ---: | ---: | ---: | ---: |
| 1 | 0.0498 | 0.0321 | 2 |
| 2 | 0.1353 | 0.0871 | 4 |
| 4 | 1.0000 | 0.6439 | 8 |
| 3 | 0.3679 | 0.2369 | 6 |

Divide each exponential by their sum, about 1.5530. Multiply each weight by its value and add. With unrounded weights the result is **6.985305** to six places. If only the first two keys are visible, their weights become 0.2689 and 0.7311. The answer is now **3.462117**. Just setting the last two weights to zero after softmax would leave the first two with only about 12% of the weight.

[FlashAttention from Scratch](/courses/llm-inference/systems/flashattention/) uses the same four scores. Its challenge is to get 6.985305 even when the computer only holds two scores at a time.

#### Reference implementation

Run the Python blocks in order with PyTorch. Each batch item has a query mask of length `m` and a key mask of length `n` if padding is present. The pair mask has shape `[1, m, n]` or `[batch, m, n]`. All three are boolean, with `True` meaning allowed.

A row with no keys has no softmax distribution. Here we return zero for these rows so a padded query never sends a row of infinities through softmax. If a real token has no keys, check the mask before accepting that result.

```python
import math
import torch
import torch.nn as nn

def scaled_dot_product_attention(query, key, value,
                                 query_mask=None, key_mask=None, mask=None):
    scores = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(query.size(-1))
    keep = torch.ones_like(scores, dtype=torch.bool)
    if mask is not None:
        keep &= mask
    if key_mask is not None:
        keep &= key_mask[:, None, :]
    if query_mask is not None:
        keep &= query_mask[:, :, None]
    valid = keep.any(dim=-1, keepdim=True)
    scores = scores.masked_fill(~keep, -torch.inf)
    weights = scores.masked_fill(~valid, 0).softmax(dim=-1)
    return torch.bmm(weights.masked_fill(~keep, 0), value)

q = torch.tensor([[[math.sqrt(2), 0.]]])
k = torch.tensor([[[1., 0.], [2., 0.], [4., 0.], [3., 0.]]])
v = torch.tensor([[[2.], [4.], [8.], [6.]]])
answer = scaled_dot_product_attention(q, k, v)
torch.testing.assert_close(answer, torch.tensor([[[6.985305]]]))
```

#### Decoder causal mask

For five tokens, each query can see its own position and all earlier ones. With the last token padded, the final row should return zero. Use equal scores so the first four outputs are just running averages. If the first output changes from 2 to 5, padding has accidentally replaced the causal mask.

```python
causal = torch.ones(5, 5, dtype=torch.bool).tril()[None]
valid = torch.tensor([[True, True, True, True, False]])
x = torch.zeros(1, 5, 2)
y = torch.tensor([2., 4., 8., 6., 100.]).view(1, 5, 1)
out = scaled_dot_product_attention(x, x, y, valid, valid, causal)
torch.testing.assert_close(out.flatten(), torch.tensor([2., 3., 14/3, 5., 0.]))
print(causal[0].int())
```

```text
tensor([[1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1]], dtype=torch.int32)
```

The triangle above shows causality before padding. Once you introduce a cache, the query rows may start partway through the key sequence. Number positions before drawing the triangle.

### Multi-head Attention {#multi-head-attention}

Each head learns its own projections. Two heads can read the same sentence and give different weights to “this” and “course.” We concatenate their outputs and project the result back to the model width. In the next equation, Q, K and V denote the inputs before projection.

Formally, for head \(i\): \( \mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V) \). Then \( \mathrm{MHA}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h) W^O \).

![Parallel attention heads project queries, keys and values, then concatenate their outputs and apply a linear projection](multi_head_attention.png)

*Multi-head attention. [Source](https://www.cs.umb.edu/~doggo/images/attentions/multi_head_attention.png).*

### Rule of thumb

Choose `head_dim` as a divisor of `embed_dim`. For example, BERT-base has 12 heads and 768-d embeddings, so each head has 64 dimensions (768/12 = 64).

#### PyTorch implementation

```python
class AttentionHead(nn.Module):
    def __init__(self, embed_dim, head_dim):
        super().__init__()
        self.q = nn.Linear(embed_dim, head_dim)
        self.k = nn.Linear(embed_dim, head_dim)
        self.v = nn.Linear(embed_dim, head_dim)

    def forward(self, query, key, value, query_mask=None, key_mask=None, mask=None):
        return scaled_dot_product_attention(
            self.q(query), self.k(key), self.v(value), query_mask, key_mask, mask
        )

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        head_dim = embed_dim // num_heads
        self.heads = nn.ModuleList([
            AttentionHead(embed_dim, head_dim) for _ in range(num_heads)
        ])
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, query, key, value, query_mask=None, key_mask=None, mask=None):
        x = torch.cat([
            h(query, key, value, query_mask, key_mask, mask) for h in self.heads
        ], dim=-1)
        return self.out(x)
```

**Shapes:** In this example a batch of B sequences of length T starts with `[B, T, embed_dim]`. Each head uses `head_dim = embed_dim // num_heads` and works with `[B, T, head_dim]`. A padding mask might have shape `[B, T]` and a causal mask `[1, T, T]` before broadcasting.

#### Minimal usage with a BERT config

Use BERT-base dimensions with five example IDs. These are random weights, so we can check shapes offline without downloading a checkpoint. The output projection has no bias here so an empty row stays zero. Residual connections later on can still carry information at padded positions. Exclude those positions from the loss.

```python
ids = torch.tensor([[2051, 10029, 2066, 2019, 8612]])
token_emb = nn.Embedding(30522, 768)
x = token_emb(ids)
attn = MultiHeadAttention(embed_dim=768, num_heads=12)
print(attn(x, x, x).size())
```

```text
torch.Size([1, 5, 768])
```

---

## Transformer Encoder {#transformer-encoder}

The encoder maps an input token sequence to a sequence of contextual vectors. A standard block stacks:

- Multi-head self-attention + residual + layer norm
- Position-wise feed-forward network + residual + layer norm

![The original Transformer encoder and decoder stacks combine attention, feed-forward layers, residual connections and positional encodings](transformer.jpeg)

*Transformer architecture. [Source](https://www.cs.umb.edu/~doggo/images/attentions/transformer.jpeg).*

In a sequence-to-sequence example (e.g., translation), the encoder produces keys and values that the decoder will later attend to:

![An encoder supplies keys and values from an English sentence to a decoder predicting its German translation](encoder_decoder_architecture.png)

*Encoder-decoder architecture. [Source](https://www.cs.umb.edu/~doggo/images/attentions/encoder_decoder_architecture.png).*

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

The original Transformer applies LayerNorm after each residual addition (post-norm). Moving it before the sublayer (pre-norm) can make deeper networks easier to train.

![Post-norm places normalization after residual additions. Pre-norm puts it before attention and feed-forward sublayers.](arrangements_of_layer_normalization.png)

*Pre-norm vs post-norm. [Source](https://www.cs.umb.edu/~doggo/images/attentions/arrangements_of_layer_normalization.png).*

### Positional Embeddings {#positional-embeddings}

With no positional signals or mask, shuffling key and value rows together leaves a query’s output unchanged. The original Transformer adds information about order:

- **Absolute positions**: sinusoidal or learned embeddings added to token embeddings.
- **Relative positions**: modify attention to encode distances directly (e.g., in DeBERTa).

For the original sinusoidal encoding, let \(p\) be the position and \(i\) the index of a pair of features. Both features use the same angle \(a_i = p / 10000^{2i/d_{\text{model}}}\):

\[
\begin{aligned}
\mathrm{PE}(p, 2i) &= \sin(a_i),\\
\mathrm{PE}(p, 2i+1) &= \cos(a_i).
\end{aligned}
\]

The code below uses a learned position table instead of the fixed sine and cosine functions.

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
enc = TransformerEncoder(vocab_size=30522, hidden=768, heads=12,
                         layers=1, intermediate=3072)
print(enc(ids).size())
```

```text
torch.Size([1, 5, 768])
```

### Why scale by \(\sqrt{d_k}\)?

Suppose the query and key coordinates are independent, with zero mean and unit variance. Each product has variance one. Summing \(d_k\) such products gives variance \(d_k\), so the standard deviation is \(\sqrt{d_k}\). At width 64 that’s 8. Dividing by 8 brings it back to one under these assumptions. This helps avoid a nearly one-hot softmax with tiny gradients. Subtracting the row maximum addresses a different problem, overflow, and leaves the weights unchanged.

### Complexity note

For \(T\) tokens and total head width \(d\), dense self-attention takes \(\mathcal{O}(T^2 d)\) arithmetic operations. Storing all scores takes \(\mathcal{O}(T^2)\) space per head. [FlashAttention](/courses/llm-inference/systems/flashattention/) computes the same result in tiles without storing that full matrix. For cross-attention, the corresponding compute cost is \(\mathcal{O}(T_{src} T_{tgt} d)\).

---

## Transformer Decoder {#transformer-decoder}

The original translation decoder has two attention sublayers per block. A decoder-only language model typically omits the second one.

- **Masked self-attention**: each step sees its current input and earlier inputs, with the targets shifted one place ahead.
- **Encoder–decoder attention**: decoder queries attend to the encoder’s keys and values to align source and target tokens.

![A Transformer decoder combines masked self-attention, encoder-decoder attention and feed-forward layers to predict the next token](transformer_decoder.png)

*Transformer decoder. [Source](https://www.cs.umb.edu/~doggo/images/attentions/transformer_decoder.png).*

### Mask intuition

Imagine covering the right-hand side of a sentence with paper. At time t, the model can only “peek” at tokens up to t and must guess the next one without seeing the future.

---

If you’d like to keep working with these four scores, [compare attention designs](/courses/llm-inference/attention/). We’ll check what happens when you read fewer keys or replace softmax.

Next, [Tokens and Embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/) explains where the input vectors come from and how positions enter the calculation.

## References

- Vaswani et al., Attention Is All You Need (2017)
- Lewis et al., Natural Language Processing with Transformers (O’Reilly)
- Andrej Karpathy, minGPT: https://github.com/karpathy/minGPT
- Chapter code gist: https://gist.github.com/jsksxs360/3ae3b176352fa78a4fca39fff0ffe648
- “Attention is All You Need” deep dive (Chinese): https://kexue.fm/archives/4765

---

*Source and credits: [Original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/attention.html). Figures are credited to their original sources. Third-party rights remain with their owners. The [tutorial's license](/courses/llm-inference/getting-started/#license), [Apache 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt), does not relicense third-party figures.*
