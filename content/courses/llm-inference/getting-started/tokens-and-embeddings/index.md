---
title: "Chapter 4: Tokens and Embeddings"
linkTitle: "Tokens and Embeddings"
type: docs
weight: 4
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Original source: <https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html>.

[Token embedding process visualization — source figure](https://www.cs.umb.edu/~doggo/images/token_embeddings.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Building on our understanding of attention mechanisms from Chapter 3, this chapter dives deep into the mathematical foundations of how language is represented in transformer models. We'll explore what tokens really are, how they're transformed into mathematical objects, and how they flow through the transformer architecture to enable the powerful attention patterns we've learned about.

---

## 4.1 What is a Token? Mathematical Perspective

At its core, a **token** is the atomic unit of language processing in transformer models. But what does this mean mathematically?

### Formal Definition

A token $t$ is an element of a finite vocabulary set $\mathcal{V}$:

$$
t \in \mathcal{V} = \{t_0, t_1, t_2, \ldots, t_{|\mathcal{V}|-1}\}
$$

Each token is uniquely identified by an integer index (token ID) in the range $[0, |\mathcal{V}|-1]$, where $|\mathcal{V}|$ is the vocabulary size (typically 30,000 to 100,000+ for modern models).

### Token Examples and Mapping

Consider the sentence: *"The cat sat"*

| Token | Token ID | Type |
| --- | --- | --- |
| `[CLS]` | 101 | Special Token |
| `The` | 1996 | Word |
| `cat` | 4937 | Word |
| `sat` | 2938 | Word |
| `[SEP]` | 102 | Special Token |

This discrete representation allows computers to process language, but neural networks require continuous representations. This is where embeddings come in.

---

## 4.2 Tokenization Algorithms: Building Vocabularies

Before we can embed tokens, we need to understand how text is broken down into tokens. Modern transformer models use sophisticated subword tokenization algorithms that balance vocabulary size with representation quality.

### 4.2.1 Byte Pair Encoding (BPE)

BPE is a data compression technique adapted for NLP that iteratively merges the most frequent character pairs.

#### Algorithm Steps:

1. **Initialize**: Start with character-level vocabulary
2. **Count pairs**: Find most frequent adjacent character pair
3. **Merge**: Replace all instances of this pair with a new token
4. **Repeat**: Continue until desired vocabulary size

#### Mathematical Formulation:

Let $C$ be our character set and $V_0 = C$ be our initial vocabulary. At iteration $i$:

$$
\text{pair}_{i} = \arg\max_{(a,b) \in V_{i-1}^2} \text{count}(ab)
$$

$$
V_i = V_{i-1} \cup \{\text{pair}_i\} \setminus \{a, b\}
$$

#### Concrete Example:

Consider the word "playing" with frequency 100 and "player" with frequency 50:

| Iteration | Most Frequent Pair | Count | New Token |
| --- | --- | --- | --- |
| 0 | Initial: p l a y i n g, p l a y e r | - | - |
| 1 | (p, l) | 150 | pl |
| 2 | (pl, a) | 150 | pla |
| 3 | (pla, y) | 150 | play |

### 4.2.2 WordPiece

WordPiece, used by BERT, optimizes for language model likelihood rather than frequency.

#### Scoring Function:

Instead of frequency, WordPiece uses the likelihood increase:

$$
\text{score}(ab) = \frac{P(ab)}{P(a) \cdot P(b)}
$$

This favors merges that increase the probability of the training data under a unigram language model.

#### Advantages:

- **Language-aware**: Considers linguistic structure
- **Rare word handling**: Better decomposition of infrequent words
- **Downstream performance**: Often better for language understanding tasks

### 4.2.3 SentencePiece

SentencePiece treats the input as a raw sequence of Unicode characters and can split any text without pre-tokenization.

#### Key Features:

1. **Language-agnostic**: No assumptions about word boundaries
2. **Reversible**: Can perfectly reconstruct original text
3. **Unified**: Handles multiple languages in single vocabulary

#### Mathematical Model:

SentencePiece uses a unigram language model:

$$
P(X) = \prod_{i=1}^{n} P(x_i)
$$

where $X = x_1, x_2, \ldots, x_n$ is a segmentation of the input.

### 4.2.4 Subword Regularization

During training, multiple segmentations are sampled probabilistically:

$$
P(\text{segmentation} | \text{sentence}) = \frac{\prod_{i} P(x_i)}{\sum_{\text{all seg}} \prod_{j} P(y_j)}
$$

This improves model robustness and handles out-of-vocabulary words better.

### 4.2.5 Vocabulary Size Trade-offs

The choice of vocabulary size $|\mathcal{V}|$ involves several trade-offs:

| Vocabulary Size | Advantages | Disadvantages |
| --- | --- | --- |
| Small (8K-16K) | Lower memory, fewer parameters | Longer sequences, loss of semantic units |
| Medium (30K-50K) | Good balance | Standard choice for most models |
| Large (100K+) | Preserves more semantic units | Higher memory, more parameters |

**Memory Impact:** Embedding matrix size scales as $O(|\mathcal{V}| \times d)$, where $d$ is embedding dimension.

---

## 4.3 Token Embeddings: From Discrete to Continuous

Token embeddings transform discrete token IDs into dense, continuous vector representations that capture semantic meaning.

### 4.3.1 The Embedding Matrix: Mathematical Foundation

The core of token representation is the **embedding matrix** $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$, where:

- $|\mathcal{V}|$ is the vocabulary size (typically 30,000-100,000)
- $d$ is the embedding dimension (e.g., 768 for BERT-base, 1024 for large models)

#### Mathematical Lookup Process

For a token with ID $t \in \{0, 1, 2, \ldots, |\mathcal{V}|-1\}$, its embedding vector is:

$$
\mathbf{e}_t = \mathbf{E}[t] \in \mathbb{R}^d
$$

This can be understood as matrix multiplication with a one-hot vector:

$$
\mathbf{e}_t = \mathbf{o}_t \mathbf{E}
$$

where $\mathbf{o}_t \in \{0,1\}^{|\mathcal{V}|}$ is the one-hot vector:

$$
\mathbf{o}_t[i] = \begin{cases}
									1 & \text{if } i = t \\
									0 & \text{otherwise}
									\end{cases}
$$

#### Concrete Numerical Example

Consider a small vocabulary with $|\mathcal{V}| = 5$ tokens and embedding dimension $d = 3$:

| Token | Token ID | One-hot Vector | Embedding Vector |
| --- | --- | --- | --- |
| "cat" | 2 | [0, 0, 1, 0, 0] | [0.2, -0.1, 0.8] |
| "dog" | 3 | [0, 0, 0, 1, 0] | [0.1, -0.3, 0.7] |

The embedding matrix would be:

$$
\mathbf{E} = \begin{bmatrix}
									0.5 & 0.2 & -0.1 \\
									-0.2 & 0.4 & 0.3 \\
									0.2 & -0.1 & 0.8 \\
									0.1 & -0.3 & 0.7 \\
									-0.3 & 0.6 & 0.1
									\end{bmatrix}
$$

### 4.3.2 Initialization and Learning

Embeddings are typically initialized randomly and learned during training:

#### Random Initialization

Common initialization strategies include:

- **Xavier/Glorot**: $\mathbf{E}_{ij} \sim \mathcal{N}(0, \frac{1}{d})$
- **He initialization**: $\mathbf{E}_{ij} \sim \mathcal{N}(0, \frac{2}{d})$
- **Uniform**: $\mathbf{E}_{ij} \sim \mathcal{U}(-\frac{1}{\sqrt{d}}, \frac{1}{\sqrt{d}})$

#### Gradient-Based Learning

During backpropagation, only the embeddings of tokens present in the batch are updated:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{E}[t]} = \frac{\partial \mathcal{L}}{\partial \mathbf{e}_t}
$$

This sparse updating is computationally efficient since only a small fraction of vocabulary appears in each batch.

### 4.3.3 Memory and Computational Complexity

The embedding layer has significant implications for model size and computation:

#### Memory Requirements

- **Storage**: $|\mathcal{V}| \times d$ parameters
- **BERT-base**: 30,522 × 768 = 23.4M parameters
- **GPT-3**: 50,257 × 12,288 = 617.8M parameters

#### Computational Complexity

- **Forward pass**: $O(n)$ for sequence length $n$ (just lookups)
- **Backward pass**: $O(n \times d)$ for gradient computation
- **Memory bandwidth**: Often the bottleneck for inference

[Token embedding process from discrete to continuous — source figure](https://www.cs.umb.edu/~doggo/images/token_embeddings.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Geometric Interpretation

Each token embedding exists in a $d$-dimensional vector space where:

- **Distance** between vectors reflects semantic similarity
- **Direction** encodes semantic relationships
- **Clustering** groups semantically related tokens

The famous word analogy example demonstrates this geometry:

$$
\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}
$$

[Embedding space geometry and semantic relationships — source figure](https://www.cs.umb.edu/~doggo/images/embedding_space_geometry.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

---

## 4.4 Positional Encodings: Adding Temporal Order

Unlike RNNs that process sequences sequentially, transformers process all tokens in parallel. This efficiency comes at a cost: the model has no inherent understanding of token order. Positional encodings solve this problem.

### The Problem: Order Matters

Consider these sentences:

- "The cat chased the dog"
- "The dog chased the cat"

Without positional information, these would be identical to a transformer!

### 4.4.1 Sinusoidal Positional Encodings: Mathematical Derivation

The original transformer paper introduced sinusoidal positional encodings:

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

Where:

- $pos$ is the position in the sequence (0, 1, 2, ...)
- $i$ is the dimension index (0, 1, 2, ..., d/2-1)
- $d$ is the model dimension

#### Step-by-Step Construction

Let's understand how this encoding is constructed with a concrete example for $d = 4$:

**Step 1:** Define the wavelength for each dimension pair:

$$
\lambda_i = 10000^{2i/d}
$$

For $d = 4$:

- $i = 0$: $\lambda_0 = 10000^{0/4} = 1$
- $i = 1$: $\lambda_1 = 10000^{2/4} = 100$

**Step 2:** Compute positional encodings for positions 0, 1, 2:

| Position | PE(pos, 0) | PE(pos, 1) | PE(pos, 2) | PE(pos, 3) |
| --- | --- | --- | --- | --- |
| 0 | sin(0/1) = 0 | cos(0/1) = 1 | sin(0/100) = 0 | cos(0/100) = 1 |
| 1 | sin(1/1) = 0.841 | cos(1/1) = 0.540 | sin(1/100) = 0.010 | cos(1/100) = 1.000 |
| 2 | sin(2/1) = 0.909 | cos(2/1) = -0.416 | sin(2/100) = 0.020 | cos(2/100) = 1.000 |

#### Frequency Analysis

The encoding uses different frequencies for different dimensions:

$$
f_i = \frac{1}{10000^{2i/d}}
$$

This creates a **frequency spectrum** where:

- **Low dimensions** (small $i$): High frequency, fine-grained positional information
- **High dimensions** (large $i$): Low frequency, coarse-grained positional information

### 4.4.2 Mathematical Properties

This formulation has several elegant properties:

#### 1. Linear Combinations for Relative Position

The key insight is that any fixed offset $k$ can be represented as a linear transformation:

$$
PE_{pos+k} = \mathbf{M}_k \cdot PE_{pos}
$$

Using trigonometric identities:

$$
\sin(\alpha + \beta) = \sin\alpha\cos\beta + \cos\alpha\sin\beta
$$

$$
\cos(\alpha + \beta) = \cos\alpha\cos\beta - \sin\alpha\sin\beta
$$

This allows the model to learn relative positions through attention mechanisms.

#### 2. Bounded and Smooth

- **Bounded**: Values are always in [-1, 1]
- **Smooth**: Continuous and differentiable
- **Periodic**: Prevents position overflow

#### 3. Unique Encoding

For any reasonable sequence length, each position gets a unique encoding due to the different frequencies.

### 4.4.3 Alternative Positional Encoding Methods

#### Learned Positional Embeddings

Instead of fixed sinusoidal patterns, positions can be learned:

$$
\mathbf{P} \in \mathbb{R}^{L \times d}
$$

where $L$ is the maximum sequence length. Each row $\mathbf{P}[pos]$ is learned during training.

**Advantages:** Potentially better task-specific representations

**Disadvantages:** Cannot extrapolate to longer sequences

#### Relative Positional Encoding

Some models use relative distances instead of absolute positions:

$$
\text{Attention}_{ij} \propto \exp\left(\frac{\mathbf{q}_i^T \mathbf{k}_j + \mathbf{r}_{i-j}}{\sqrt{d_k}}\right)
$$

where $\mathbf{r}_{i-j}$ encodes the relative distance between positions $i$ and $j$.

### 4.4.4 Why Addition Instead of Concatenation?

A natural question: why add positional encodings to token embeddings instead of concatenating?

#### Addition: $\mathbf{x}_i = \mathbf{e}_{t_i} + \mathbf{p}_i$

- **Preserves dimension**: Output dimension remains $d$
- **Parameter efficiency**: No additional linear transformations needed
- **Information mixing**: Forces interaction between content and position

#### Concatenation: $\mathbf{x}_i = [\mathbf{e}_{t_i}; \mathbf{p}_i]$

- **Information preservation**: Content and position remain separate
- **Dimension increase**: Output dimension becomes $2d$
- **Computational cost**: Requires more parameters in subsequent layers

Addition is preferred due to computational efficiency and empirical performance.

[Sinusoidal positional encoding patterns and properties — source figure](https://www.cs.umb.edu/~doggo/images/positional_encodings.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### 4.4.5 Combined Representation

The final input to the transformer is the sum of token embeddings and positional encodings:

$$
\mathbf{x}_i = \mathbf{e}_{t_i} + \mathbf{p}_i
$$

where $\mathbf{x}_i \in \mathbb{R}^d$ is the combined representation for position $i$.

#### Implementation Example (PyTorch)

Here's how positional encodings are typically implemented:

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        # Compute div_term for sinusoidal encoding
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           -(math.log(10000.0) / d_model))

        # Apply sin to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cos to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]
```

#### Mathematical Verification

Let's verify our implementation with concrete numbers for $d=4$, $pos=1$:

```python
# For d=4, position=1:
# PE[1,0] = sin(1/10000^(0/4)) = sin(1/1) = 0.8415
# PE[1,1] = cos(1/10000^(0/4)) = cos(1/1) = 0.5403
# PE[1,2] = sin(1/10000^(2/4)) = sin(1/100) = 0.0100
# PE[1,3] = cos(1/10000^(2/4)) = cos(1/100) = 0.9999

pe = PositionalEncoding(d_model=4)
result = pe.pe[0, 1, :]  # Position 1
print(result)  # tensor([0.8415, 0.5403, 0.0100, 0.9999])
```

[How positional encodings affect attention patterns — source figure](https://www.cs.umb.edu/~doggo/images/position_attention_patterns.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

---

## 4.5 Token Flow Through Transformer Architecture

Now that we understand how tokens are represented, let's trace their journey through a transformer layer.

### Mathematical Flow

For a sequence of tokens $[t_1, t_2, \ldots, t_n]$, the processing flow is:

1. **Input Preparation:**

   $$
   \mathbf{X} = [\mathbf{e}_{t_1} + \mathbf{p}_1, \mathbf{e}_{t_2} + \mathbf{p}_2, \ldots, \mathbf{e}_{t_n} + \mathbf{p}_n]^T
   $$

    where $\mathbf{X} \in \mathbb{R}^{n \times d}$

2. **Multi-Head Self-Attention:**

   $$
   \mathbf{Q} = \mathbf{X}\mathbf{W}^Q, \quad \mathbf{K} = \mathbf{X}\mathbf{W}^K, \quad \mathbf{V} = \mathbf{X}\mathbf{W}^V
   $$

   $$
   \text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}
   $$

3. **First Residual Connection + Layer Norm:**

   $$
   \mathbf{X}' = \text{LayerNorm}(\mathbf{X} + \text{Attention}(\mathbf{X}))
   $$

4. **Feed-Forward Network:**

   $$
   \text{FFN}(\mathbf{x}) = \max(0, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2
   $$

5. **Second Residual Connection + Layer Norm:**

   $$
   \mathbf{X}'' = \text{LayerNorm}(\mathbf{X}' + \text{FFN}(\mathbf{X}'))
   $$

[Token flow through transformer architecture — source figure](https://www.cs.umb.edu/~doggo/images/token_flow_transformer.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Attention Computation Details

The attention mechanism operates on token representations to compute context-aware representations:

[Detailed attention computation matrices — source figure](https://www.cs.umb.edu/~doggo/images/attention_computation_details.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Each step preserves the sequence length and embedding dimension, allowing tokens to exchange information while maintaining their individual representations.

---

## 4.6 The Embedding Space: Geometry of Meaning

The embedding space is where semantic relationships are encoded through vector geometry.

### 4.6.1 Vector Space Properties

The embedding space $\mathbb{R}^d$ has several important properties:

#### 1. Cosine Similarity: Measuring Semantic Closeness

Cosine similarity measures the angle between vectors, ignoring magnitude:

$$
\text{similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{|\mathbf{u}||\mathbf{v}|} = \cos(\theta)
$$

**Concrete Example:** Let's compute similarity between word embeddings:

- $\vec{cat} = [0.2, -0.1, 0.8]$, $|\vec{cat}| = \sqrt{0.04 + 0.01 + 0.64} = 0.831$
- $\vec{dog} = [0.1, -0.3, 0.7]$, $|\vec{dog}| = \sqrt{0.01 + 0.09 + 0.49} = 0.767$

$$
\text{similarity}(\vec{cat}, \vec{dog}) = \frac{0.2 \times 0.1 + (-0.1) \times (-0.3) + 0.8 \times 0.7}{0.831 \times 0.767} = \frac{0.61}{0.637} = 0.958
$$

This high similarity (≈0.96) indicates that "cat" and "dog" are semantically related.

#### 2. Distance Metrics

Different distance measures capture different aspects of similarity:

| Metric | Formula | Interpretation |
| --- | --- | --- |
| Euclidean | $\Vert \mathbf{u} - \mathbf{v}\Vert _2$ | Geometric distance, affected by magnitude |
| Cosine | $1 - \frac{\mathbf{u} \cdot \mathbf{v}}{\vert \mathbf{u}\vert \vert \mathbf{v}\vert }$ | Angular distance, magnitude-invariant |
| Manhattan | $\Vert \mathbf{u} - \mathbf{v}\Vert _1$ | Sum of absolute differences |

#### 3. Clustering and Semantic Neighborhoods

Semantically related tokens form clusters in embedding space:

- **Animals**: cat, dog, bird, fish, horse
- **Colors**: red, blue, green, yellow, purple
- **Actions**: run, jump, walk, swim, fly
- **Numbers**: one, two, three, four, five

**Mathematical Characterization:** A cluster can be defined as a set of vectors where intra-cluster similarity is high:

$$
\mathcal{C} = \{\mathbf{v}_i : \text{similarity}(\mathbf{v}_i, \mathbf{c}) > \tau\}
$$

where $\mathbf{c}$ is the cluster centroid and $\tau$ is a similarity threshold.

#### 4. Linear Relationships and Analogies

Vector arithmetic captures semantic relationships:

**Classic Example:**

$$
\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}
$$

**Mathematical Interpretation:** The vector $\vec{king} - \vec{man}$ captures the "royalty" direction in embedding space. Adding $\vec{woman}$ translates this to the female royal equivalent.

**More Examples:**

- $\vec{france} - \vec{paris} \approx \vec{germany} - \vec{berlin}$ (capital cities)
- $\vec{running} - \vec{run} \approx \vec{swimming} - \vec{swim}$ (verb forms)
- $\vec{bigger} - \vec{big} \approx \vec{smaller} - \vec{small}$ (comparative forms)

### 4.6.2 Dimensionality and Capacity

The embedding dimension $d$ critically affects model performance:

#### Theoretical Capacity

The number of distinguishable directions in $d$-dimensional space scales exponentially with $d$:

$$
\text{Capacity} \approx 2^d \text{ (binary distinctions)}
$$

However, practical constraints limit this:

- **Training data**: Limited examples for each token
- **Optimization**: SGD may not find optimal representations
- **Generalization**: Over-parameterization can hurt performance

#### Empirical Dimension Choices

| Model | Embedding Dim | Vocabulary Size | Parameters (Embedding) |
| --- | --- | --- | --- |
| BERT-base | 768 | 30,522 | 23.4M |
| GPT-2 | 768 | 50,257 | 38.6M |
| GPT-3 | 12,288 | 50,257 | 617.8M |
| T5-base | 768 | 32,128 | 24.7M |

#### Dimension-Performance Trade-offs

Empirical studies show diminishing returns beyond certain dimensions:

- **d = 50-100**: Captures basic semantic relationships
- **d = 200-500**: Good for most NLP tasks
- **d = 768-1024**: Standard for large models
- **d &gt; 2048**: Marginal improvements, high computational cost

---

## 4.7 Special Tokens and Their Roles

Special tokens serve specific architectural and functional purposes in transformer models.

### 4.7.1 Core Special Tokens

Special tokens are reserved vocabulary entries with specific architectural functions:

| Token | Purpose | Token ID | Mathematical Role |
| --- | --- | --- | --- |
| `[CLS]` | Classification | 101 | Sequence-level representation aggregator |
| `[SEP]` | Separator | 102 | Sequence boundary marker |
| `[PAD]` | Padding | 0 | Sequence length normalization |
| `[MASK]` | Masking | 103 | Training target for MLM |
| `[UNK]` | Unknown | 100 | Out-of-vocabulary handling |

### 4.7.2 Detailed Token Analysis

#### [CLS] Token: Classification and Aggregation

The [CLS] token serves as a global sequence representation aggregator:

**Mathematical Function:**

- **Input**: Receives positional encoding for position 0
- **Processing**: Attends to all other tokens through self-attention
- **Output**: Final hidden state $\mathbf{h}_{[CLS]}$ represents entire sequence

**Attention Pattern:** The [CLS] token typically shows broad attention across all content tokens:

$$
\alpha_{[CLS],j} = \text{softmax}\left(\frac{\mathbf{q}_{[CLS]} \mathbf{k}_j^T}{\sqrt{d_k}}\right)
$$

**Usage in Classification:**

$$
P(\text{class}) = \text{softmax}(\mathbf{W}_c \mathbf{h}_{[CLS]} + \mathbf{b}_c)
$$

#### [SEP] Token: Sequence Separation

The [SEP] token marks boundaries between different segments:

**In Sentence Pairs:**

```text
[CLS] The cat is sleeping [SEP] It looks peaceful [SEP]
```

**Attention Characteristics:**

- **Minimal self-attention**: Low attention weights to other tokens
- **Boundary effect**: Creates attention barriers between segments
- **Segment embeddings**: Often combined with learned segment embeddings

#### [PAD] Token: Batch Processing

The [PAD] token enables efficient batch processing of variable-length sequences:

**Masking Mechanism:**

$$
\text{Attention}_{ij} = \begin{cases}
									\text{softmax}(\mathbf{q}_i \mathbf{k}_j^T / \sqrt{d_k}) & \text{if } j \neq [PAD] \\
									0 & \text{if } j = [PAD]
									\end{cases}
$$

**Implementation:**

```python
# Create attention mask for padding
def create_padding_mask(input_ids, pad_token_id=0):
    return (input_ids != pad_token_id).float()

# Apply mask in attention computation
attention_scores = attention_scores.masked_fill(
    ~attention_mask.bool(), float('-inf')
)
```

#### [MASK] Token: Masked Language Modeling

The [MASK] token is central to BERT's pre-training objective:

**Training Objective:**

$$
\mathcal{L}_{MLM} = -\sum_{i \in \mathcal{M}} \log P(t_i | \mathbf{h}_i)
$$

where $\mathcal{M}$ is the set of masked positions and $t_i$ is the original token.

**Prediction Head:**

$$
P(t | \mathbf{h}_{[MASK]}) = \text{softmax}(\mathbf{W}_v \mathbf{h}_{[MASK]} + \mathbf{b}_v)
$$

**Masking Strategy (BERT):**

- **80%**: Replace with [MASK]
- **10%**: Replace with random token
- **10%**: Keep original token

#### [UNK] Token: Out-of-Vocabulary Handling

The [UNK] token handles words not present in the vocabulary:

**Subword Tokenization Impact:** Modern tokenizers reduce [UNK] usage:

- **Word-level**: High [UNK] rate (5-10%)
- **Subword-level**: Low [UNK] rate (&lt;1%)
- **Character-level**: No [UNK] tokens

[Special tokens overview and usage patterns — source figure](https://www.cs.umb.edu/~doggo/images/special_tokens.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Special Token Behavior in Attention

Special tokens exhibit distinct attention patterns:

1. **[CLS] Token**: Attends to all content tokens to aggregate sequence information
2. **[SEP] Token**: Minimal attention, serves as boundary marker
3. **[PAD] Token**: Zero attention (masked out)

[Token interaction patterns in attention — source figure](https://www.cs.umb.edu/~doggo/images/token_interaction_patterns.png)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/tokens-and-embeddings.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

### Sequence Processing Examples

Different tasks use special tokens differently:

#### Classification

```text
[CLS] This movie is great [SEP]
```

The [CLS] token's final representation is used for classification.

#### Natural Language Inference

```text
[CLS] A dog runs [SEP] An animal moves [SEP]
```

Two sequences separated by [SEP] tokens for premise-hypothesis comparison.

#### Masked Language Modeling

```text
[CLS] The [MASK] is red [SEP]
```

The model predicts the masked token based on context.

---

## 4.8 Bridging to Practical Implementation

This chapter provides the mathematical foundation that bridges our conceptual understanding from previous chapters to practical implementation details.

### Connection to Attention Mechanisms (Chapter 3)

The attention patterns we studied in Chapter 3 operate on the token representations we've explored here:

- **Query vectors** come from token embeddings: $\mathbf{q}_i = \mathbf{x}_i \mathbf{W}^Q$
- **Key vectors** determine what to attend to: $\mathbf{k}_j = \mathbf{x}_j \mathbf{W}^K$
- **Value vectors** carry the information: $\mathbf{v}_j = \mathbf{x}_j \mathbf{W}^V$

### Preview of Models and Tokenizers (Chapter 5)

Chapter 5 will show how these mathematical concepts are implemented in practice:

- **Loading embeddings** from pre-trained models
- **Tokenization strategies** for building vocabularies
- **Handling special tokens** in different frameworks
- **Custom tokenizers** for domain-specific applications

### End-to-End Mathematical Pipeline

The complete flow from text to transformer output:

1. **Tokenization:** Text → Token IDs
2. **Embedding:** Token IDs → Dense vectors
3. **Positional Encoding:** Add position information
4. **Transformer Layers:** Attention + FFN processing
5. **Output:** Context-aware representations

---

## Key Mathematical Insights

This chapter revealed several crucial insights about token representation:

1. **Discrete to Continuous**: Embeddings transform discrete symbols into continuous vectors that neural networks can process
2. **Geometry Encodes Semantics**: Vector relationships in embedding space reflect linguistic relationships
3. **Position is Learned Additively**: Positional encodings are added to token embeddings, allowing both content and position information
4. **Special Tokens Enable Architecture**: Tokens like [CLS] and [SEP] serve specific computational purposes
5. **Attention Operates on Representations**: The attention mechanisms from Chapter 3 work on the combined token + position representations

### Mathematical Formulas Summary

#### Core Equations

**Token Embedding:** $\mathbf{e}_t = \mathbf{E}[t]$ where $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$

**Positional Encoding:** $PE_{(pos,2i)} = \sin(pos/10000^{2i/d})$

**Combined Input:** $\mathbf{x}_i = \mathbf{e}_{t_i} + \mathbf{p}_i$

**Attention:** $\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})\mathbf{V}$

**Layer Output:** $\mathbf{X}_{out} = \text{LayerNorm}(\mathbf{X} + \text{FFN}(\text{LayerNorm}(\mathbf{X} + \text{Attention}(\mathbf{X}))))$

With this mathematical foundation, you're now ready to understand how these concepts are implemented in practice with real models and tokenizers in Chapter 5.

---

*Migration and license: Reformatted from the original HTML article into Markdown, with local course links and figure-source notices. Shared navigation and decorative placeholders are omitted. The [Getting Started introduction](/courses/llm-inference/getting-started/#license) states that this tutorial is open sourced under the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). This does not grant rights to third-party figures; individual figure notices apply.*
