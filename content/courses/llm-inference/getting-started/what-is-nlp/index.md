---
title: "Chapter 1: Natural Language Processing"
linkTitle: "Natural Language Processing"
type: docs
summary: "How did language models go from counting nearby words to representing a word differently in each sentence?"
weight: 1
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Natural language processing (NLP) studies how computers analyze and generate human language. A spelling corrector, a translation system and a chatbot all need to decide which words fit the surrounding context.

We’ll follow a question that keeps coming up in language modeling: how much can you learn about a word from its neighbors? The answer helps explain the move from counting word sequences to computing a new representation for each occurrence of a word.

---

## 1.1 Rules and examples {#11-history-of-natural-language-processing-development}

Two overlapping traditions shaped NLP. One begins with rules for sentences. The other begins with examples of how people use language.

**Writing rules by hand**

From the 1950s through the 1970s, researchers built parsers and translation systems around hand-written rules. A rule could capture familiar constructions, but everyday ambiguity was harder to handle.

Formal grammars offered a precise way to describe which sequences a parser should accept. They were especially useful for programming languages, where the designer could specify the syntax.

![Portrait of Noam Chomsky](chomsky.jpg)

*Figure 1-1 Noam Chomsky. [Source](https://www.cs.umb.edu/~doggo/images/chomsky.jpg).*

Consider “I saw the person with the telescope.” Was I using the telescope, or was the other person carrying it? Both readings fit the grammar. Choosing between them often requires more context.

**Learning from examples**

A statistical model can compare readings by looking at how often similar patterns occur in data. The system need not reproduce every step a human reader takes.

![A bird and an airplane contrast imitation with engineering, alongside a dictionary and a language-processing robot](computer_learn_language.jpg)

*Figure 1-2 Does processing language require understanding language? [Source](https://www.cs.umb.edu/~doggo/images/computer_learn_language.jpg).*

In the 1970s, researchers used probabilistic sequence models such as hidden Markov models for tasks including speech recognition. The same basic idea helps assign a part of speech to each word. Parsing a sentence into a tree or changing word order during translation calls for additional structure.

As larger text collections and faster computers became available, statistical approaches spread to parsing and translation. Researchers could estimate how likely a translation was by comparing examples of aligned text in two languages.

![Portrait of Geoffrey Hinton](hinton.jpg)

*Figure 1-3 Geoffrey Hinton. [Source](https://www.cs.umb.edu/~doggo/images/hinton.jpg).*

In 2006, Hinton and colleagues showed how to train deep belief networks one layer at a time. Better optimization, more data and faster hardware also made older architectures such as the long short-term memory network (LSTM), proposed in 1997, practical for larger tasks.

> **Extension**
>
> On May 8, 2024, Sepp Hochreiter announced xLSTM, a revision of the LSTM architecture. The paper lists NXAI among the authors’ affiliations. Sepp Hochreiter stated: "With xLSTM, we have narrowed the gap with existing state-of-the-art large language models. With NXAI, we have begun building Europe's own large language model."

Convolutional neural networks (CNNs) learned to pick out local patterns in text. In 2017, the Transformer showed how to build an encoder and decoder around attention, without recurrence or convolution.

A question cuts across these approaches: given the first few words of a sentence, which word is likely to come next?

---

## 1.2 How language models use context {#12-history-of-statistical-language-model-development}

A statistical language model assigns probabilities to sequences of words. A sentence can be perfectly grammatical and still be unlikely, so a probability is not a judgment about whether the sentence makes sense.

### Statistical Language Models

In the 1970s, Frederick Jelinek and colleagues at IBM used statistical models for speech recognition. If two phrases sounded alike, a model of word sequences could help choose between them.

![Portrait of Frederick Jelinek](jelinek.jpg)

*Figure 1-4 Frederick Jelinek. [Source](https://www.cs.umb.edu/~doggo/images/jelinek.jpg).*

One way to compare possible sentences is to estimate the probability $P(S)$ of each word sequence $S = (w_1, w_2, ..., w_n)$. The chain rule gives:

$$
P(S) = P(w_1, w_2, ..., w_n) = P(w_1)P(w_2|w_1)P(w_3|w_1, w_2)...P(w_n|w_1, w_2, ..., w_{n-1}) \tag{1.1}
$$

The chain rule uses the entire history before each word. But how often have we seen that exact history? To estimate the probability from a limited sample, an $N$-gram model keeps just the most recent $N-1$ words:

$$
P(w_i|w_1, w_2, ..., w_{i-1}) = P(w_i|w_{i-N+1}, w_{i-N+2}, ..., w_{i-1})
$$

An $N$-gram model makes a **Markov assumption**: it uses only the previous $N-1$ words to predict the next. A unigram ignores context. A bigram conditions on one word, and a trigram on two. As $N$ grows, many possible histories become too rare to estimate reliably from counts.

> **Extension**
>
> A name in the first paragraph may explain a pronoun in the third. Increasing $N$ helps only if the name falls inside that window. LSTMs and Transformers offer other ways to draw on earlier text.

### NNLM Model

In 2003, Bengio and colleagues described a neural network language model (NNLM). Instead of keeping a separate count for every context, it learns a vector for each word and shares parameters across contexts.

![Portrait of Yoshua Bengio](bengio.jpg)

*Figure 1-5 Yoshua Bengio. [Source](https://www.cs.umb.edu/~doggo/images/bengio.jpg).*

The model in Figure 1-6 still uses the preceding $N-1$ words to predict the next one.

![NNLM looks up context-word embeddings, passes them through a hidden layer and predicts the next word with softmax](nnlm.jpg)

*Figure 1-6 Structure of Neural Network Language Model (NNLM). [Source](https://www.cs.umb.edu/~doggo/images/nnlm.jpg).*

Specifically, the NNLM model first queries the vocabulary $C$ to obtain the word vectors $C(w_{t-n+1}), ..., C(w_{t-2}), C(w_{t-1})$ corresponding to the previous $N-1$ words, then concatenates these word vectors and inputs them into a hidden layer with activation functions, predicting the probability of the current word through the Softmax function. Notably, the vocabulary matrix $C$ containing all word vectors is also a parameter of the model that needs to be learned. Therefore, the NNLM model can not only predict the current word based on context but also provide word embeddings for all words.

### Word2Vec Model

Word2Vec, introduced in 2013, uses a prediction task to learn word vectors that you can reuse in other models.

Figure 1-7 compares its two training objectives, continuous bag of words (CBOW) and skip-gram.

![CBOW predicts a word from its surrounding words, while Skip-gram predicts surrounding words from a center word](word2vec.jpg)

*Figure 1-7 Training methods of Word2Vec model. [Source](https://www.cs.umb.edu/~doggo/images/word2vec.jpg).*

CBOW uses surrounding words $w(t-2), w(t-1), w(t+1), w(t+2)$ to predict the current word $w(t)$, while Skip-gram does the opposite, using the current word $w(t)$ to predict its surrounding words.

Unlike the preceding NNLM example, CBOW can use words that come after the missing word. The goal here is to learn a useful representation, not to generate a sentence from left to right.

Consider the word “apple.” A static Word2Vec embedding assigns one vector to a vocabulary entry even when it has several meanings. That ambiguity is called **polysemy**.

![Portrait of David Yarowsky](yarowsky.jpg)

*Figure 1-8 David Yarowsky. [Source](https://www.cs.umb.edu/~doggo/images/yarowsky.jpg).*

Nearby words help distinguish meanings. “Banana” and “supermarket” suggest the fruit, while “phone” and “computer” suggest the company.

![Fruit, supermarket and banana distinguish apple as a fruit, while phone, tablet and company distinguish Apple Inc.](polysemy_problem.jpg)

*Figure 1-9 Using mutual information to solve the polysemy problem. [Source](https://www.cs.umb.edu/~doggo/images/polysemy_problem.jpg).*

These are clues, not rules. In “I bought an apple and a phone,” the word “phone” alone would be a poor guide.

> **Extension**
>
> Claude Shannon introduced entropy in “A Mathematical Theory of Communication” in 1948. A related quantity, mutual information, measures how much knowing one variable reduces uncertainty about another.

One way to add context is to feed the static word vectors into an LSTM or CNN. The vector at the input stays the same, but the network’s output for that word changes with the sentence.

### ELMo Model

ELMo (Embeddings from Language Models, 2018) uses the surrounding sentence to produce a different representation for each occurrence of a word.

ELMo first trains a bidirectional language model. For each word in a new sentence it combines representations from different layers, so the same word can receive a different vector in a different context. Figure 1-10 shows the two-layer bidirectional LSTM.

![ELMo combines two-layer forward and backward LSTM representations to produce contextual word vectors](elmo.jpg)

*Figure 1-10 Structure of ELMo model. [Source](https://www.cs.umb.edu/~doggo/images/elmo.jpg).*

The original ELMo uses two LSTM layers in each direction. Lower layers tend to capture more syntactic information, while higher layers often capture more about meaning. A downstream task can learn how to weight the layers.

ELMo builds its forward and backward representations separately with LSTMs. A Transformer encoder can let a token attend to both sides of the sentence within the same layer.

The original GPT uses a Transformer decoder. At each position it can use only the text so far. That fits next-token prediction, but it means the representation at an ambiguous word cannot use a clue later in the sentence.

### BERT Model

BERT (Bidirectional Encoder Representations from Transformers) appeared in 2018. The original paper reported new best results on 11 NLP tasks.

BERT uses a Transformer encoder that can attend to both sides of a token. GPT uses a causal decoder. Both can transfer knowledge from pretraining to another task. For example, a classifier can learn to predict a label from BERT’s representation of a sentence.

![BERT uses bidirectional Transformer layers so each token representation can incorporate all input positions](bert.jpg)

*Figure 1-11 Structure of BERT model. [Source](https://www.cs.umb.edu/~doggo/images/bert.jpg).*

If you hide “apple” in a finished sentence, BERT can use the words after the gap. If you’re writing the sentence one token at a time, those words don’t exist yet.

Later work explored different pretraining tasks and parameter choices in models such as MASS, ALBERT and RoBERTa. Microsoft’s UniLM asks a particularly useful question: how much can we change by changing the attention mask alone?

![UniLM shares Transformer parameters across bidirectional, left-to-right and sequence-to-sequence language models using different attention masks](unilm.jpg)

*Figure 1-12 Structure of UNILM model. [Source](https://www.cs.umb.edu/~doggo/images/unilm.jpg).*

Figure 1-12 shows how UniLM changes the mask to let the same Transformer read in both directions, predict from the left or generate a target from a source sequence.

### Large Language Models

Model size also affects what a model can learn from examples in a prompt. GPT-3 (175 billion parameters) showed stronger few-shot results on a range of tasks than earlier models such as GPT-2 (1.5 billion). The size of the gain depends on the task.

![Timeline of large language model releases from T5 in 2019 through ChatGPT, LLaMA and GPT-4 in 2023](timeline_of_llm.jpg)

*Figure 1-13 Some large language models released in recent years (10B scale and above). [Source](https://www.cs.umb.edu/~doggo/images/timeline_of_llm.jpg).*

Figure 1-13 puts several releases on a timeline. The models differ in training data and objectives as well as size.

OpenAI released ChatGPT on November 30, 2022. A chat interface lets a reader ask a follow-up question. To answer it, the model needs access to the relevant parts of the earlier conversation.

Here are a few examples. The numbers refer to particular releases, not every model in a family.

- Flan-T5 (11B) applies instruction tuning across many tasks, including prompts with worked reasoning examples.
- CodeGen and CodeGen2 (11B) generate source code autoregressively.
- mT0 (13B) uses multilingual prompts for instruction tuning.
- Baichuan and Baichuan-2 (7B) support Chinese and English.
- PanGu-α (13B) is a Chinese language model from Huawei.
- Qwen (72B) is part of Alibaba’s multilingual family, which includes models for code, mathematics and visual inputs.
- LLaMA (65B) and Llama 2 provided starting points for further training. Figure 1-14 shows examples from the LLaMA family, including Alpaca and Vicuna.
- Mixtral (46.7B) uses a sparse mixture of experts. Each token activates only part of the model, so total parameter count alone tells you little about the work per token.

![LLaMA family tree traces continued pre-training, instruction tuning and multimodal descendants through model and data inheritance](llama_family.jpg)

*Figure 1-14 LLaMA Model Family. [Source](https://www.cs.umb.edu/~doggo/images/llama_family.jpg).*

Other families include large research models and smaller models designed for chat:

- OPT (175B) and its instruction-tuned relative OPT-IML let researchers study training and adaptation at scale.
- BLOOM and BLOOMZ (176B) support research on how language models generalize across languages.
- GLM includes bilingual chat models such as ChatGLM2-6B, which supports quantization and a 32K context window.

> **Related**
>
> **Prompting** means giving a model instructions or examples as input. **Instruction tuning** changes the model’s weights by training it on examples of instructions and responses.

You can also use a hosted model through an API instead of running it locally. For example, OpenAI has offered GPT-3.5 and GPT-4 through its API. Availability and fine-tuning options depend on the model and provider.

---

## 1.3 Summary

Return to “apple.” An $N$-gram model uses a fixed window of preceding words. Word2Vec learns a reusable vector for the word. A contextual model builds a representation for this particular sentence. In the [next chapter](/courses/llm-inference/getting-started/transformer-models/), we’ll see how a Transformer decides which positions can share information.

## References

[1] Jun Wu. 2014. The Beauty of Mathematics (Second Edition). Posts and Telecommunications Press\
 [2] Zhihua Zhou. 2016. Machine Learning. Tsinghua University Press\
 [3] Junlin Zhang. From Word Embedding to Bert Model: The Development History of Pre-training Technology in Natural Language Processing\
 [4] Xin Zhao et al. A Survey of Large Language Models

---

*Source and credits: [Original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). Figures are credited to their original sources. Third-party rights remain with their owners. The [tutorial's license](/courses/llm-inference/getting-started/#license), [Apache 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt), does not relicense third-party figures.*
