---
title: "Chapter 1: Natural Language Processing"
linkTitle: "Natural Language Processing"
type: docs
weight: 1
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors:
  - me
---

Original article: [LLM Inference Wiki](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html).

Natural language processing (NLP) studies how computers analyze and generate human language. A spelling corrector, a translation system and a chatbot all need to decide which words fit the surrounding context.

We’ll follow a question that keeps coming up in language modeling: how much can you learn about a word from its neighbors? The answer helps explain the move from counting word sequences to computing a new representation for each occurrence of a word.

---

## 1.1 History of Natural Language Processing Development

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
>
>
> On May 8, 2024, Sepp Hochreiter announced xLSTM, a revision of the LSTM architecture. The paper lists NXAI among the authors’ affiliations. Sepp Hochreiter stated: "With xLSTM, we have narrowed the gap with existing state-of-the-art large language models. With NXAI, we have begun building Europe's own large language model."

As more and more researchers turned their attention to deep learning methods, models such as Convolutional Neural Networks (CNN) were widely applied to various natural language processing tasks. In 2017, Google proposed the Attention mechanism, and the Transformer structure proposed in the paper led the development of subsequent neural network language models.

Thanks to abandoning the idea of having computers simply imitate humans, natural language processing research flourished during this stage. Today, it can be said that no one questions the feasibility of statistical methods in natural language processing anymore.

---

## 1.2 History of Statistical Language Model Development

To enable computers to process natural language, we first need to establish mathematical models for natural language. Such models are called "statistical language models," whose core idea is to determine whether a text sequence constitutes a meaningful sentence that humans can understand. This problem troubled the academic community for many years.

### Statistical Language Models

Before the 1970s, researchers tried to establish language models from the perspective of whether text sequences conformed to grammar and whether their meanings were correct. Eventually, as the number of manually written rules increased and became more complex, research on language models reached a bottleneck. It wasn't until the mid-1970s that Jelinek from IBM Laboratory changed his approach to study speech recognition problems and solved this problem with a simple statistical model.

![Portrait of Frederick Jelinek](jelinek.jpg)

*Figure 1-4 Frederick Jelinek. [Source](https://www.cs.umb.edu/~doggo/images/jelinek.jpg).*

One way to compare possible sentences is to estimate the probability $P(S)$ of each word sequence $S = (w_1, w_2, ..., w_n)$. The chain rule gives:

$$
P(S) = P(w_1, w_2, ..., w_n) = P(w_1)P(w_2|w_1)P(w_3|w_1, w_2)...P(w_n|w_1, w_2, ..., w_{n-1}) \tag{1.1}
$$

Here, the probability of word $w_n$ appearing depends on all words that appear before it in the sentence (theoretically, words appearing after it could also be introduced). However, as text length increases, the conditional probability $P(w_n|w_1, w_2, ..., w_{n-1})$ becomes increasingly difficult to calculate. Therefore, in practical calculations, it is assumed that each word $w_i$ is only related to the $N-1$ words before it, namely:

$$
P(w_i|w_1, w_2, ..., w_{i-1}) = P(w_i|w_{i-N+1}, w_{i-N+2}, ..., w_{i-1})
$$

An $N$-gram model makes a **Markov assumption**: it uses only the previous $N-1$ words to predict the next. A unigram ignores context. A bigram conditions on one word, and a trigram on two. As $N$ grows, many possible histories become too rare to estimate reliably from counts.

> **Extension**
>
>
>
> Even using trigram, quadgram, or even higher-order language models still cannot cover all language phenomena. In natural language, the correlation between contexts may span very large distances, such as from one paragraph to another, which the Markov assumption cannot solve. At this point, models such as LSTM and Transformer are needed to capture long-distance dependencies between words.

### NNLM Model

In 2003, Bengio proposed the Neural Network Language Model (NNLM). Unfortunately, it was born at the wrong time. Since neural networks were not favored at that time, the NNLM model did not attract much attention for the next decade.

![Portrait of Yoshua Bengio](bengio.jpg)

*Figure 1-5 Yoshua Bengio. [Source](https://www.cs.umb.edu/~doggo/images/bengio.jpg).*

It wasn't until 2013, as more and more researchers used deep learning models to process natural language, that the NNLM model was rediscovered and became a classic example of using neural networks to model language. The NNLM model's approach is consistent with statistical language models, predicting the current word by inputting the $N-1$ words before it. The model structure is shown in Figure 1-6.

![NNLM looks up context-word embeddings, passes them through a hidden layer and predicts the next word with softmax](nnlm.jpg)

*Figure 1-6 Structure of Neural Network Language Model (NNLM). [Source](https://www.cs.umb.edu/~doggo/images/nnlm.jpg).*

Specifically, the NNLM model first queries the vocabulary $C$ to obtain the word vectors $C(w_{t-n+1}), ..., C(w_{t-2}), C(w_{t-1})$ corresponding to the previous $N-1$ words, then concatenates these word vectors and inputs them into a hidden layer with activation functions, predicting the probability of the current word through the Softmax function. Notably, the vocabulary matrix $C$ containing all word vectors is also a parameter of the model that needs to be learned. Therefore, the NNLM model can not only predict the current word based on context but also provide word embeddings for all words.

### Word2Vec Model

What truly brought neural network language models to prominence was the Word2Vec model proposed by Google in 2013. The word vectors provided by the Word2Vec model were the standard configuration for natural language processing methods for a long time, and even the later Glove model could not overshadow its brilliance.

The model structure of Word2Vec is basically consistent with NNLM, but the training methods are different, divided into CBOW (Continuous Bag-of-Words) and Skip-gram, as shown in Figure 1-7.

![CBOW predicts a word from its surrounding words, while Skip-gram predicts surrounding words from a center word](word2vec.jpg)

*Figure 1-7 Training methods of Word2Vec model. [Source](https://www.cs.umb.edu/~doggo/images/word2vec.jpg).*

CBOW uses surrounding words $w(t-2), w(t-1), w(t+1), w(t+2)$ to predict the current word $w(t)$, while Skip-gram does the opposite, using the current word $w(t)$ to predict its surrounding words.

As can be seen, unlike the NNLM model strictly designed according to the statistical language model structure, the Word2Vec model is more flexible in structure, and the training objectives are more focused on obtaining word vectors. In particular, the CBOW training method, which predicts the current word through both context and following text, breaks the fixed thinking of language models "only predicting the current word through context," laying the foundation for the development of a series of subsequent neural network language models.

Consider the word “apple.” A static Word2Vec embedding assigns one vector to a vocabulary entry even when it has several meanings. That ambiguity is called **polysemy**.

![Portrait of David Yarowsky](yarowsky.jpg)

*Figure 1-8 David Yarowsky. [Source](https://www.cs.umb.edu/~doggo/images/yarowsky.jpg).*

Nearby words help distinguish meanings. “Banana” and “supermarket” suggest the fruit, while “phone” and “computer” suggest the company.

![Fruit, supermarket and banana distinguish apple as a fruit, while phone, tablet and company distinguish Apple Inc.](polysemy_problem.jpg)

*Figure 1-9 Using mutual information to solve the polysemy problem. [Source](https://www.cs.umb.edu/~doggo/images/polysemy_problem.jpg).*

Therefore, when determining what semantics a polysemous word expresses, you only need to see which semantic corresponding set has more words appearing in the context, that is, determining semantics through context.

> **Extension**
>
>
>
> In 1948, Claude Elwood Shannon proposed the concept of "Information Entropy" in his famous paper "A Mathematical Theory of Communication," solving the problem of measuring information and quantifying the role of information. The mutual information mentioned above comes from information theory. If you are interested in this, you can read "Measurement and Role of Information: Basic Concepts of Information Theory."

Later, the standard process of natural language processing was to first use word vectors provided by the Word2Vec model as input to the model, then re-encode words in sentences through models such as LSTM and CNN combined with context to obtain word representations containing contextual information.

### ELMo Model

To better solve the polysemy problem, researchers proposed the ELMo model (Embeddings from Language Models) in 2018. Unlike the Word2Vec model, which can only provide static word vectors, the ELMo model dynamically adjusts word vectors based on context.

ELMo first trains a bidirectional language model. For each word in a new sentence it combines representations from different layers, so the same word can receive a different vector in a different context. Figure 1-10 shows the two-layer bidirectional LSTM.

![ELMo combines two-layer forward and backward LSTM representations to produce contextual word vectors](elmo.jpg)

*Figure 1-10 Structure of ELMo model. [Source](https://www.cs.umb.edu/~doggo/images/elmo.jpg).*

After training, the ELMo model not only learns word vectors but also trains a two-layer bidirectional LSTM encoder. For words in the input text, word vectors containing syntactic information can be obtained from the first layer LSTM, word vectors containing semantic information can be obtained from the second layer LSTM, and the final word vector for each word is obtained through weighted summation.

ELMo builds its forward and backward representations separately with LSTMs. A Transformer encoder can let a token attend to both sides of the sentence within the same layer.

Soon after, the GPT model, which replaced LSTM in the ELMo model with Transformer, appeared. However, the GPT model once again followed in NNLM's footsteps, only predicting through the context of words, which largely limited the model's application scenarios. For example, for tasks such as text classification and reading comprehension, not embedding the following context information of words into word vectors would waste a lot of information.

### BERT Model

At the end of 2018, with the emergence of the BERT model (Bidirectional Encoder Representations from Transformers), the development of neural network language models at this stage finally saw a master. When released, the BERT model achieved the best performance on 11 tasks.

BERT uses a Transformer encoder that can attend to both sides of a token. GPT uses a causal decoder. Both can transfer knowledge from pretraining to another task. For example, a classifier can learn to predict a label from BERT’s representation of a sentence.

![BERT uses bidirectional Transformer layers so each token representation can incorporate all input positions](bert.jpg)

*Figure 1-11 Structure of BERT model. [Source](https://www.cs.umb.edu/~doggo/images/bert.jpg).*

However, the advantages of the BERT model are also its disadvantages. Because the BERT model adopts a bidirectional language model structure, it cannot be directly used for text generation.

As can be seen, from the unnoticed NNLM model proposed in 2003 to the BERT model sweeping the field of natural language processing at the end of 2018, the development of neural network language models has also experienced ups and downs. During this period, researchers have been continuously improving on the work of their predecessors, which led to the success of the BERT model. The emergence of the BERT model was not achieved overnight. It not only borrowed from the structure and framework of models such as ELMo and GPT but also continued the idea of the CBOW training method proposed by the Word2Vec model, and can be regarded as the culmination of language model development at this stage.

After the success of the BERT model, researchers did not stop. Based on the BERT model, they proposed improved models such as MASS, ALBERT, and RoBERTa. Among them, the representative is Microsoft's UNILM model (UNIfied pretrained Language Model), which uses the MASK mechanism of the BERT model to a very high level, as shown in Figure 1-12.

![UniLM shares Transformer parameters across bidirectional, left-to-right and sequence-to-sequence language models using different attention masks](unilm.jpg)

*Figure 1-12 Structure of UNILM model. [Source](https://www.cs.umb.edu/~doggo/images/unilm.jpg).*

Specifically, the UNILM model simultaneously implements bidirectional, unidirectional, and sequence-to-sequence (Seq2Seq) language models by adding different MASK matrices to the Self-Attention mechanism in Transformer without changing the structure of the BERT model. This is an elegant solution for extending the BERT model.

### Large Language Models

In addition to optimizing model structure, researchers found that expanding model scale can also improve performance. While keeping the model structure and pre-training tasks basically unchanged, simply expanding the model scale can significantly enhance model capabilities. Especially when the scale reaches a certain level, the model even shows emergent abilities to solve complex problems it has never seen before. For example, the 175B-scale GPT-3 model only needs a few examples in the input to complete various few-shot tasks through in-context learning, which the 1.5B-scale GPT-2 model cannot do.

![Timeline of large language model releases from T5 in 2019 through ChatGPT, LLaMA and GPT-4 in 2023](timeline_of_llm.jpg)

*Figure 1-13 Some large language models released in recent years (10B scale and above). [Source](https://www.cs.umb.edu/~doggo/images/timeline_of_llm.jpg).*

After Scaling Laws were proven effective for language models, researchers continuously deepened model depth based on the Transformer structure, building many large language models, as shown in Figure 1-13.

A landmark event was OpenAI's release of ChatGPT (Chat Generative Pre-trained Transformer) for general consumers on November 30, 2022. It can remember previous chat content and truly communicate like humans, and can even write poetry, papers, copy, code, etc. After release, ChatGPT caused a huge sensation, with registered users exceeding 1 million just 5 days after launch. By the end of January 2023, the number of active ChatGPT users had exceeded 100 million, becoming the fastest-growing consumer application in history.

Below, this chapter will introduce some large language models available to developers according to model scale. First are large language models with tens of billions of parameters:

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

Then there are large language models with hundreds of billions of parameters:

- OPT (175B) and its instruction-tuned relative OPT-IML let researchers study training and adaptation at scale.
- BLOOM and BLOOMZ (176B) support research on how language models generalize across languages.
- GLM includes bilingual chat models such as ChatGLM2-6B, which supports quantization and a 32K context window.

> **Related**
>
>
>
> If you are not familiar with professional terms such as Prompting and Instruction Tuning, don't worry. This tutorial will provide detailed introductions in Chapter 13 "Prompting Sentiment Analysis" and Chapter 14 "Using Large Language Models."

For ordinary developers, a simpler way is to directly call large language model interfaces, so there's no need to set up an environment locally to deploy models. For example, through interfaces provided by OpenAI, you can call a series of GPT models such as GPT-3.5 and GPT-4, some of which also support fine-tuning through interfaces.

> **Extension**
>
>
>
> If you're interested in how to call GPT models through interfaces, you can read "ChatGPT Tutorial (Python Calling OpenAI API)."

---

## 1.3 Summary

As can be seen, the development of natural language processing has not been smooth sailing. It has also entered dead ends and stagnated. It is the unremitting efforts of generations of researchers that have enabled the field to continue to develop and achieve many impressive results. Today, pre-trained language models and large language models have been widely applied in both academia and industry, profoundly changing our lives. We need to understand that these successes were not achieved overnight but by "standing on the shoulders of giants."

## References

[1] Jun Wu. 2014. The Beauty of Mathematics (Second Edition). Posts and Telecommunications Press\
 [2] Zhihua Zhou. 2016. Machine Learning. Tsinghua University Press\
 [3] Junlin Zhang. From Word Embedding to Bert Model—The Development History of Pre-training Technology in Natural Language Processing\
 [4] Xin Zhao et al. A Survey of Large Language Models

---

*Source and credits: [Original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). Figures are credited to their original sources. Third-party rights remain with their owners. The [tutorial's license](/courses/llm-inference/getting-started/#license), [Apache 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt), does not relicense third-party figures.*
