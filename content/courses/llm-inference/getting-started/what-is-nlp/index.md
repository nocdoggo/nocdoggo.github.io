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

Original source: <https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html>.

Natural Language Processing (NLP) is a science that studies human language with the help of computer technology. Although the field has a relatively short development history, it has developed rapidly and achieved many impressive results.

Before diving into hands-on practice, I would like to briefly introduce the development history of natural language processing and the concept of Transformer models, which will greatly help in understanding the model structure later. This chapter will take you through a quick journey of the development history of natural language processing, understanding the evolution from statistical language models to large language models.

---

## 1.1 History of Natural Language Processing Development

The development of natural language processing can be roughly divided into two stages:

**Stage 1: How to understand language without understanding grammar?**

From the 1950s to the 1970s, people's understanding of natural language processing was limited to the way humans learn language. They spent more than twenty years struggling to find ways for computers to understand language, ultimately achieving nothing.

At that time, the academic community generally believed that for computers to process natural language, they must first understand language. Therefore, analyzing sentences and obtaining semantics became the primary task, which mainly relied on linguists manually summarizing grammar rules. Particularly in the 1960s, the great progress of compilers based on Chomsky Formal languages further encouraged researchers' confidence in processing natural language by summarizing grammar rules.

[Figure 1-1 Noam Chomsky — source figure](https://www.cs.umb.edu/~doggo/images/chomsky.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

However, unlike standardized and rigorous programming languages, natural language is complex and flexible, being a Context-Sensitive Grammar (CSG). Therefore, manually written grammar rules alone cannot provide coverage, and as the number of rules increases and becomes more complex, there may be contradictions between rules. Therefore, research in natural language processing during this stage can be said to have entered a dead end.

**Stage 2: As long as you see enough, you can process language**

Just as humans created airplanes through aerodynamics rather than simply imitating birds, computers may not necessarily need to understand language to process natural language.

[Figure 1-2 Does processing language require understanding language? — source figure](https://www.cs.umb.edu/~doggo/images/computer_learn_language.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

In the 1970s, with the introduction of statistical linguistics, natural language processing methods based on mathematical models and statistical methods began to emerge. The representative method at that time was "communication system plus hidden Markov model," whose input and output were one-dimensional symbol sequences that maintained the original order, capable of handling tasks such as speech recognition and part-of-speech analysis. However, this method was helpless when facing syntactic analysis tasks with two-dimensional tree structure outputs and machine translation tasks where symbol order changes significantly.

Since the 1980s, with the improvement of hardware computing power and the emergence of massive internet data, more and more statistical machine learning methods have been applied to the field of natural language processing. For example, some researchers introduced statistical models based on directed graphs to handle complex syntactic analysis tasks. In 2005, Google's statistical method-based translation system comprehensively surpassed the rule-based SysTran system.

[Figure 1-3 Geoffrey Hinton — source figure](https://www.cs.umb.edu/~doggo/images/hinton.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

In 2006, as Hinton proved that Deep Belief Networks (DBN) could be effectively trained through layer-by-layer pre-training strategies, deep learning methods based on neural networks and back propagation algorithms began to rise. Many neural network models that were previously ignored due to lack of data, computing power, and effective optimization methods were revived. For example, the Long Short Term Memory (LSTM) model proposed in 1997 shone brilliantly in many tasks after being re-enabled.

> **Extension**
>
>
>
> Even in today's era where Transformer models almost "dominate," LSTM models still hold a place. On May 8, 2024, Sepp Hochreiter, the proposer and founder of LSTM, announced an improved version of the LSTM model—xLSTM, which has been significantly improved in performance and scalability. The paper's affiliated institutions also include a company called NXAI. Sepp Hochreiter stated: "With xLSTM, we have narrowed the gap with existing state-of-the-art large language models. With NXAI, we have begun building Europe's own large language model."

As more and more researchers turned their attention to deep learning methods, models such as Convolutional Neural Networks (CNN) were widely applied to various natural language processing tasks. In 2017, Google proposed the Attention mechanism, and the Transformer structure proposed in the paper led the development of subsequent neural network language models.

Thanks to abandoning the idea of having computers simply imitate humans, natural language processing research flourished during this stage. Today, it can be said that no one questions the feasibility of statistical methods in natural language processing anymore.

---

## 1.2 History of Statistical Language Model Development

To enable computers to process natural language, we first need to establish mathematical models for natural language. Such models are called "statistical language models," whose core idea is to determine whether a text sequence constitutes a meaningful sentence that humans can understand. This problem troubled the academic community for many years.

### Statistical Language Models

Before the 1970s, researchers tried to establish language models from the perspective of whether text sequences conformed to grammar and whether their meanings were correct. Eventually, as the number of manually written rules increased and became more complex, research on language models reached a bottleneck. It wasn't until the mid-1970s that Jelinek from IBM Laboratory changed his approach to study speech recognition problems and solved this problem with a simple statistical model.

[Figure 1-4 Frederick Jelinek — source figure](https://www.cs.umb.edu/~doggo/images/jelinek.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Jelinek's idea was to determine whether a text sequence $w_1, w_2, ..., w_n$ is reasonable by calculating the probability $P(S)$ of this sentence $S$ appearing—the greater the probability of appearing, the more reasonable the sentence:

$$
P(S) = P(w_1, w_2, ..., w_n) = P(w_1)P(w_2|w_1)P(w_3|w_1, w_2)...P(w_n|w_1, w_2, ..., w_{n-1}) \tag{1.1}
$$

Here, the probability of word $w_n$ appearing depends on all words that appear before it in the sentence (theoretically, words appearing after it could also be introduced). However, as text length increases, the conditional probability $P(w_n|w_1, w_2, ..., w_{n-1})$ becomes increasingly difficult to calculate. Therefore, in practical calculations, it is assumed that each word $w_i$ is only related to the $N-1$ words before it, namely:

$$
P(w_i|w_1, w_2, ..., w_{i-1}) = P(w_i|w_{i-N+1}, w_{i-N+2}, ..., w_{i-1})
$$

This assumption is called the Markov assumption, and the corresponding language model is called an $N$-gram model. For example, when $N=2$, the probability of word $w_i$ appearing is only related to the word $w_{i-1}$ before it, called a Bigram model; when $N=1$, the model is actually a context-free model. Since the space and time complexity of $N$-gram models are almost exponential functions of $N$, the trigram model with $N=3$ is more common in practical applications.

> **Extension**
>
>
>
> Even using trigram, quadgram, or even higher-order language models still cannot cover all language phenomena. In natural language, the correlation between contexts may span very large distances, such as from one paragraph to another, which the Markov assumption cannot solve. At this point, models such as LSTM and Transformer are needed to capture long-distance dependencies between words.

### NNLM Model

In 2003, Bengio proposed the Neural Network Language Model (NNLM). Unfortunately, it was born at the wrong time. Since neural networks were not favored at that time, the NNLM model did not attract much attention for the next decade.

[Figure 1-5 Yoshua Bengio — source figure](https://www.cs.umb.edu/~doggo/images/bengio.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

It wasn't until 2013, as more and more researchers used deep learning models to process natural language, that the NNLM model was rediscovered and became a classic example of using neural networks to model language. The NNLM model's approach is consistent with statistical language models, predicting the current word by inputting the $N-1$ words before it. The model structure is shown in Figure 1-6.

[Figure 1-6 Structure of Neural Network Language Model (NNLM) — source figure](https://www.cs.umb.edu/~doggo/images/nnlm.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Specifically, the NNLM model first queries the vocabulary $C$ to obtain the word vectors $C(w_{t-n+1}), ..., C(w_{t-2}), C(w_{t-1})$ corresponding to the previous $N-1$ words, then concatenates these word vectors and inputs them into a hidden layer with activation functions, predicting the probability of the current word through the Softmax function. Notably, the vocabulary matrix $C$ containing all word vectors is also a parameter of the model that needs to be learned. Therefore, the NNLM model can not only predict the current word based on context but also provide word embeddings for all words.

### Word2Vec Model

What truly brought neural network language models to prominence was the Word2Vec model proposed by Google in 2013. The word vectors provided by the Word2Vec model were the standard configuration for natural language processing methods for a long time, and even the later Glove model could not overshadow its brilliance.

The model structure of Word2Vec is basically consistent with NNLM, but the training methods are different, divided into CBOW (Continuous Bag-of-Words) and Skip-gram, as shown in Figure 1-7.

[Figure 1-7 Training methods of Word2Vec model — source figure](https://www.cs.umb.edu/~doggo/images/word2vec.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

CBOW uses surrounding words $w(t-2), w(t-1), w(t+1), w(t+2)$ to predict the current word $w(t)$, while Skip-gram does the opposite, using the current word $w(t)$ to predict its surrounding words.

As can be seen, unlike the NNLM model strictly designed according to the statistical language model structure, the Word2Vec model is more flexible in structure, and the training objectives are more focused on obtaining word vectors. In particular, the CBOW training method, which predicts the current word through both context and following text, breaks the fixed thinking of language models "only predicting the current word through context," laying the foundation for the development of a series of subsequent neural network language models.

However, a cloud has always hung over the Word2Vec model—the problem of polysemy. Polysemy is a manifestation of language flexibility and efficiency, but the Word2Vec model cannot handle polysemous words. No matter what semantics a word expresses, the Word2Vec model can only provide the same word vector, encoding polysemous words into exactly the same parameter space. In fact, in the early 1990s, Yarowsky gave a concise and effective solution—using mutual information between words.

[Figure 1-8 David Yarowsky — source figure](https://www.cs.umb.edu/~doggo/images/yarowsky.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Specifically, for polysemous words, different semantics can be represented using the set of words with maximum mutual information that appear simultaneously in the text. For example, for "apple," when it means fruit, words like "supermarket" and "banana" generally appear around it; when it means "Apple Inc.," words like "phone" and "tablet" generally appear around it, as shown in Figure 1-9.

[Figure 1-9 Using mutual information to solve the polysemy problem — source figure](https://www.cs.umb.edu/~doggo/images/polysemy_problem.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Therefore, when determining what semantics a polysemous word expresses, you only need to see which semantic corresponding set has more words appearing in the context, that is, determining semantics through context.

> **Extension**
>
>
>
> In 1948, Claude Elwood Shannon proposed the concept of "Information Entropy" in his famous paper "A Mathematical Theory of Communication," solving the problem of measuring information and quantifying the role of information. The mutual information mentioned above comes from information theory. If you are interested in this, you can read "Measurement and Role of Information: Basic Concepts of Information Theory."

Later, the standard process of natural language processing was to first use word vectors provided by the Word2Vec model as input to the model, then re-encode words in sentences through models such as LSTM and CNN combined with context to obtain word representations containing contextual information.

### ELMo Model

To better solve the polysemy problem, researchers proposed the ELMo model (Embeddings from Language Models) in 2018. Unlike the Word2Vec model, which can only provide static word vectors, the ELMo model dynamically adjusts word vectors based on context.

Specifically, the ELMo model first pre-trains the language model so that the model masters the ability to encode text; then in actual use, for each word in the input text, it extracts the corresponding word vectors from each layer of the model and concatenates them as new word vectors. The ELMo model uses a two-layer bidirectional LSTM as an encoder, as shown in Figure 1-10, encoding contextual information of words from both directions, equivalent to directly encapsulating the encoding layer into the language model.

[Figure 1-10 Structure of ELMo model — source figure](https://www.cs.umb.edu/~doggo/images/elmo.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

After training, the ELMo model not only learns word vectors but also trains a two-layer bidirectional LSTM encoder. For words in the input text, word vectors containing syntactic information can be obtained from the first layer LSTM, word vectors containing semantic information can be obtained from the second layer LSTM, and the final word vector for each word is obtained through weighted summation.

However, the ELMo model has two defects: first, it uses the LSTM model as an encoder rather than the Transformer model with stronger encoding capabilities that had already been proposed; second, the ELMo model's approach of directly concatenating to fuse bidirectionally extracted features is somewhat crude.

Soon after, the GPT model, which replaced LSTM in the ELMo model with Transformer, appeared. However, the GPT model once again followed in NNLM's footsteps, only predicting through the context of words, which largely limited the model's application scenarios. For example, for tasks such as text classification and reading comprehension, not embedding the following context information of words into word vectors would waste a lot of information.

### BERT Model

At the end of 2018, with the emergence of the BERT model (Bidirectional Encoder Representations from Transformers), the development of neural network language models at this stage finally saw a master. When released, the BERT model achieved the best performance on 11 tasks.

The BERT model adopts a two-stage framework similar to the GPT model, first pre-training the language model, then completing downstream tasks through fine-tuning. However, BERT not only uses Transformer as an encoder like the GPT model but also adopts a bidirectional language model structure similar to the ELMo model, as shown in Figure 1-11. Therefore, the BERT model not only has powerful encoding capabilities but can also complete various downstream tasks by simply modifying the output part.

[Figure 1-11 Structure of BERT model — source figure](https://www.cs.umb.edu/~doggo/images/bert.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

However, the advantages of the BERT model are also its disadvantages. Because the BERT model adopts a bidirectional language model structure, it cannot be directly used for text generation.

As can be seen, from the unnoticed NNLM model proposed in 2003 to the BERT model sweeping the field of natural language processing at the end of 2018, the development of neural network language models has also experienced ups and downs. During this period, researchers have been continuously improving on the work of their predecessors, which led to the success of the BERT model. The emergence of the BERT model was not achieved overnight. It not only borrowed from the structure and framework of models such as ELMo and GPT but also continued the idea of the CBOW training method proposed by the Word2Vec model, and can be regarded as the culmination of language model development at this stage.

After the success of the BERT model, researchers did not stop. Based on the BERT model, they proposed improved models such as MASS, ALBERT, and RoBERTa. Among them, the representative is Microsoft's UNILM model (UNIfied pretrained Language Model), which uses the MASK mechanism of the BERT model to a very high level, as shown in Figure 1-12.

[Figure 1-12 Structure of UNILM model — source figure](https://www.cs.umb.edu/~doggo/images/unilm.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Specifically, the UNILM model simultaneously implements bidirectional, unidirectional, and sequence-to-sequence (Seq2Seq) language models by adding different MASK matrices to the Self-Attention mechanism in Transformer without changing the structure of the BERT model. This is an elegant solution for extending the BERT model.

### Large Language Models

In addition to optimizing model structure, researchers found that expanding model scale can also improve performance. While keeping the model structure and pre-training tasks basically unchanged, simply expanding the model scale can significantly enhance model capabilities. Especially when the scale reaches a certain level, the model even shows emergent abilities to solve complex problems it has never seen before. For example, the 175B-scale GPT-3 model only needs a few examples in the input to complete various few-shot tasks through in-context learning, which the 1.5B-scale GPT-2 model cannot do.

[Figure 1-13 Some large language models released in recent years (10B scale and above) — source figure](https://www.cs.umb.edu/~doggo/images/timeline_of_llm.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

After Scaling Laws were proven effective for language models, researchers continuously deepened model depth based on the Transformer structure, building many large language models, as shown in Figure 1-13.

A landmark event was OpenAI's release of ChatGPT (Chat Generative Pre-trained Transformer) for general consumers on November 30, 2022. It can remember previous chat content and truly communicate like humans, and can even write poetry, papers, copy, code, etc. After release, ChatGPT caused a huge sensation, with registered users exceeding 1 million just 5 days after launch. By the end of January 2023, the number of active ChatGPT users had exceeded 100 million, becoming the fastest-growing consumer application in history.

Below, this chapter will introduce some large language models available to developers according to model scale. First are large language models with tens of billions of parameters:

- Flan-T5 (11B): A representative model in the field of instruction tuning research, exploring the application of instruction tuning technology by expanding the number of tasks, expanding model scale, and fine-tuning on chain-of-thought prompting data;
- CodeGen and CodeGen2 (11B): Autoregressive language models designed for generating code, representative models exploring the code generation capabilities of large language models;
- mT0 (13B): A representative of multilingual large language models, fine-tuned on multilingual tasks using multilingual prompts;
- Baichuan and Baichuan-2 (7B): Large language models developed by Baichuan Intelligence, supporting both Chinese and English, achieving excellent performance on multiple Chinese and English benchmarks;
- PanGu-α (13B): Chinese large language model developed by Huawei, showing excellent performance in zero-shot and few-shot settings;
- Qwen (72B): Multilingual large model open-sourced by Alibaba, showing excellent model capabilities in language understanding, reasoning, mathematics, etc. It also provides specialized versions for code, mathematics, and multimodal such as Code-Qwen, Math-Qwen, Qwen-VL for users;
- LLaMA and LLaMA-2 (65B): Showing outstanding performance in a series of instruction following tasks. Due to the openness and effectiveness of the LLaMA model, it has attracted many researchers to instruction-tune or continue pre-training different model versions on top of it, such as Stanford Alpaca model, Vicuna model, etc., as shown in Figure 1-14.
- Mixtral (46.7B): A large language model with sparse mixture of experts architecture, this is also an earlier publicly available MoE architecture language model. Its processing speed and resource consumption are equivalent to a 12.9B parameter model, achieving performance comparable to GPT-3.5 on the MT-bench benchmark;

[Figure 1-14 LLaMA Model Family — source figure](https://www.cs.umb.edu/~doggo/images/llama_family.jpg)

*Figure credit: [original LLM Inference Wiki article](https://www.cs.umb.edu/~doggo/llm-inf-wiki/getting-started/what-is-nlp.html). The original does not establish a figure-specific reuse license; linked rather than reproduced.*

Then there are large language models with hundreds of billions of parameters:

- OPT (175B) and instruction-tuned version OPT-IML: Committed to open sharing, enabling researchers to conduct reproducible research on large-scale models;
- BLOOM and BLOOMZ (176B): Representative models in the field of cross-lingual generalization research, with multilingual modeling capabilities;
- GLM: Bilingual large language model, its small-scale Chinese chat version ChatGLM2-6B is very popular in Chinese task research, with many improvements in efficiency and capacity, supporting quantization, 32K context length, fast inference, etc.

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

*Migration and license: Reformatted from the original HTML article into Markdown, with local course links and figure-source notices. Shared navigation and decorative placeholders are omitted. The [Getting Started introduction](/courses/llm-inference/getting-started/#license) states that this tutorial is open sourced under the [Apache License, Version 2.0](/media/llm-inference/LICENSE-APACHE-2.0.txt). This does not grant rights to third-party figures; individual figure notices apply.*
