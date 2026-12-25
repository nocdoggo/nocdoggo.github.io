---
title: "LLM Inference, Step by Step"
linkTitle: "Start Here"
type: docs
weight: 1
toc: true
show_date: false
show_date_updated: false
show_read_time: false
authors: [me]
sidebar:
  open: true
summary: "A beginner's route from pressing Send to understanding tokens, model size, speed, retrieval, and a simple measurement exercise."
---

When you ask a chatbot a question, the reply usually appears a few words at a time. The work the trained model does to produce that reply is called **inference**.

If you’ve used a chatbot, you have enough background to begin. You can do all seven lessons on paper. The last one includes optional Python, with no GPU or API account required.

## The idea in one minute

A language model generates an answer by repeatedly choosing the next **token**, a small unit of text. It uses the input and the tokens already generated to make each choice. Longer input, longer output, limited memory, and other users sharing the service all affect what you experience.

Three questions will guide the series:

1. **What is the model doing?** Processing the input, then generating a continuation.
2. **What resources does that take?** Storage for the model, working memory, and computation.
3. **Did it help the reader?** A fast answer is not useful if it is wrong, incomplete, or unsupported.

## Follow the seven short lessons

| Lesson | Start with this question | What you will learn |
| --- | --- | --- |
| 1. [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/) | What happens after I press Send? | Training versus inference, prompt processing, and the generation loop. |
| 2. [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/) | Why does a conversation have a length limit? | Token budgets, conversation history, and what “memory” means. |
| 3. [Choosing a Model](/courses/llm-inference/first-steps/choosing-a-model/) | Do I need a large model or an expensive GPU? | How to choose a model for a task and estimate the memory it needs. |
| 4. [Sampling and Output Length](/courses/llm-inference/first-steps/sampling-and-output/) | Why can the same question get different answers? | Token selection, temperature, and stopping limits. |
| 5. [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/) | Why does one answer start late and another stream slowly? | First-token delay, generation speed, and shared-service capacity. |
| 6. [Retrieval Without Retraining](/courses/llm-inference/first-steps/retrieval-and-rag/) | How can a model answer questions about my documents? | Retrieval-augmented generation, evidence, and its limits. |
| 7. [Measure a Token Stream](/courses/llm-inference/first-steps/measure-a-token-stream/) | How do I check a claim that a service is “fast”? | Read a tiny timing trace and calculate useful metrics without running a model. |

**Only have a few minutes?** Read [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/) and the short version of [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/). Return to the calculations later.

## Keep these words nearby

| Word | Plain-language meaning |
| --- | --- |
| Model | The trained computation that turns inputs into predictions. |
| Weights | The learned numerical values stored in the model. |
| Token | A unit of text that can be shorter than a word. |
| Prompt | The input supplied for a response, including instructions and relevant context. |
| Context | The information available to the model for the current generation. |
| Prefill | Processing the supplied prompt before selecting the first output token. |
| Decode | The model steps that produce later tokens. Tokenizers also use this term for converting IDs back to text. |
| Latency | How long a particular request or stage takes. |
| Throughput | How much work a service completes per unit of elapsed time. |
| RAG | Retrieval-augmented generation: finding relevant material and supplying it as context. |

The lessons introduce these terms again where you need them. You do not need to memorize the table.

## How to read the examples {#learn-the-trade-off-not-a-magic-setting}

I made up the numbers in the exercises so you can check the arithmetic by hand. They aren’t benchmarks. Try changing one number at a time and see how it affects the answer.

After this path, choose the [model foundations](/courses/llm-inference/getting-started/) for more detail about attention and embeddings, or the [serving-systems series](/courses/llm-inference/systems/) for cache memory, scheduling, quantization, and benchmarking.

**Begin:** [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/).
