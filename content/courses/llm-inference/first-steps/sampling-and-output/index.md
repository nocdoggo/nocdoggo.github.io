---
title: "Sampling and Output Length"
linkTitle: "Sampling and Output Length"
type: docs
weight: 4
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Understand how token selection and stopping rules shape a reply without confusing likely text with verified facts."
---

## Your first-minute takeaways

- A likely next token is not necessarily a true statement.
- Sampling settings change which continuation gets picked, not what the model knows.
- An output limit is a ceiling, not a promise of a complete answer.

A **token** is a piece of text, sometimes a word and sometimes only part of one. If that still feels unfamiliar, revisit [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/). You can follow this page with pencil and paper; no model or special hardware is needed.

## Choose the next piece, then repeat

For the text written so far, a model assigns scores to possible next tokens. After conversion to probabilities, those numbers describe possible continuations. They are **not factual confidence**: a token with probability 0.90 does not make the resulting claim 90% likely to be true. Familiar wording can continue an incorrect premise very smoothly.

**Greedy selection** chooses the highest-scoring available token at each step. **Stochastic selection**, usually called sampling, draws a token randomly according to the current probabilities. More probable tokens have more chances, but alternatives can win.[^strategies]

Each chosen token becomes part of the input for the next choice. Changing one early choice can therefore change the entire reply. Greedy selection removes the random draw; it does not inspect sources or establish that an answer is correct.

## Temperature changes the odds

**Logits** are the model's raw next-token scores. **Softmax** is the conversion that turns those scores into probabilities adding up to one. A positive **temperature** divides the logits before softmax, rather than directly dividing the probabilities.[^utilities]

Below 1, temperature makes the probability distribution more concentrated on higher-scoring tokens. Above 1, it spreads probability more evenly. At 1, it leaves the logits unchanged. This is a control over randomness, not a magical creativity or correctness dial: more variety may also mean more irrelevant answers.

Some APIs, the interfaces applications use to request generation, accept `temperature=0` as a special instruction to choose greedily. That is a software convention, **not literal division by zero**. Other interfaces require a separate greedy setting; in Transformers, the basic greedy mode uses `do_sample=False` with `num_beams=1`. Temperature, top-k, and top-p sampling controls are ignored in greedy mode; an interface may warn about or reject conflicting settings.[^config]

## Narrow the candidate list

**Top-k** retains the `k` highest-probability candidates. **Top-p**, also called nucleus sampling, retains a short list whose cumulative probability reaches a chosen threshold `p`. Unlike top-k, its list size changes with the distribution. Sampling then uses the retained candidates.

### Worked hypothetical example

Imagine a toy vocabulary of four tokens, A through D. These are invented probabilities for one generation step, not measurements:

| Candidate, highest first | Probability | Cumulative probability | Keep with top-p = 0.80? |
| --- | ---: | ---: | --- |
| A | 0.50 | 0.50 | Yes |
| B | 0.30 | 0.80 | Yes |
| C | 0.15 | 0.95 | No |
| D | 0.05 | 1.00 | No |

Here we use the convention "keep the smallest descending prefix whose cumulative probability is at least p," including the token reaching the boundary. A and B total exactly 0.80. **Renormalizing** means dividing by that retained total so the new probabilities sum to one: A becomes `0.50 / 0.80 = 0.625`; B becomes `0.30 / 0.80 = 0.375`.

![With hypothetical probabilities of 50, 30, 15, and 5 percent, top-p 0.80 keeps A and B, which renormalize to 62.5 and 37.5 percent before sampling one token.](top-p-selection.svg)

*Keeping two candidates does not generate two tokens. One is chosen for this step.*

Greedy selection picks A. Sampling can pick A or B. Top-k with `k=2` happens to retain the same pair here, but need not match top-p on another step.

This illustration assumes nonzero thresholds: positive integer `k` and `0 < p <= 1`. Check an implementation's zero/disabled settings, minimum retained-token rules, rounding, and exact boundary handling rather than assuming they all match this convention.

Combined settings also need care. Temperature changes the probabilities used by top-p. Applying top-k before top-p can change the distribution that top-p sees. The implementation's filtering and normalization order matters; the controls are not independent promises. Start by changing one control, not every slider together.

## Stop before the answer breaks

`max_new_tokens` is an upper limit on newly generated tokens, excluding the prompt; it is not a request for exactly that length.[^config] An **end-of-sequence (EOS)** token signals completion. A configured stop string can also end generation early.

A lower cap can reduce work when it actually shortens the output. It cannot guarantee a neat summary. It may instead cut off a sentence or truncate **JSON**, the structured text format applications often expect, before its closing bracket. Ask for a concise answer and allow enough room to finish it; inspect why generation stopped.

**Structured output** features constrain the permitted format, sometimes using a **schema**, a specification of fields and types. Still validate the received result: parse it, check required fields and permitted values, and handle incomplete replies. Correct structure cannot guarantee truthful content.

A **seed** initializes a random-number generator and can help repeat sampling experiments under a fixed setup. It is not a cross-engine guarantee: different generation software, versions, numerical calculations, or random-number usage can produce different text with the same seed. For the advanced connection, see [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/).

## Quick check

**Question:** Does greedy selection plus a low output cap guarantee short, valid, factual JSON?

**Answer:** No. Greedy selection chooses locally likely tokens, and the cap can interrupt the structure. Validate the format and verify the facts separately.

## Primary references

[^strategies]: Hugging Face Transformers, [Generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies), especially greedy search and sampling.
[^config]: Hugging Face Transformers, [GenerationConfig](https://huggingface.co/docs/transformers/en/main_classes/text_generation), for selection, length, and stopping settings.
[^utilities]: Hugging Face Transformers, [Generation utilities](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.TemperatureLogitsWarper), for temperature and top-k/top-p processing.

[First-steps guide](/courses/llm-inference/first-steps/) · **Previous:** [Choosing a Model](/courses/llm-inference/first-steps/choosing-a-model/) · **Next:** [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/).
