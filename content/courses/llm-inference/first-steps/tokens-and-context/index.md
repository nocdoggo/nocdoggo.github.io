---
title: "Tokens and Context"
linkTitle: "Tokens and Context"
type: docs
weight: 2
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Count the whole input, leave room for a reply, and distinguish a model's current context from learned weights and saved conversations."
---

**First-minute takeaway:** Tokens are the units a model processes, not a word count. Your question shares space with instructions, history, and other supplied material. Leave room for the answer, and remember that a large context limit does not guarantee that every detail will be used correctly.

## The everyday glossary

These terms describe different parts of the same request:

| Term | Plain-English meaning |
| --- | --- |
| Token | A unit represented by a numbered ID, often a word piece or punctuation rather than a whole word. |
| Tokenizer | The model-specific rules and vocabulary that turn text into those IDs and back. |
| Context | The information supplied for the current prediction, including earlier generated tokens. |
| Context window | The maximum sequence capacity supported for a request under the model and service's rules. |
| Output cap | A limit on how many new tokens may be generated, not a required answer length. |

**Tokenization** is the conversion from text to token IDs. Common words might remain whole; less common words might split into several pieces. Spaces, punctuation, code, and different languages affect the count. Some tokenizers work with pieces of the bytes that encode text, so an individual token need not even display as a complete character.[^tokens]

The same sentence can have different counts with different tokenizers. Word or character estimates are only rough guides; use the actual tokenizer or service's documented accounting.

## The input is larger than the text you typed

A chat application assembles more than your latest message. Its **chat template** adds the formatting and speaker markers expected by the model.[^templates] A **system message** contains application-level instructions. Earlier user and assistant messages may be included as conversation history.

Applications can also supply **tool schemas**, descriptions of available tools and their inputs, and **retrieved text**, passages selected from documents. When included in the model input, both consume tokens, regardless of who supplied them.

The application may omit or summarize old turns and add unseen instructions. Check what its documented token counts include; the visible conversation may not be the complete input.

## Two limits, not one

Many text-generation services use a shared context budget for input plus generated output. Separately, the provider may impose a maximum output length. Available context space does not override that output cap, and a permitted output length does not make an overlong input fit.

Check the service's rules: exceeding a limit may cause rejection or documented trimming. Choose a realistic, positive reply allowance; shrinking it until no useful answer fits defeats the task.

## Worked hypothetical example: budgeting a reply

Imagine a service with a shared **4,096-token** capacity. Its complete input uses **2,600 tokens**, and you request at most **900 new tokens**. Assume that 900 is also within its separate output cap.

| Budget item | Tokens |
| --- | ---: |
| Complete input | 2,600 |
| Requested output allowance | 900 |
| Planned total | 3,500 |
| Unused capacity | 596 |

![A hypothetical 4096-token context budget allocates 2600 tokens to input, 900 to possible output, and leaves 596 unused.](context-budget.svg)

*The complete input and planned output share the illustrated budget. Actual service limits may differ.*

The calculation is `2,600 + 900 = 3,500`, then `4,096 - 3,500 = 596`. The model can stop before using the full 900-token allowance.

These are invented counts, not a measurement of any text in this chapter. For a real request, use the actual tokenizer and separately account for provider-added or hidden inputs. If 2,600 counts only what you can see, the 596-token remainder is not confirmed headroom. Also check whether the provider counts any non-visible generated tokens toward its limits.

The useful question is not “How much text can I paste?” It is “Can the complete request and a useful answer fit under both limits?”

## Three different meanings of memory

**Weights** are the learned numbers inside the model. Ordinary inference uses them without updating them. Supplying a document changes the input, not those learned numbers.

**Context state** is working information for processing this request. In many chat models, **attention** is the calculation that combines information from available token positions. A **key-value cache**, or **KV cache**, retains intermediate attention data so later steps can reuse it.[^cache] Keeping these keys and values is not training the model.

That cache may be retained for a request, an ongoing session, or compatible later requests, depending on the service's cache policy. It is neither a promise of permanent memory nor a promise of immediate deletion.

**Persistent application storage** means saved information such as chat history, files, or a profile. An application can retrieve saved material and include it in a later input. Saving a conversation does not mean every future request contains it. Likewise, ending a generation does not establish that the provider has deleted its stored conversation records.

## Capacity is not perfect recall

A long context window is a capacity limit, not a guarantee of accurate recall. Information can fit and still be overlooked, misinterpreted, or contradicted in the answer.

Prioritize the actual task, important constraints, and relevant evidence. Trim repeated instructions, unrelated passages, and obsolete conversation turns. Summaries save space but can remove exceptions or exact wording; preserve important quotations when those details matter.

If an answer misses a document, check whether the application actually had access to the relevant source and supplied its text. Do not assume it can see a file merely because you can. Use material you are authorized to share, not private logs pasted in as a diagnostic shortcut.

Explore [Tokens and Embeddings](/courses/llm-inference/getting-started/tokens-and-embeddings/) for representation details, or [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/) for working-memory mechanics.

## Quick check

**Question:** In the hypothetical budget, can you add 700 input tokens while keeping the 900-token output allowance?

**Answer:** No. The planned total becomes 4,200, exceeding 4,096 by 104 tokens. Reduce irrelevant input or reconsider the reply allowance without losing the information needed to answer.

## Primary references

[^tokens]: Hugging Face Transformers, [Tokenization algorithms](https://huggingface.co/docs/transformers/en/tokenizer_summary), on subwords, bytes, and tokenizer differences.
[^templates]: Hugging Face Transformers, [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating), on roles, history, and formatting tokens.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), on retained attention state and iterative generation.

**Previous:** [How a Reply Is Made](/courses/llm-inference/first-steps/how-a-reply-is-made/) · **Next:** [Choosing a Model](/courses/llm-inference/first-steps/choosing-a-model/).
