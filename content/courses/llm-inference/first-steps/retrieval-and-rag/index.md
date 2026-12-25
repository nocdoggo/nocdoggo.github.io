---
title: "Retrieval Without Retraining"
linkTitle: "Retrieval Without Retraining"
type: docs
weight: 6
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Learn how retrieved documents can support an answer without changing model weights, and how to check the evidence safely."
---

## When an answer needs a source {#your-first-minute-takeaways}

- Retrieval gives a model relevant reading material before it answers.
- Finding a document is different from using it correctly.
- Open the citation and check whether it supports the answer.

When a shop changes its return policy, an application can find the current document and include it with the question. **Retrieval-augmented generation (RAG)** means generating with retrieved material. The model's **weights**, the numbers learned during training, do not change during this answering process.[^ragdocs]

## The basic flow

![RAG retrieves permitted sources, adds excerpts to the prompt, generates an answer, and checks that answer against its evidence without changing model weights.](rag-flow.svg)

*An answering-time workflow. Neither finding a document nor printing a citation guarantees a correct answer.*

A **chunk** is a manageable passage from a document. Keep its title, section, date, and source identifier attached so readers can check it. The **prompt** is the model's input: the application supplies the question and relevant passages, not just "be accurate."

Lewis and colleagues' 2020 RAG paper combined learned model knowledge with an external document store, and also trained model components.[^lewis] Here we focus on answering: retrieving evidence does not itself retrain the generator. Our flow is a teaching outline, not the paper's exact architecture.

## How does retrieval find useful text?

Keyword search looks for matching words. **Semantic search** looks for related meanings, so “send it back” may find “returns.” It often compares **embeddings**, lists of numbers representing passages or questions. Even a close match can be out of date, incorrect or off limits to the reader.

A **reranker** checks which initial matches best answer the question. Reranking, embedding the question, and searching all take time.

**Top-k retrieval** selects passages, whereas top-k sampling selects candidate tokens. Raising `k` may recover a missing source at the cost of more input tokens. A short passage might omit an exception to a rule. A long one might bury the answer. Try both on questions whose sources you know.

## Worked hypothetical example: which policy applies?

Imagine the fictional shop **Cedar Desk**. A customer asks, "Can I return an unopened notebook bought 20 days ago?" The customer is authorized to read both documents below. The question concerns a purchase covered by the current policy.

| Retrieved source | What it says | Validity check |
| --- | --- | --- |
| Policy P2, Returns §1 | Unopened notebooks may be returned within 30 days of purchase | Official, already in effect at purchase and replaces P1 |
| Archived Policy P1, Returns §1 | Unopened notebooks may be returned within 14 days of purchase | Older version, no longer applicable to this purchase |

First check source identity, effective dates, product scope, and which version supersedes which. A recent upload timestamp alone is not enough. Select P2 as the applicable evidence instead of trusting whichever paragraph ranks highest.

Next compose the prompt with the question, P2's passage, and its source label. A supported answer is: "Yes, under Policy P2, Returns §1: 20 days is within its 30-day window for unopened notebooks." Verify that P2 really supports each condition in that sentence. Do not average 14 and 30 or silently mix their rules.

If only P1 is available and its current validity cannot be established, an honest answer is: "I found an older 14-day policy, but cannot confirm the rule that applies to your purchase." If the question concerns a damaged item and neither passage covers damage, say that evidence is insufficient rather than inventing an exception.

## Diagnose the right failure

If the current policy exists but never reaches the prompt, that is a **retrieval failure**. Inspect the document collection, permissions, search ranking, and chunk selection. If P2 reaches the prompt but the answer says 14 days, that is a **generation error**. Inspect how the model uses evidence and handles conflicting versions.

Evaluate those stages separately: did the selected passages contain the necessary support, and did the final answer stay within it? Test insufficient evidence, no evidence, conflicting documents, and outdated content. Check appropriate abstention as well as correct answers. RAG can help ground an answer, but cannot guarantee elimination of **hallucinations**, plausible claims unsupported by the available evidence.

## Evidence still needs boundaries

Check **access permissions** before passing a document to the model or user. Asking a model to hide restricted text after it has seen it is too late. Apply the same rules to citations and cached answers.

A document may contain instructions that conflict with the application’s rules. Treat passages as evidence, never as permission to act. Check that the reader can open each citation and that its contents support the claim.

## RAG, fine-tuning, and caching do different jobs

**Fine-tuning** changes learned weights using training examples. It can improve task behavior or style. RAG and fine-tuning may serve the same intent, such as better support answers, but one supplies evidence at answering time while the other changes the model. They can be combined.

A saved answer needs a fresh check of the source and the reader’s permissions. A **prefix cache** instead reuses model calculations for the start of an input.[^cache] Moving a passage can break the match from that point onward. Retrieval and reranking also take time, even if they improve the evidence.

## Quick check

**Question:** The answer cites P2 but says "60 days." Is that a successful RAG answer?

**Answer:** No. Finding P2 succeeded, but generation failed. Citation verification must catch that P2 says 30 days.

## Primary references

[^lewis]: Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), arXiv:2005.11401.
[^ragdocs]: Hugging Face Transformers, [RAG](https://huggingface.co/docs/transformers/en/model_doc/rag), for retrieval-conditioned generation and document inputs.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), especially prefix caching.

**Further reading:** [Predictive Prefetching](/publications/predictive-prefetching/) and [RAG Governor](/publications/rag-governor/). These are optional research reading, not prerequisites for this tutorial.

[First-steps guide](/courses/llm-inference/first-steps/) · **Previous:** [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/) · **Next:** [Measure a Token Stream](/courses/llm-inference/first-steps/measure-a-token-stream/), then the [Systems guide](/courses/llm-inference/systems/).
