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

## Your first-minute takeaways

- Retrieval gives a model relevant reading material before it answers.
- Finding a document is different from using it correctly.
- A citation is something to check, not proof that a claim is true.

When a shop changes its return policy, an application can find the current document and include it with the question. **Retrieval-augmented generation (RAG)** means generating with retrieved material. The model's **weights**, the numbers learned during training, do not change during this answering process.[^ragdocs]

## The basic flow

![RAG retrieves permitted sources, adds excerpts to the prompt, generates an answer, and checks that answer against its evidence without changing model weights.](rag-flow.svg)

*An answering-time workflow. Neither finding a document nor printing a citation guarantees a correct answer.*

A **chunk** is a manageable passage from a document. Keep its title, section, date, and source identifier attached so readers can check it. The **prompt** is the model's input: the application supplies the question and relevant passages, not just "be accurate."

Lewis and colleagues' 2020 RAG paper combined learned model knowledge with an external document store, and also trained model components.[^lewis] Here we focus on answering: retrieving evidence does not itself retrain the generator. Our flow is a teaching outline, not the paper's exact architecture.

## How does retrieval find useful text?

Keyword search looks for matching words. **Semantic search** looks for related meaning, so "send it back" may find "returns." An **embedding** is a list of numbers representing aspects of a passage or question. Comparing those lists helps rank possible matches; similarity does not establish truth, currentness, or permission to read them.

A **reranker** checks which initial matches best answer the question. Reranking, embedding the question, and searching all take time.

**Top-k retrieval** selects a chosen number of passages, not next-token candidates as in sampling. Increasing `k` can recover missing evidence, but adds input tokens and possibly distracting or contradictory material. Small chunks can lose exceptions separated from the main rule; large chunks can bury the relevant sentence. Tune chunk boundaries and passage count using questions with known supporting sources, not "more context is always better."

## Worked hypothetical example: which policy applies?

Imagine the fictional shop **Cedar Desk**. A customer asks, "Can I return an unopened notebook bought 20 days ago?" The customer is authorized to read both documents below. The question concerns a purchase covered by the current policy.

| Retrieved source | What it says | Validity check |
| --- | --- | --- |
| Policy P2, Returns §1 | Unopened notebooks may be returned within 30 days of purchase | Official, effective before this purchase; supersedes P1 |
| Archived Policy P1, Returns §1 | Unopened notebooks may be returned within 14 days of purchase | Older version, no longer applicable to this purchase |

First check source identity, effective dates, product scope, and which version supersedes which. A recent upload timestamp alone is not enough. Select P2 as the applicable evidence instead of trusting whichever paragraph ranks highest.

Next compose the prompt with the question, P2's passage, and its source label. A supported answer is: "Yes, under Policy P2, Returns §1: 20 days is within its 30-day window for unopened notebooks." Verify that P2 really supports each condition in that sentence. Do not average 14 and 30 or silently mix their rules.

If only P1 is available and its current validity cannot be established, an honest answer is: "I found an older 14-day policy, but cannot confirm the rule that applies to your purchase." If the question concerns a damaged item and neither passage covers damage, say that evidence is insufficient rather than inventing an exception.

## Diagnose the right failure

If the current policy exists but never reaches the prompt, that is a **retrieval failure**. Inspect the document collection, permissions, search ranking, and chunk selection. If P2 reaches the prompt but the answer says 14 days, that is a **generation error**. Inspect how the model uses evidence and handles conflicting versions.

Evaluate those stages separately: did the selected passages contain the necessary support, and did the final answer stay within it? Test insufficient evidence, no evidence, conflicting documents, and outdated content. Check appropriate abstention as well as correct answers. RAG can help ground an answer, but cannot guarantee elimination of **hallucinations**, plausible claims unsupported by the available evidence.

## Evidence still needs boundaries

Apply **access control**, the rules about who may read what, before revealing passages to the model or user. Filter retrieval by the requesting user's permissions; a prompt asking the model to hide unauthorized material is not a substitute. Protect citations and cached answers with the same permissions.

Sources can also contain malicious instructions. Treat document text as **data, not authority** to change the application's rules or permissions. Separating source passages from trusted instructions helps, but is not a complete safety guarantee. A citation must point to accessible, applicable evidence and actually support the claim; merely printing a source name proves nothing.

## RAG, fine-tuning, and caching do different jobs

**Fine-tuning** changes learned weights using training examples. It can improve task behavior or style. RAG and fine-tuning may serve the same intent, such as better support answers, but one supplies evidence at answering time while the other changes the model. They can be combined.

A **cache** reuses previous work, not necessarily new evidence. A saved answer needs freshness and permission checks. A **prefix cache** reuses model calculations for matching input beginnings.[^cache] Changing retrieved passages or their order can break that match from the changed position onward. RAG adds retrieval/reranking time and input processing; it is useful for updateable, traceable evidence, not an automatic speed optimization.

## Quick check

**Question:** The answer cites P2 but says "60 days." Is that a successful RAG answer?

**Answer:** No. Finding P2 succeeded, but generation failed. Citation verification must catch that P2 says 30 days.

## Primary references

[^lewis]: Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), arXiv:2005.11401.
[^ragdocs]: Hugging Face Transformers, [RAG](https://huggingface.co/docs/transformers/en/model_doc/rag), for retrieval-conditioned generation and document inputs.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), especially prefix caching.

**Further reading:** [Predictive Prefetching](/publications/predictive-prefetching/) and [RAG Governor](/publications/rag-governor/). These are optional research reading, not prerequisites for this tutorial.

[First-steps guide](/courses/llm-inference/first-steps/) · **Previous:** [Why Replies Are Slow](/courses/llm-inference/first-steps/why-replies-are-slow/) · **Next:** [Measure a Token Stream](/courses/llm-inference/first-steps/measure-a-token-stream/), then the [Systems guide](/courses/llm-inference/systems/).
