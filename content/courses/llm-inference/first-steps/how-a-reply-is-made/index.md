---
title: "How a Reply Is Made"
linkTitle: "How a Reply Is Made"
type: docs
weight: 1
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Follow a chatbot reply from formatted messages through token prediction, incremental generation, streaming, and stopping."
---

A chatbot builds a reply one **token** at a time. A token might be a word, a fragment or a special marker. The model reads your input, called a **prompt**, and predicts what could come next. Once it picks a token, that choice becomes part of the input for the next prediction.

![Prompt preparation leads to prefill and repeated decode steps. Tokens can stream until generation stops.](request-flow.svg)

*Streaming changes when you see the answer. The model can perform the same calculations either way.*

## Training changes the model and inference uses it {#training-changes-the-model-inference-uses-it}

A model contains **parameters**, also called **weights**: learned numbers that shape its calculations. **Training** adjusts these numbers using examples. Further training for a particular task also changes learned parameters.

**Inference** means using the learned parameters to produce an output. During ordinary inference, those parameters stay fixed. Asking a question does not, by itself, retrain the model.

Fixed parameters do not mean nothing changes. The **context**, meaning the information available for this reply, grows as tokens are generated. **Runtime state**, the temporary information kept while the software works, changes too. This lets a model respond differently to different conversations without learning new weights each time.

A service might separately save conversations or later use permitted data for training. That is a different process from generating the reply you are watching.

## From messages to the first token

Start with the familiar action: you type a message and press send. Behind the chat window, the application prepares a sequence the model can process.

1. **Apply a chat template.** This is the model's expected arrangement of messages, including markers identifying the user and assistant. Instructions and earlier conversation turns may be included. Different models can expect different templates.[^templates]
2. **Convert the sequence into token IDs.** A **tokenizer** splits text into pieces called **tokens** and maps those pieces to numbered identifiers. A token is not necessarily a word: it may represent part of a word, punctuation, or a formatting marker. The model receives these IDs rather than reading the chat window.
3. **Process the prompt, or prefill.** All prompt tokens are already known. In the ordinary generation path considered here, the model processes them and produces the prediction used to select the first output token.[^paged]
4. **Choose that token.** The prediction is a **conditional next-token distribution**: probabilities over possible next tokens, given the prompt and any output generated so far. “Conditional” simply means that changing the preceding text can change those probabilities.

Choosing is distinct from predicting. A selection rule might take the highest-probability token, or **sample**, meaning draw a token according to probabilities. Generation settings can modify that choice.[^generation]

Predicting the next token does not verify facts. An application can also search documents and supply evidence, but that search is a separate step.

## Continue, deliver, and stop

After choosing the first token, the system feeds it back into the model. **Incremental decode** means extending the sequence through repeated generation steps. In ordinary decoding, the previous output token is needed before the next step can use it to predict another token.

Earlier computations are commonly retained in a **cache**, meaning stored results that can be reused. The model can then process the newly selected token without recomputing every earlier position from scratch. This does not remove the dependence on previous output.

The tokenizer converts the generated IDs back into text. You may see that conversion called decoding too. Here, *incremental decode* means the model steps that generate the rest of a reply.

**Streaming** delivers partial text before the full reply finishes. Delivery can overlap the generation loop, starting after the first output becomes available. An **API**, the interface through which an application talks to a service, may buffer several tokens into one chunk. One visible update therefore need not equal one model step or one word.

Generation stops when the model selects an **end-of-sequence token**, the service recognizes a stop pattern or the reply hits its length limit. If the limit comes first, the last sentence can end halfway through.

## Worked hypothetical example: four in, three out

Assume the entire formatted prompt contains four token IDs: `[11, 22, 33, 44]`. We allow three output tokens, chosen here as `[71, 72, 73]`. Invented display pieces for those outputs are `Sun`, `ny`, and `.`.

The IDs and text pieces are invented for this example.

| Model pass | New IDs processed | Token selected afterward |
| --- | --- | --- |
| One prefill | `11, 22, 33, 44` | `71` |
| First subsequent decode | `71`, with earlier cached state | `72` |
| Second subsequent decode | `72`, with earlier cached state | `73` |

That is **one prefill plus two subsequent decode passes for three outputs**, not three subsequent passes. The final selected token need not be fed back because the three-token output limit ends this example. The display could receive `Sunny.` together or in smaller pieces without changing this accounting.

## A useful misconception to leave behind

Streaming can let you start reading sooner, but it guarantees neither higher accuracy nor faster completion. Network buffering, waiting for service, and the amount of generation work all affect what you experience. A fluent, quickly displayed sentence still needs checking when its facts matter.

For the next layer of detail, see [Prefill and KV Cache](/courses/llm-inference/systems/prefill-and-kv-cache/).

## Quick check

**Question:** Does correcting a name in the conversation require the model's weights to change?

**Answer:** No. The correction changes the available context, which can change subsequent predictions while the learned weights remain fixed.

## Primary references

[^templates]: Hugging Face Transformers, [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating), on message formatting and token sequences.
[^generation]: Hugging Face Transformers, [Text generation](https://huggingface.co/docs/transformers/en/llm_tutorial), on token selection and stopping controls.
[^paged]: Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/html/2309.06180v1), §§2.1–2.2, on conditional generation and the prompt/generation phases.

**Previous:** [First Steps](/courses/llm-inference/first-steps/) · **Next:** [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/).
