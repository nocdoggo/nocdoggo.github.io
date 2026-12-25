---
title: "Choosing a Model"
linkTitle: "Choosing a Model"
type: docs
weight: 3
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Choose a model by testing your task, checking privacy and licensing, and budgeting memory beyond the advertised weight size."
---

A larger model costs more to store, but will it do a better job on your task? Pick a few examples you can score and decide how long a user can wait. Then compare the smallest models that might meet both targets.

## Describe success before comparing models

“Good at chat” is hard to test. “Summarizes a maintenance note without losing dates, exceptions or required actions” gives you something to check. For **latency**, decide whether you care about the first visible word, the finished answer or both.

Prepare a small set of **evaluation examples**: representative inputs paired with explicit success criteria. Include an ordinary case, a long input, an ambiguous request, and a case where the supplied information cannot answer the question. For a summarizer, check preserved facts and unsupported additions, not just whether the prose sounds smooth.

You can write this test set on paper before choosing software. Later comparisons should use the same cases and comparable output allowances. Record errors as well as successes. One impressive response is not evidence of reliable behavior, and repeated attempts can expose variation.

## Decide where the work may happen

**Deployment** describes where the model runs and who operates it. Your application can request a reply through an **API**, or application programming interface. A **CPU** is a general-purpose processor. A **GPU** can run many of the model’s calculations in parallel.

| Option | Practical question before choosing |
| --- | --- |
| Hosted API | May this provider receive the data, and are its retention, access, cost, and service terms acceptable? |
| Local CPU | Does the model fit system memory, and is its measured response time acceptable for this task? |
| One local GPU | Does the complete workload fit available device memory, with software that supports the model and format? |

Check the **license**, the terms governing permitted use and redistribution, rather than assuming downloadable weights permit every use. Check API terms separately. Provider policies on storage, deletion, and use of submitted data for training matter even if the replies are excellent.

Local operation can keep inference within your environment, but local applications can still save logs or contact other services. Privacy depends on the whole application, not merely the model's location.

## Parameter count is not an intelligence score

**Parameters**, or **weights**, are learned numbers. “8B” means roughly eight billion parameters. It says something about storage and computation, but is not a general intelligence metric or a promise of factual accuracy. Model design, training data, and task-specific training matter too.

Multiply the number of parameters by the nominal bytes per parameter. Eight bits make one byte. This estimates the storage for the weights alone.[^quantization]

## Worked hypothetical example: an eight-billion-parameter model

Assume exactly **8 billion parameters**, all stored in one format. **BF16**, short for bfloat16, is a 16-bit numerical format using two bytes per stored value. A nominal 4-bit representation uses half a byte per value when packed.

| Assumed weight format | Payload calculation | Payload only |
| --- | --- | --- |
| BF16 | 8 billion × 2 bytes = 16 billion bytes | 16 GB ≈ 14.9 GiB |
| Packed 4-bit | 8 billion × 0.5 bytes = 4 billion bytes | 4 GB ≈ 3.7 GiB |

![For eight billion parameters, BF16 weights take 16 decimal GB and four-bit weights take 4 GB before runtime overhead.](weight-memory.svg)

*Hypothetical weight payloads, not complete device-memory requirements.*

One **GB** is one billion bytes. One **GiB** is 1,073,741,824 bytes. The same weights have different numerical sizes in those two units.

The 4-bit row excludes **scales**, extra numbers used to interpret compressed values, and **metadata**, information describing their organization. Some components may remain at higher precision.[^bitsandbytes] Both rows exclude temporary calculation space, the **KV cache** of reusable attention data, and other **runtime** memory used by the executing software.

Consequently, **4 GB of nominal weights is not a promise that this model fits a 4 GB GPU**. Input and generated output also need working capacity. Longer sequences can increase cache needs, even though the weights do not grow.[^cache] Leave headroom and measure the complete intended workload, not just whether the weights load.

## What compression and offloading trade away

**Quantization** represents values using fewer bits. It can reduce weight memory, but can also change answer quality. Test the quantized version you intend to use rather than assuming results for another format transfer unchanged.

Speed also depends on **kernels**, the low-level routines performing model calculations, and whether they support that format efficiently on your hardware. Unpacking values and converting numerical formats take work. Smaller storage therefore does not guarantee lower latency.

A discrete GPU has its own **device memory**. Moving data between that memory and the computer’s main memory (**system RAM**) takes time. Some machines share physical memory between processors, so check the hardware you plan to use.

**Offloading** keeps some weights or cached state in system memory rather than on the GPU. Moving data between them has a transfer cost and can slow generation. It may make a workload possible, but that is different from making it fast. Cache offloading is one documented example of this trade-off.[^cache]

For more detail, continue later with [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/).

## A decision checklist

- Define the task, unacceptable errors, and acceptable waiting times.
- Check license, privacy, retention, and deployment constraints first.
- Compare representative examples, including missing-information cases.
- Budget weights, input/output state, and runtime headroom together.
- Measure the exact format and deployment you intend to use.
- Choose the smallest candidate that meets your quality and latency targets. Test again if the workload changes.

There is no universal best model independent of those requirements.

## Quick check

**Question:** A quantized model fits in memory. Is model selection finished?

**Answer:** No. Fit establishes only one requirement. Quality, response time, supported software, license, and data-handling rules still need to pass your checks.

## Primary references

[^quantization]: Hugging Face Transformers, [Quantization overview](https://huggingface.co/docs/transformers/en/quantization/overview), on numerical formats and memory/quality trade-offs.
[^bitsandbytes]: Hugging Face Transformers, [Bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes), on hardware support, mixed precision, and offloading.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), on context-state memory and transfer costs.

**Previous:** [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/) · **Next:** [Sampling and Output](/courses/llm-inference/first-steps/sampling-and-output/).
