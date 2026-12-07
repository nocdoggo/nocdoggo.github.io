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

**First-minute takeaway:** Start with the job, not the biggest model label. Choose the smallest model that meets measured quality and waiting-time requirements where you plan to run it. Stored model data is only part of memory usage, and compression does not automatically preserve accuracy or improve speed.

## Describe success before comparing models

“Good at chat” is too vague to guide a decision. “Summarizes a maintenance note without losing dates, exceptions, or required actions” gives you something to check. **Latency** means waiting time; decide whether you care about the first visible text, the finished answer, or both.

Prepare a small set of **evaluation examples**: representative inputs paired with explicit success criteria. Include an ordinary case, a long input, an ambiguous request, and a case where the supplied information cannot answer the question. For a summarizer, check preserved facts and unsupported additions, not just whether the prose sounds smooth.

You can write this test set on paper before choosing software. Later comparisons should use the same cases and comparable output allowances. Record errors as well as successes. One impressive response is not evidence of reliable behavior, and repeated attempts can expose variation.

## Decide where the work may happen

**Deployment** means where the model runs and who operates it. An **API**, or application programming interface, lets your application request work from a service. A **CPU** is a computer's general-purpose processor; a **GPU** is a processor often used to accelerate model calculations.

| Option | Practical question before choosing |
| --- | --- |
| Hosted API | May this provider receive the data, and are its retention, access, cost, and service terms acceptable? |
| Local CPU | Does the model fit system memory, and is its measured response time acceptable for this task? |
| One local GPU | Does the complete workload fit available device memory, with software that supports the model and format? |

Check the **license**, the terms governing permitted use and redistribution, rather than assuming downloadable weights permit every use. Check API terms separately. Provider policies on storage, deletion, and use of submitted data for training matter even if the replies are excellent.

Local operation can keep inference within your environment, but local applications can still save logs or contact other services. Privacy depends on the whole application, not merely the model's location.

## Parameter count is not an intelligence score

**Parameters**, or **weights**, are learned numbers. “8B” means roughly eight billion parameters. It says something about storage and computation, but is not a general intelligence metric or a promise of factual accuracy. Model design, training data, and task-specific training matter too.

For an initial weight estimate, multiply the number of parameters by the nominal bytes per parameter. A **bit** is a binary digit; eight bits make one byte. This arithmetic estimates the weight payload, not the memory needed to run a conversation.[^quantization]

## Worked hypothetical example: an eight-billion-parameter model

Assume exactly **8 billion parameters**, all stored in one format. **BF16**, short for bfloat16, is a 16-bit numerical format using two bytes per stored value. A nominal 4-bit representation uses half a byte per value when packed.

| Assumed weight format | Payload calculation | Payload only |
| --- | --- | --- |
| BF16 | 8 billion × 2 bytes = 16 billion bytes | 16 GB ≈ 14.9 GiB |
| Packed 4-bit | 8 billion × 0.5 bytes = 4 billion bytes | 4 GB ≈ 3.7 GiB |

![For eight billion parameters, BF16 weight payload is 16 decimal GB and nominal four-bit payload is 4 GB; both exclude cache, workspace, metadata, and runtime memory.](weight-memory.svg)

*Hypothetical weight payloads, not complete device-memory requirements.*

Here **GB** means one billion bytes, while **GiB** means 1,073,741,824 bytes. Different units explain the different-looking numbers; they do not change the storage required.

The 4-bit row excludes **scales**, extra numbers used to interpret compressed values, and **metadata**, information describing their organization. Some components may remain at higher precision.[^bitsandbytes] Both rows exclude temporary calculation space, the **KV cache** of reusable attention data, and other **runtime** memory used by the executing software.

Consequently, **4 GB of nominal weights is not a promise that this model fits a 4 GB GPU**. Input and generated output also need working capacity. Longer sequences can increase cache needs, even though the weights do not grow.[^cache] Leave headroom and measure the complete intended workload, not just whether the weights load.

## What compression and offloading trade away

**Quantization** represents values using fewer bits. It can reduce weight memory, but can also change answer quality. Test the quantized version you intend to use rather than assuming results for another format transfer unchanged.

Speed also depends on **kernels**, the low-level routines performing model calculations, and whether they support that format efficiently on your hardware. Unpacking values and converting numerical formats take work. Smaller storage therefore does not guarantee lower latency.

For a discrete GPU, **device memory** is memory on the GPU; **system RAM** is the computer's main working memory. Spare system RAM does not automatically become equally fast GPU memory. Some computers share physical memory, so check the actual hardware arrangement.

**Offloading** keeps some weights or cached state in system memory rather than on the GPU. Moving data between them has a transfer cost and can slow generation. It may make a workload possible, but that is different from making it fast. Cache offloading is one documented example of this trade-off.[^cache]

For more detail, continue later with [Quantization and Speculation](/courses/llm-inference/systems/quantization-and-speculation/).

## A decision checklist

- Define the task, unacceptable errors, and acceptable waiting times.
- Check license, privacy, retention, and deployment constraints first.
- Compare representative examples, including missing-information cases.
- Budget weights, input/output state, and runtime headroom together.
- Measure the exact format and deployment you intend to use.
- Choose the smallest candidate that meets measured quality and latency needs; revisit the choice when the workload changes.

There is no universal best model independent of those requirements.

## Quick check

**Question:** A quantized model fits in memory. Is model selection finished?

**Answer:** No. Fit establishes only one requirement. Quality, response time, supported software, license, and data-handling rules still need to pass your checks.

## Primary references

[^quantization]: Hugging Face Transformers, [Quantization overview](https://huggingface.co/docs/transformers/en/quantization/overview), on numerical formats and memory/quality trade-offs.
[^bitsandbytes]: Hugging Face Transformers, [Bitsandbytes](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes), on hardware support, mixed precision, and offloading.
[^cache]: Hugging Face Transformers, [Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache), on context-state memory and transfer costs.

**Previous:** [Tokens and Context](/courses/llm-inference/first-steps/tokens-and-context/) · **Next:** [Sampling and Output](/courses/llm-inference/first-steps/sampling-and-output/).
