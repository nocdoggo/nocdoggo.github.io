---
title: "Which Attention Design Fits the Workload?"
linkTitle: "Measuring Attention Efficiency"
type: docs
weight: 26
toc: true
show_date: false
show_date_updated: false
show_read_time: true
authors: [me]
summary: "Count pairs, bytes and persistent state. Benchmark prefill and decode separately, then check whether the change helps a reader."
---

Imagine a server that reads a 4,096-token prompt comfortably but runs out of memory when four people ask questions at once. A colleague suggests a kernel that never stores the full score matrix. Should you switch?

It depends on **when** memory fills up. The score matrix is temporary. A conversation’s keys and values can stay on the device long after the prompt has been processed. Let’s budget for each, then measure an actual operation.

## Count one layer

**Prefill** processes the prompt. **Decode** processes new tokens using the saved history. Let `N` be the number of keys, including the current one. Count a multiply and add as two floating-point operations. For width `d` in both keys and values, a query and key pair costs about `2d` operations for the dot product and another `2d` for the weighted value. We’re leaving out projections, masking, softmax and the rest of the model.

| Phase | Useful pairs per head | At N = 4,096 |
| --- | ---: | ---: |
| All-to-all prefill | `N²` | 16,777,216 |
| Causal prefill | `N(N + 1) / 2` | 8,390,656 |
| Causal prefill, window 128 | `128N − 128 × 127 / 2` for N at least 128 | 516,160 |
| One decode row, full history | `N` | 4,096 |
| One decode row, window 128 | `min(128, N)` | 128 |

For a batch of `B` equal sequences and `H` query heads, multiply by `4 × d × B × H`. With `B = 1`, `H = 32` and `d = 128`, that’s about 137.5 billion useful operations for causal prefill and 67.1 million for one full decode row. A dense implementation may still compute the entire square and mask half of it. A tiled kernel may do extra work on the diagonal.

![When length doubles from 4096 to 8192, useful causal prefill pairs grow by almost four times. Decode pairs and retained KV bytes double.](growth.svg)

*Each row uses its own 4,096-token baseline. The bars compare growth, not elapsed time.*

### Which bytes stick around?

Materializing one square of two-byte scores for all 32 heads at 4,096 positions takes `32 × 4,096² × 2` bytes, or **1 GiB for one layer**. That excludes the probabilities. A [tiled implementation](/courses/llm-inference/systems/flashattention/) avoids keeping this square in main GPU memory. Don’t multiply this temporary by the layer count for ordinary sequential inference.

Now use eight KV heads and 32 layers. The [same cache budget as before](/courses/llm-inference/attention/sharing-keys/#count-bytes-per-token) gives **512 MiB per request across the stack**. Four requests retain **2 GiB**. With a 3 GiB KV budget there’s room for two more at that length in the ideal payload calculation, but no space left for those six replies to grow.

For a single new token, one layer reads 16 MiB of old and current KV payload if it loads each element exactly once and cannot reuse data from an earlier step. Divide 67.1 million operations by 16 MiB and you get about **4 operations per byte**. With 32 KV heads the same calculation gives 1 operation per byte. These are idealized ratios for attention alone. Cache hits, repeated reads, projection weights and other traffic change what the device actually transfers.

## Compare designs on equal terms

Here `G` counts KV heads, `W` is the window including the current position, `k` is the number selected and `r` is a feature width. The table assumes one layer, one sequence and equal key and value widths `d`. State is in elements, not bytes.

| Design | Work for one new position | Persistent state |
| --- | --- | --- |
| Dense MHA, tiled or not | Proportional to `HNd` | `2HNd` |
| GQA or MQA | `HNd` with fewer KV projections | `2GNd` |
| Window with grouped heads | `HWd` once the window fills | `2GWd` if older entries can be discarded |
| Selected keys | `Hkd` plus finding and gathering keys | Often the full history plus an index |
| MLA | Score every retained position, with width set by the implementation | `N × (latent width + rotary key width)` in the compact layout |
| Recurrent feature rule | `Hrd` plus feature computation | `Hr(d + 1)` for the two sums |

A fixed state isn’t always smaller. With `r = d = 128` and the same precision, a single recurrent head stores 16,512 elements. A single conventional KV head uses only 8,192 elements at 32 tokens. It overtakes the recurrent state at 65 tokens. Change the state precision or share KV heads and the crossover moves. This says nothing about which model is more accurate.

## Time a kernel, not a chatbot {#benchmark}

{{< lesson-script "bench_attention.py" >}}

This script uses PyTorch 2.7. It runs a CPU math baseline by default. Use `python bench_attention.py cuda` on a compatible NVIDIA GPU to compare PyTorch’s math and memory-efficient backends. It forces one backend at a time so an unsupported combination fails visibly. Neither setting requests the CUDA FlashAttention backend.

We time just the attention call on resident inputs. For a square prompt we request causal attention. The decode query is the final position and all supplied keys are valid, so there’s [no need for a triangle](/courses/llm-inference/attention/masks-and-positions/). The same keys and values serve every repetition. This is a warm, fixed-shape measurement, not a growing conversation.

```python
import sys
from statistics import median
from time import perf_counter
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

gpu = sys.argv[1:] == ['cuda']
device = 'cuda' if gpu else 'cpu'
dtype = torch.float16 if gpu else torch.float32
torch.manual_seed(17)
torch.set_num_threads(1)
backends = [SDPBackend.MATH]
if gpu:
    backends.append(SDPBackend.EFFICIENT_ATTENTION)
print(torch.__version__, torch.cuda.get_device_name() if gpu else 'CPU', dtype)

def sync():
    if gpu:
        torch.cuda.synchronize()

@torch.inference_mode()
def measure(n, prefill):
    m = n if prefill else 1
    q, k, v = [torch.randn(1, 4, size, 64, device=device, dtype=dtype)
               for size in (m, n, n)]
    def run():
        return sdpa(q, k, v, is_causal=prefill, dropout_p=0.)

    with sdpa_kernel(SDPBackend.MATH):
        ref = run()
    for backend in backends:
        with sdpa_kernel(backend):
            result = run()
            torch.testing.assert_close(result, ref, atol=2e-3, rtol=2e-3)
            error = (result - ref).abs().max().item()
            del result
            for _ in range(10):
                run()
            sync()
            if gpu:
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(21):
                sync()
                start = perf_counter()
                for _ in range(10):
                    run()
                sync()
                times.append((perf_counter() - start) * 1e6 / 10)
            extra = torch.cuda.max_memory_allocated() - baseline if gpu else None
            print(n, m, backend.name, round(median(times), 2), extra, error)

for length in (512, 2048):
    measure(length, True)
    measure(length, False)
```

The columns are key count, query count, backend, median microseconds per call, additional peak allocated bytes and maximum absolute difference from the math backend. `None` means the script doesn’t measure CPU peak memory. The comparison catches gross mismatches on these inputs. It doesn’t replace the [higher precision and gradient tests](/courses/llm-inference/attention/correctness/).

### Three trials on one workstation

These measurements come from three runs of the script in one process on an NVIDIA RTX A4500 with driver 576.02, Windows 11 and PyTorch 2.7.0+cu128. Each input used FP16, batch size 1, four heads and width 64. Each trial warmed up with 10 calls, then took the median of 21 groups of 10 calls. The table gives the middle of the three trial medians, with their range in parentheses. Times are in **microseconds per call**.

| Keys | Phase | Math | Memory-efficient |
| ---: | --- | ---: | ---: |
| 512 | Prefill | 314.6 (279.3 to 317.2) | 45.6 (45.2 to 54.9) |
| 512 | Decode | 239.5 (220.9 to 260.2) | 44.0 (43.8 to 51.3) |
| 2,048 | Prefill | 2,165.0 (2,138.8 to 2,172.4) | 136.1 (133.4 to 138.9) |
| 2,048 | Decode | 257.9 (215.6 to 272.4) | 101.4 (99.9 to 102.6) |

At 2,048 keys the extra peak allocation during prefill was about 168 MiB for math and 1 MiB for the memory-efficient path. For decode it was about 6.03 MiB and 512 bytes. The small number excludes all resident inputs, including the history itself. PyTorch’s allocator counters don’t measure traffic or total GPU memory. The largest absolute output difference across the four shapes was 0.0009765625.

Notice how close the two 512-key times are **within** the memory-efficient column, even though the prompt has 512 query rows and decode has one. These measurements include dispatch and synchronization overhead. They don’t isolate device execution time. Math ran first every time, and three repetitions on one card tell us little about other workloads. I wouldn’t use the ratio of these times to predict a chatbot’s speedup.

## Design a comparison you can use

Start with the current checkpoint and the lengths your application sees. Compare a short prompt, a typical prompt and a long one near the limit. Include lengths just below and above a tile boundary. Run one request, then a realistic concurrent batch. Vary head width, KV sharing and precision only when both methods support the same configuration. Count unsupported runs and out-of-memory failures.

For a kernel comparison keep projections, mask, scale, dropout, tensor layout and inputs identical. Record device, driver, software version, selected backend, warmup and repeat counts. Alternate run order across trials. Report the spread as well as the median. Include index construction, layout conversion and cache writes when those are part of the proposed method. A profiler can tell you whether the kernel actually skipped work.

For a model comparison, put [quality and uncertainty](/courses/llm-inference/attention/correctness/#quality) beside the timings. If an architecture changes the number of layers or parameters, show that too. Otherwise an apparent attention speedup could be a smaller network doing less work elsewhere.

### Back to the four conversations

If memory spikes only while reading a long prompt, try tiled attention or [chunked prefill](/courses/llm-inference/systems/batching-and-scheduling/#chunked-prefill-limits-uninterrupted-work). If the server stays full between tokens, inspect the [allocated cache blocks](/courses/llm-inference/systems/kv-cache-management/#reconcile-the-memory-numbers). A smaller temporary won’t free the retained histories. For a checkpoint you can’t retrain, look for unused allocation or identical [shareable prefixes](/courses/llm-inference/systems/kv-cache-graphs/) before changing the model.

Next, [follow a reply through the KV cache](/courses/llm-inference/systems/prefill-and-kv-cache/). When you’re ready to measure the whole service, replay the same arrivals and compare [time to first token, gaps and completed requests](/courses/llm-inference/systems/benchmarking-and-serving/). Then use [Latency Tuning](/courses/llm-inference/overview/latency/) and [Cost Management](/courses/llm-inference/overview/cost/) to decide if the change is worth keeping.
