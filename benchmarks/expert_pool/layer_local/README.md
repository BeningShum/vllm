# Layer-local MoE expert offloading

These results come from the original GPU experiments. The subsequent
native-layout extension has only been tested on CPU.

## Qwen3-30B-A3B-NVFP4 on one RTX 5090

The [pipelined decode experiment](pipelined.md) isolates the effect of
projection staging and route preparation at an equal resident and KV
budget. The earlier comparisons below used separate KV sizing.

All three methods used Marlin. Both expert pools had a budget of 3,072
resident rows across 48 layers. Staging memory differed across methods,
and vLLM sized the KV cache separately for each. The PR baseline used the runtime
changes from [#56177 at `39e2841`](https://github.com/vllm-project/vllm/pull/56177)
on vLLM `62d4bc3`.

### Fixed-batch decode

Batch 128, 2,048 input tokens and 96 output tokens per request. All methods
used identical prompts and forced continuations. Native Prefetch offloaded
8,153,800,704 bytes of expert weights. Once every request had
received its first token, we skipped four decode steps and timed 22 steps
at full batch size. The table shows medians across three trials per method.

| Method | Steady decode (tok/s) | TPOT (ms) |
| --- | ---: | ---: |
| **Layer-local residency + selective staging** | **1,035.1** | **123.7** |
| PR #56177 shared pool | 952.7 | 134.4 |
| Native Prefetch (step 2) | 802.3 | 159.5 |

Steady-state decode throughput improved by **8.6%** over the PR and
**29.0%** over native Prefetch. Prefetch had lower TTFT in this fixed-batch test.

### ShareGPT HTTP replay

We replayed 200 requests assembled from ShareGPT conversations over HTTP.
Prompts ranged from 600 to 1,400 tokens and averaged 1,000 tokens.
Responses averaged 296.3 tokens. All three methods received the same
prompts, requested output lengths and synthetic Poisson arrival schedule
(target 1.0 request/s, seed 237842). Each run allowed up to 64 concurrent
sequences and 4,096 scheduled tokens per step, with prefix caching disabled.

| Method | Mean TTFT (ms) | P95 TTFT (ms) | Completed requests/s | Output tok/s |
| --- | ---: | ---: | ---: | ---: |
| **Layer-local residency + selective staging** | **222.83** | **321.21** | **0.880** | **260.82** |
| PR #56177 shared pool | 392.04 | 566.85 | 0.854 | 252.95 |
| Native Prefetch (step 2) | 261.68 | 342.66 | 0.687 | 203.53 |

Mean TTFT fell by **43.2%** relative to the PR and **14.8%** relative to
native Prefetch. P95 TTFT fell by **43.3%** and **6.3%**, respectively.

TTFT runs from each HTTP POST to the first streamed token. Both throughput
columns cover the interval from the first POST through the last completion,
including time to drain outstanding requests. Each method completed all
200 requests in one replay with zero preemptions.

## Qwen3.6-35B-A3B BF16 on two RTX PRO 6000 GPUs

TP 2, EP 2, top-8 routing, 2,048-token prompts with matched continuations,
48 GiB of KV cache per GPU and 16,384 scheduled tokens per step at most.
Each GPU retained 15 GiB of expert weights. The layer-local worker used
64 resident experts per layer per rank and a shared 60 GiB host copy.
Both the worker and step-2 Prefetch used 1.5 GiB of staging per GPU.
Online EPLB was off.

Each cell reports **aggregate decode tok/s / TPOT in ms**. For each batch
size and method, we ran two trials of 56 full-batch decode steps following
the final first token. We divided total output tokens by elapsed time over
the 48 timed steps per trial, pooling both trials.

| Method | Batch 128 | Batch 256 | Batch 512 |
| --- | ---: | ---: | ---: |
| Fixed residency, fixed ownership | 532 / 240.6 | 832 / 307.9 | 1,332 / 384.5 |
| Frequency admission, fixed ownership | 768 / 166.7 | 997 / 256.9 | 1,447 / 353.9 |
| Frequency admission, balanced temporary rows | 814 / 157.2 | 1,042 / 245.8 | 1,488 / 344.0 |
| vLLM Prefetch, step 2 | 338 / 379.1 | 670 / 381.8 | 1,296 / 395.0 |
| vLLM UVA | 500 / 256.0 | 745 / 343.5 | 1,011 / 506.2 |

With fixed ownership, frequency admission reduced explicit decode weight
transfers by 37.5%, 22.6% and 11.0% across the three batch sizes. Balancing
temporary rows between ranks further reduced TPOT by 5.7%, 4.3% and 2.8%.
