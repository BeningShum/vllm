# Layer-local MoE expert offloading

These measurements come from the original GPU experiments. The code in this
branch was subsequently reorganized and checked on CPU. The tables do not
measure the new native-layout staging path.

## Qwen3-30B-A3B-NVFP4 on one RTX 5090

Marlin, batch 128, 2,048 input tokens and 96 output tokens per request.
All methods used identical prompts and forced continuations.
The two expert pools each held 3,072 resident rows across 48 layers.
Native Prefetch offloaded 8,153,800,704 bytes of weights. Staging memory
differed and vLLM sized the FP8 KV cache separately for each method.
The PR baseline used the runtime changes from
[#56177 at 39e2841](https://github.com/vllm-project/vllm/pull/56177)
on vLLM `62d4bc3`.

| Method | Steady decode (tok/s) | Full batch (output tok/s) | TPOT (ms) | TTFT p50 / p95 (s) |
| --- | ---: | ---: | ---: | ---: |
| Layer-local residency and selective staging | 1,035.1 | 483.7 | 123.7 | 8.14 / 15.34 |
| PR #56177 shared pool | 952.7 | 409.0 | 134.4 | 9.91 / 18.63 |
| vLLM Prefetch, step 2 | 802.3 | 500.4 | 159.5 | 4.87 / 9.18 |

Values are medians of three trials per method. After all requests received
their first token, we skipped four decode steps and timed 22 steps at full
batch size. No request was preempted. The PR baseline's three TPOT values
were 197.0, 134.4 and 133.3 ms. Full-batch throughput counts output tokens
from submission through the last completion.

Layer-local staging improved steady decode throughput by 8.6% over the PR
and 29.0% over Prefetch. Prefetch had the lowest TTFT and the highest
full-batch throughput. These comparisons include changes to planning,
transfer scheduling and prefill staging together.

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
Prefetch still had lower TTFT. At batch 128, median TTFT was 5.34 s for
Prefetch and 6.90 s for balanced placement.
