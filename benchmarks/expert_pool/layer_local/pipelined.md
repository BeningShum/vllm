# Pipelined expert-pool decode on one RTX 5090

The pipelined mode schedules GPU weight reads around layer-local expert
admission. This comparison uses Qwen3-30B-A3B-NVFP4 and the existing Marlin
kernels. The reference for engine runs is `balanced` at `0224dcb874`. The
default transfer mode and lane cap stay unchanged.

## Setup

- One RTX 5090, PCIe 5.0 x16, PyTorch 2.14.0+cu130 and Triton 3.8.0.
  BF16 activations and FP8 E4M3 KV cache. The main comparison uses 14 GiB
  of KV memory with 4,778 blocks of 64 tokens, including the reserved
  null block. A batch of 128 needs at most
  4,352 blocks for 2,048 input and 96 generated tokens per request.
- Each of 48 layers retains 64 of its 128 experts. The 3,072 resident
  rows cost 8,153,751,552 bytes. Each shared 128-row buffer costs
  339,739,648 bytes. Selective prefill reuses decode staging and allocates
  one additional buffer. The resident and staging budgets match across modes.
  With eight graph sizes from 1 to 128, vLLM logged about 0.11 GiB for
  graph capture in the reference and 0.17 GiB with the pipeline. These
  are changes in free GPU memory across capture, including runtime overhead.
- Both modes use top-8 routing, layer-local frequency admission, the fused
  route check flag and a 512-lane cap in the operator comparison. For
  65–128 tokens both use read-only placement. The reference uses its
  generic route check above 512 lanes. The pipeline extends the fused
  check to 2,048 lanes. Raising the admission cap is a separate experiment.

## MoE time at identical placement and inputs

For each batch size we recorded 22 consecutive full decode steps from
an eager engine. We kept all 48 layers' hidden states, router weights
and IDs on the GPU. Before each replay we restored both the placement
tables and actual expert data in the bank. We captured a CUDA graph of
the 48 pool calls per step, including planning, staging, both projections,
activation and reduction. CUDA events excluded the reset, input reload,
attention, router and sampler. Each value is the median of five trial
means in milliseconds per 48 layers. The order of the variants changed
between trials.

| Batch | Balanced | Pipelined | Time saved | Rows copied per 22 steps in each mode |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.150 | 3.424 | 33.51% | 902 |
| 2 | 5.161 | 3.398 | 34.17% | 718 |
| 4 | 7.138 | 5.100 | 28.55% | 1,302 |
| 8 | 15.423 | 11.619 | 24.66% | 4,297 |
| 16 | 27.788 | 22.315 | 19.70% | 8,993 |
| 32 | 45.757 | 38.993 | 14.78% | 16,146 |
| 64 | 75.611 | 67.358 | 10.91% | 28,263 |
| 128 | 100.496 | 90.989 | 9.46% | 38,046 |

All 8,448 layer calls agreed on physical maps and copy lists, totaling
98,667 rows per mode. Batches 1, 2, 4 and 8 produced identical BF16 outputs.
At batches 16–128 the largest relative L2 error was 1.85e-5. Repeating
the reference gave up to 1.77e-5.

We repeated the paired measurement on 105 other prompts. For each of
seven groups we used disjoint inputs for batches 1, 2, 4 and 8. Taking
the median of three trials per case and then the median reduction
over groups gave 39.6%, 31.4%, 25.2% and 23.6%, respectively. All 28 cases
were faster. Every BF16 output element matched in this check.

### What saved time

In a separate batch-1 ablation, block remapping alone reduced the
48-layer time from 5.117 to 4.058 ms. Two serial projection gathers
took 4.122 ms. Running gate/up while gathering down weights
brought it to 3.599 ms. Emitting blocks in the
planner brought it to 3.487 ms. These five-trial medians came from an
earlier trace before the reduction change. The percentages below compare
variants on the same trace as the main table.

- The planner can use its histogram to emit Marlin blocks directly
  for 1–7 tokens. Other batches align logical IDs and remap once per
  block. Each miss is gathered in two stages, gate/up and down.
- With the projection overlap enabled in both arms, doing the hits
  early saved another 4.72%, 3.51%, 2.34% and 1.17% of MoE time at batches
  8, 16, 32 and 64. At 128 the extra pass saved 0.49% on this trace.
  We only use the extra pass at 8–64.
- The final reduction skips unwritten padding and uses four FP32 partial
  sums. Replacing a full buffer clear and `torch.sum` with this step
  saved 1.22–2.45% at batches 1–8, keeping the rest of the pipeline fixed.

We checked graph dependencies on 16 steps on layer 13 for seven batch
sizes. Each projection depended on its own gather. The next use of
staging followed the previous consumer. At batch 8, resident GEMMs
overlapped the two gathers by about 57 microseconds per step on average.
The gate/up GEMM for pending rows overlapped the down gather by about
22 microseconds. These overlaps describe one layer. Contention and other
work affect the net savings.

## Full engine decode

Cells show aggregate output tokens/s and TPOT in milliseconds. A uses
`balanced` with 512 lanes. B uses `pipelined` with 512 lanes. C increases
the cap to 1,024 with the same pipeline. Throughput changes use unrounded
times. At a fixed batch size, throughput is `1000 * batch / TPOT_ms`.

Each request had a 2,048-token prompt and a fixed 96-token continuation.
We timed 22 consecutive full engine steps after all first tokens arrived
and four more full steps finished. We used synchronous scheduling and
disabled prefix caching. The two process launches per mode ran three and
two trials, alternating increasing and decreasing batch order. We kept
the placement between batches. Values are medians over the five trials.
This includes model execution, scheduling and forced sampling. It excludes
prefill and network time. Different processes can take different routes.

| Batch | A, 512 | B, 512 | C, 1,024 | B vs A throughput | C vs A throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 112.9 / 8.86 | 139.5 / 7.17 | 139.8 / 7.15 | +23.61% | +23.85% |
| 2 | 181.0 / 11.05 | 215.4 / 9.28 | 214.5 / 9.32 | +19.03% | +18.50% |
| 4 | 309.2 / 12.94 | 367.5 / 10.88 | 366.5 / 10.91 | +18.85% | +18.51% |
| 8 | 363.4 / 22.01 | 448.5 / 17.84 | 448.7 / 17.83 | +23.41% | +23.46% |
| 16 | 451.9 / 35.40 | 536.9 / 29.80 | 535.1 / 29.90 | +18.79% | +18.41% |
| 32 | 571.2 / 56.02 | 656.8 / 48.72 | 655.4 / 48.83 | +14.98% | +14.73% |
| 64 | 715.7 / 89.42 | 793.6 / 80.65 | 791.6 / 80.85 | +10.88% | +10.61% |
| 128 | 1,041.8 / 122.87 | 1,129.1 / 113.36 | 1,130.7 / 113.20 | +8.39% | +8.54% |

Several baseline batches were slower during the first trial of the
second launch. We retained every measurement. Dropping the first
trial of each process in both arms as a sensitivity check gave
21.0%, 18.7%, 18.3% and 21.6% more throughput for B over A at
batches 1, 2, 4 and 8.

### Greedy decode with asynchronous scheduling

These trials used a separate engine process with asynchronous scheduling
and free generation at temperature zero, ignoring EOS. Each request had
2,048 input and 96 output tokens. We timed 72 full steps after the same
warm-up and took the median of three trials. No requests were preempted.

| Batch | A, 512 | B, 512 | C, 1,024 | B vs A throughput | C vs A throughput |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 159.7 / 6.26 | 211.6 / 4.73 | 207.6 / 4.82 | +32.48% | +29.97% |
| 2 | 243.7 / 8.21 | 314.1 / 6.37 | 308.2 / 6.49 | +28.88% | +26.46% |
| 4 | 353.6 / 11.31 | 434.2 / 9.21 | 438.0 / 9.13 | +22.82% | +23.89% |
| 8 | 421.4 / 18.99 | 519.5 / 15.40 | 533.9 / 14.98 | +23.29% | +26.71% |
| 16 | 497.8 / 32.14 | 595.0 / 26.89 | 585.9 / 27.31 | +19.53% | +17.71% |
| 32 | 599.9 / 53.34 | 668.2 / 47.89 | 673.6 / 47.51 | +11.39% | +12.28% |

In separate new processes we submitted batches of 128, 128, 8, 1,
128, 8 and 1 requests in that order. We measured 22 full steps for each
batch of 128. Increasing the cap from 512 to 1,024 with the pipeline
changed throughput by +33.3%, +1.3% and +2.0% respectively for those three
large batches. Each was a single observation with natural placement.

### Shrinking batches

Three consecutive bursts of 128 requests used different subsets of
1,024-token prompts and fixed continuations of 42–96 tokens. Each burst
drained to one request. After all first tokens arrived, the three bursts
produced 15,954 tokens in 21.96 s (A), 19.85 s (B) and 18.38 s (C).
Throughput increased by 10.6% for B and 19.4% for C relative to A.
Most of the additional improvement from wide admission came in the first
burst. We checked identical active batch sizes at every measured step.
These trials included per-step copy counters.

### Output checks

A fixed continuation controls the benchmark workload. To check outputs
we recorded the argmax and target log probability **before** forcing
each token. In 24,480 positions, two independent baseline runs disagreed
on 765 argmax tokens. The pipeline differed from these runs on 737 and 709
positions. Greedy sequences at batches 8 and 16 also diverged between
baseline runs. In a separate diagnostic we sorted lane IDs within each
expert on both sides. All argmax tokens and target log probabilities
then matched for both lane caps. This extra sort is excluded from
production and timing. These checks do not measure task accuracy.

We also tried 48 short prompts from Dolly and GSM8K. At batch 1,
37 of 48 greedy continuations differed between reference launches and
42 of 48 differed between the reference and the pipeline at 512 lanes.
Fixing the order within experts on both sides eliminated all differences
in generated tokens at batches 1 and 8 and in groups of up to 13
requests with different generation lengths. This
supports rounding from execution order as the source of divergence.
Small prompt-processing differences can affect single-token decode.

## Admission above 512 lanes

The existing read-only range begins at 65 tokens. Simply widening a
route array would leave that range in effect. The explicit 1,024-lane
option lets 65–128 tokens use the frequency planner. It still credits
a distinct expert once per step and protects all current hits.

We held the transfer mode at `pipelined` and counted expert rows for 22
steps after four warm-up steps. Both runs used the same 2,048-token
prompts and 96-token continuations. Just before warm-up, we restored
either experts 0–63 and zero heat in every layer (one cold trial) or
a shared placement and score snapshot following a batch of 64 (median
of three warm trials). The table reports engine TPOT in milliseconds.

| Batch | Cold, 512 | Cold, 1,024 | Warm, 512 | Warm, 1,024 | Warm rows per step, 512 → 1,024 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 124.48 | 82.86 | 84.20 | 82.90 | 1,320 → 1,291 |
| 80 | 130.52 | 93.35 | 93.56 | 92.63 | 1,466 → 1,447 |
| 96 | 137.95 | 103.71 | 103.03 | 102.45 | 1,604 → 1,594 |
| 112 | 138.52 | 110.27 | 109.61 | 109.60 | 1,693 → 1,689 |
| 128 | 145.20 | 115.09 | 114.13 | 113.77 | 1,731 → 1,727 |

In fresh processes without restoring a placement, the first group of
128 requests measured 145.40 ms at 512 lanes and 114.06 ms at 1,024. For the
next group the times were 114.16 and 112.69 ms. These correspond to
27.48% and 1.30% higher throughput, respectively. As requests finish and the
batch shrinks, the 512-lane planner can also warm up. Once warm, the
effect of wider admission is small.

We replayed the warm batch-128 read-only trace with the same router IDs.
Each layer touched 99.87 distinct experts on average. With 64 resident
rows and temporary staging, a layer must fetch at least
`max(0, distinct_experts - 64)` rows. Summing this bound across layers
and averaging across 22 steps gave 1,721.86 rows. The frequency planner
fetched 1,728.09 rows. Perfect placement could save at most another
0.36% of the row transfers for this trace and storage model.

For 2,048 lanes we compared to the same pipeline with the read-only
range extended through 256. We used 16.5 GiB of KV cache and one trial
per state. Batch 160 used 2,048 input tokens. Batches 192 and 256 used
1,024. All generated 96 tokens per request. With cold placement,
throughput improved by 17.4–23.4%. Warm changes ranged from
+0.2% to +0.3%. Compare times only within each workload.

## Reproduction

Run the benchmarks from this checkout with a local model. Provide JSON
token IDs. The prompts file must have a `prefill` array of 128 prompts
of 2,048 tokens each, or contain that array directly. The targets file
must contain 128 continuations of 96 tokens. Generate the targets once,
then reuse both files. The engine benchmark checks all returned tokens
and reports both file hashes.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=8 MOE_STAGE_MIN_ROWS=65 MOE_STAGE_MAX_ROWS=128
bench=benchmarks/expert_pool/layer_local
common=(--model "$MODEL" --prompts "$PROMPTS" --targets "$TARGETS")
.venv/bin/python "$bench/replay.py" "${common[@]}" --trials 5 \
    --output replay.json
for n in 3 2; do
    for pair in balanced-512 pipelined-512 pipelined-1024; do
        .venv/bin/python "$bench/decode.py" "${common[@]}" \
            --transfer "${pair%-*}" --max-decode-lanes "${pair#*-}" \
            --trials "$n" --output "$pair-$n.json"
    done
done
```

The replay script alternates the two modes, checks each source and
destination list as well as the physical maps and final tables, and
reports numerical differences before timing. The development runs above
also included an independent repeat of the reference and diagnostic
variants in the replay order. Those variants are excluded from the
two-mode reproducer. A fresh run matched all 98,670 source and
destination pairs between modes. Time reductions at all eight sizes were within 0.25 percentage
points of the MoE table. Only the inputs within a given paired replay
are guaranteed identical. Alignment order can vary across launches.

The measurements used Dolly-derived prompts assembled with seed 50906177
and continuations from a previous baseline run. The input files are
external to the repository. Their SHA-256 digests are
`35f5ec4e6c3219f4e9c95ba56fbc9c7491f3e0180caaa56399a462c29225c5b5` and
`95ca309b21475577cb9aac51aa9eeddc908dbfdec7f42f869e1875dbf6b65c63`,
respectively. Different prompts or continuations can change the expert
hit rate and the measured benefit.

For the admission comparison, keep `--transfer pipelined` and change only
`--max-decode-lanes`. For example, use `--batches 128` in two fresh
processes with caps of 512 and 1024. To cover 256 sequences, provide
256 distinct prompts of 1,024 tokens and their corresponding targets,
choose `--batches 256 --input-length 1024 --kv-cache-mib 16896` and
use `--max-decode-lanes 2048` for wide admission. Set
`MOE_STAGE_MAX_ROWS=256` in both runs to compare with read-only staging
at that size. The scheduler limit and KV capacity must also cover the batch.
The benchmark schedules up to 4,096 tokens per step through 128 sequences
and 6,144 above that. At 160 sequences of 2,048 input tokens, the smaller
budget left just 14 full decode steps. The benchmark rejects short windows.
