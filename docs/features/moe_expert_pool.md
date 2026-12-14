# MoE expert offloading

`--moe-expert-pool-rows N` sets the initial resident expert budget per
layer and rank. The default, zero, leaves offloading disabled. A layer with
at most N local experts stays resident. The feature is independent of
whole-parameter offload and cannot be combined with Prefetch or UVA flags.

## Native kernel layouts

From a build of this branch, use a local checkpoint or a model ID.

```bash
vllm serve "$MODEL" --moe-expert-pool-rows 16 \
    --moe-expert-pool-backend native \
    --moe-expert-pool-policy layer-frequency
```

The standard vLLM `RoutedExperts` loader converts each layer with its own
quantization method. The native path keeps the packed gate/up and down
projections in pinned host memory. Biases and quantization metadata stay
with the original backend. GPU memory must fit the resident rows, one
full window per distinct projection layout and the conversion workspace.

For expert-major contiguous tensors, the planner deduplicates routes,
protects all current hits and admits a miss only if it outranks an idle
resident. Other misses use the window for this invocation alone. The
kernel reads its original logical expert IDs. Layers execute in order and
reuse the same window addresses. When routing happens inside the kernel
or EP dispatch hides the local IDs, the worker prepares every local row.
It copies an opaque, non-row-major projection as a whole.

The native path uses per-layer LRU for both LRU options. It uses decayed
hit counts for `layer-frequency`. The single-device path has no model name,
expert-count or top-k allowlist. Models that bypass `RoutedExperts` or
consume private weight buffers require their own integration. Use static
weights throughout serving. Live EPLB and concurrent weight replacement
are incompatible with shared windows.

For two GPUs, set `--tensor-parallel-size 2 --enable-expert-parallel`.
Use a single pipeline stage and one data replica. Other multi-GPU
topologies are rejected when expert offloading is enabled.

## Marlin pool

The default backend, `auto`, selects the shared pool for eligible
ModelOpt NVFP4 Marlin layers. Other layers use native staging.
Select `native` explicitly for heterogeneous Marlin layers or if the
shared bank would exceed Marlin's 32 GiB limit per weight tensor.

```bash
vllm serve "$MODEL" --moe-backend marlin \
    --moe-expert-pool-rows 64 --moe-expert-pool-policy layer-frequency \
    --moe-expert-pool-max-decode-lanes 512 \
    --moe-expert-pool-transfer balanced \
    --moe-expert-pool-fused-route-check \
    --moe-expert-pool-prefill-layout selective \
    --moe-expert-pool-prefill-min-tokens 0
```

The default `global-lru` policy lets layers evict each other's experts.
`layer-lru` and `layer-frequency` hold the row budget of each layer
constant. The latter decays scores by one sixteenth and credits each
distinct routed expert once per planned step. Graph capture and warm-up
do not determine the initial serving placement.

- The planner width counts tokens times top-k. Global LRU accepts 64
  or 128 lanes. Layer-local planning also accepts 256 or 512. For the
  128-expert, top-8 Marlin pool, `layer-frequency` additionally supports
  1,024 and 2,048 lanes. Staging needs at most one row per distinct expert.
  The balanced transfer kernel apportions thread blocks across the six
  weight and scale tensors by size.
- When a layer's staging area can hold every expert and its expert count
  is a power of two, the layer-local path can stage cold rows without
  changing residency. `MOE_STAGE_MIN_ROWS` and `MOE_STAGE_MAX_ROWS` set
  the inclusive token range, defaulting to 65 through 128. Explicitly
  selecting a wider plan enables admission above 512 routes up to the
  configured planner capacity, even within this read-only range.
- The default `partition` prefill runs separate resident and cold work.
  `selective` assembles the next layer's complete window from GPU and
  host rows on a copy stream. `selective-sync` runs on the compute
  stream. `dense-dma` copies all rows from the host. Packed windows reuse
  decode staging if it fits a layer. Allow space for up to two full
  layer buffers. Disable prefill staging with
  `--no-moe-expert-pool-prefill-staging`.
- Optional JSON inputs include `--moe-expert-pool-profile` for initial
  resident IDs, `--moe-expert-pool-decode-plan` for planned versus direct
  reads, and `--moe-expert-pool-prefill-plan` for the `calibrated` layout.
  Their validation and schemas are in `residency.py`, `decode_dispatch.py`
  and `packed_prefill.py` under `vllm/model_executor/layers/fused_moe/expert_pool`.

### Pipelined decode on a single RTX 5090

For Qwen3-30B-A3B-NVFP4 with the Marlin backend, select
`--moe-expert-pool-transfer pipelined` together with `layer-frequency`.

```bash
vllm serve "$MODEL" --moe-backend marlin --dtype bfloat16 \
    --moe-expert-pool-rows 64 --moe-expert-pool-policy layer-frequency \
    --moe-expert-pool-max-decode-lanes 1024 \
    --moe-expert-pool-transfer pipelined \
    --moe-expert-pool-fused-route-check \
    --moe-expert-pool-prefill-layout selective \
    --moe-expert-pool-prefill-min-tokens 512 \
    --max-num-seqs 128 --max-num-batched-tokens 4096 --max-model-len 2176 \
    --kv-cache-memory-bytes 15032385536 --kv-cache-dtype fp8_e4m3 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

The GPU planner keeps one list of distinct misses. Each entry gives the
expert to read from pinned memory and the destination row in the shared
GPU bank. A promotion writes its new resident row. A temporary miss writes
a staging row. Hits stay in place.

1. A copy stream waits for the plan and the previous layer's last reader.
   It gathers gate/up weights, group scales and global scales for the listed
   rows. It records a CUDA event and starts gathering the same rows' down
   weights and two scales.
2. The compute stream prepares Marlin route blocks. With 1–7 token rows,
   the planner emits the padded blocks itself from the expert histogram.
   At larger sizes, the standard alignment runs on logical IDs and the
   pool translates one ID per block.
3. With 8–64 token rows, the compute stream runs both projections for
   resident hits while the copy stream fills pending rows. The current
   miss list identifies pending rows, including newly admitted experts.
   The two passes keep each block at its original position, mask the other
   pass's lanes and write disjoint outputs. An empty pass has zero blocks.
4. The pass that needs host data waits for the gate/up event. After gate/up
   and activation, it waits for the down transfer before reading those
   weights. The compute stream has now joined the copy stream before
   staging can be reused.
5. Each valid lane now has one weighted output. The top-8 reduction
   masks unwritten padding in the BF16 output buffer, saving a separate
   clear before the bank passes. It combines lanes `i` and `i + 4` in
   FP32 and accumulates those four pairs in order.

The original router and Marlin GEMMs are unchanged. The pipeline targets
the Qwen3-30B-A3B packed layout. All layers share one copy stream and
2,820 bytes of int32 scratch for short steps. The split also needs one
temporary list of lane indices, block IDs and a padded count. No extra
expert rows are allocated. Prefill staging keeps its own schedule.

Choose the lane cap independently of the transfer mode. The dispatch
size includes CUDA graph padding. Routes marked `-1` receive no credit.
The pool chooses a path by the input row count, so short prefill tails
and mixed steps of the same size can also enter the planner.
For ordinary top-8 decode, set `--max-num-seqs` high enough for the
target batch size and provision KV memory separately.

| Maximum lanes | Planned token rows | Placement with the default read-only bounds |
| ---: | ---: | --- |
| 512 | 64 | Stage misses for 65–128 rows without updating heat or residency. |
| 1,024 | 128 | Update heat and allow promotions through 128 rows. |
| 2,048 | 256 | Extend the same policy through 256 rows when the scheduler permits. |

At full capacity, increasing the cap from 512 to 1,024 or 2,048 adds
96 KiB or 288 KiB of int32 route storage across 48 layers, respectively.
The 128 staging rows are shared across layers in all three cases.
Select `balanced` and 512 lanes to restore the earlier execution and
admission settings. See `benchmarks/expert_pool/layer_local/pipelined.md`
for the measurements and the difference between fresh and warm placement.

## BF16 EP experiment

The separate Qwen3.6 worker uses two GPUs on one Linux host. It first
loads the full checkpoint shards and then replaces the expert weights,
so peak startup memory exceeds steady-state residency. Use a local BF16
safetensors checkpoint with fused gate/up and down tensors. The input to
the placement utility is a NumPy array with one nonnegative route count
for each layer and each of its 256 experts. To try uniform counts, save
`np.ones((40, 256), dtype=np.int64)` for the 40-layer checkpoint. The
measurements used a calibrated histogram.

Run from the source checkout. Leave `--moe-expert-pool-rows` unset for
this worker because it manages its own weights.

```bash
python -m examples.moe_offload_ep.layout --counts "$COUNTS" --output layout.npy
MOE_EP_LAYOUT="$PWD/layout.npy" MOE_EP_POLICY=freq-balance \
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    vllm serve "$MODEL" --language-model-only --dtype bfloat16 \
    --tensor-parallel-size 2 --enable-expert-parallel \
    --moe-backend flashinfer_cutlass \
    --worker-cls examples.moe_offload_ep.worker.Worker
```

`MOE_EP_POLICY` accepts `static-fixed`, `static-balance`, `freq-fixed`
and `freq-balance`. Frequency admission changes residency on the home rank.
Balancing assigns temporary cold rows to either rank after accounting for
promotions. Wide batches freeze residency and prefetch the next layer.
`MOE_EP_PREFILL_MIN_ROWS` defaults to the sequence limit plus one.

## Original shared-pool experiment

Qwen3.8-Flash-Next NVFP4 with 258 rows per layer (about a 32 GiB bank),
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`, 4096
context, one request, and 768 MiB fixed KV cache: decode about 65 tok/s
(median of three fresh server launches per condition). Measurements used
an RTX PRO 6000 Blackwell Max-Q with approximately 48 GiB available GPU
memory and a 100 GiB host-memory limit, at production commit `27e2470a`.
They are not measurements on RTX 6000 Ada.

With 512-token prefill chunks, staging used an additional 2.64 GiB of GPU
memory and had a median measured-request TTFT of 9.3 seconds, versus
6.9 seconds with staging disabled; decode throughput was similar. This
workload does not establish a long-input prefill speedup.

See `benchmarks/expert_pool/README.md` for the exact launch, sampling,
per-run results, and the separately identified historical deferred-PLE
measurements. Generated continuations differed across fresh launches, so
these are response-throughput measurements for fixed input prompts.
