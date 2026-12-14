# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare decode transfer and admission modes on fixed token sequences."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from vllm import EngineArgs, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
OUTPUT = 96
WARMUP = 4
STEPS = 22


class FixedContinuation(LogitsProcessor):
    """Force a token sequence for performance comparisons only."""

    def __init__(self, vllm_config, req_states):
        self.state = req_states
        self.tokens = torch.full(
            (req_states.max_num_reqs, OUTPUT),
            -1,
            dtype=torch.long,
            device=req_states.device,
        )

    def add_request(self, req_idx, sampling_params):
        tokens = (sampling_params.extra_args or {}).get("continuation")
        if tokens is None:
            self.tokens[req_idx].fill_(-1)
            return False
        self.tokens[req_idx].copy_(torch.tensor(tokens, device=self.tokens.device))
        return True

    def apply(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.long()
        pos = ctx.pos.long() + 1 - self.state.prompt_len.gpu[slots]
        target = self.tokens[slots, pos.clamp(0, OUTPUT - 1)]
        index = target.clamp_min(0).unsqueeze(1)
        before = logits.gather(1, index).squeeze(1)
        logits.scatter_(1, index, torch.where(target >= 0, 1e20, before).unsqueeze(1))
        return logits


def measure(engine, prompts, targets, batch, trial, observer=None):
    ids = [f"{trial}-{batch}-{i}" for i in range(batch)]
    seen = {key: [] for key in ids}
    for i, key in enumerate(ids):
        params = SamplingParams(
            temperature=0,
            max_tokens=OUTPUT,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
            extra_args={"continuation": targets[i]},
        )
        engine.add_request(
            key, {"type": "token", "prompt_token_ids": prompts[i]}, params
        )
    full = False
    times = []
    while engine.has_unfinished_requests():
        if observer is not None:
            observer(full and WARMUP <= len(times) < WARMUP + STEPS)
        result = engine.step()
        now = time.perf_counter()
        for item in result:
            seen[item.request_id].extend(item.outputs[0].token_ids)
        if full and len(times) < WARMUP + STEPS:
            if len(result) != batch or any(
                len(r.outputs[0].token_ids) != 1 for r in result
            ):
                raise RuntimeError("Incomplete decode batch in measurement window")
            times.append(now)
        elif not full:
            full = all(seen.values())
    if len(times) != WARMUP + STEPS or list(seen.values()) != targets[:batch]:
        raise RuntimeError("Short measurement window or continuation mismatch")
    tpot = (times[-1] - times[WARMUP - 1]) / STEPS
    return {
        "batch": batch,
        "trial": trial,
        "ms": 1000 * tpot,
        "tok_s": batch / tpot,
        "step_ms": [
            (end - begin) * 1000
            for begin, end in zip(times[WARMUP - 1 : -1], times[WARMUP:], strict=True)
        ],
    }


def setup(description, *, replay=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    if not replay:
        parser.add_argument(
            "--transfer", required=True, choices=("balanced", "pipelined")
        )
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=SIZES)
    parser.add_argument(
        "--max-decode-lanes", type=int, choices=(512, 1024, 2048), default=512
    )
    parser.add_argument("--input-length", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--kv-cache-mib", type=int, default=14 * 1024)
    args = parser.parse_args()
    batches = args.batches
    if len(set(batches)) != len(batches) or min(batches) < 1 or max(batches) > 256:
        parser.error("Provide distinct batch sizes between 1 and 256")
    requests = max(batches)
    capture = sorted(set(SIZES).union(batches))
    prompts = json.loads(args.prompts.read_text())
    if isinstance(prompts, dict):
        prompts = prompts["prefill"]
    prompts = prompts[:requests]
    targets = json.loads(args.targets.read_text())[:requests]
    for rows, width in ((prompts, args.input_length), (targets, OUTPUT)):
        if len(rows) != requests or any(len(x) != width for x in rows):
            parser.error(f"Expected {requests} rows of {width} token IDs")
    if args.kv_cache_mib <= 0:
        parser.error("Specify a positive KV allocation")
    if args.trials < 1 or args.output.exists():
        parser.error("Use a positive trial count and a new output path")
    config = EngineArgs(
        model=args.model,
        distributed_executor_backend="uni",
        dtype="bfloat16",
        moe_backend="marlin",
        seed=50906177,
        max_model_len=2176,
        max_num_seqs=max(capture),
        # Keep 26 full decode steps after the last prompt finishes.
        # At 160 x 2048 a budget of 4096 leaves only 14 such steps.
        max_num_batched_tokens=6144 if requests > 128 else 4096,
        kv_cache_memory_bytes=args.kv_cache_mib << 20,
        kv_cache_dtype="fp8_e4m3",
        async_scheduling=False,
        enable_prefix_caching=False,
        enforce_eager=replay,
        compilation_config={}
        if replay
        else {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": capture,
        },
        logits_processors=[FixedContinuation],
        moe_expert_pool_rows=64,
        moe_expert_pool_policy="layer-frequency",
        moe_expert_pool_max_decode_lanes=args.max_decode_lanes,
        moe_expert_pool_transfer="pipelined" if replay else args.transfer,
        moe_expert_pool_fused_route_check=True,
        moe_expert_pool_prefill_staging=True,
        moe_expert_pool_prefill_min_tokens=512,
        moe_expert_pool_prefill_layout="selective",
    )
    return args, config, prompts, targets


def main():
    args, config, prompts, targets = setup(__doc__)
    engine = LLMEngine.from_engine_args(config)
    batches = args.batches
    samples = []
    for trial in range(args.trials):
        for size in batches if trial % 2 == 0 else batches[::-1]:
            row = measure(engine, prompts, targets, size, trial)
            print({k: v for k, v in row.items() if k != "step_ms"}, flush=True)
            samples.append(row)
    medians = {
        b: {
            k: statistics.median(s[k] for s in samples if s["batch"] == b)
            for k in ("ms", "tok_s")
        }
        for b in batches
    }
    report = {
        "model": args.model,
        "transfer": args.transfer,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "kv_dtype": str(engine.vllm_config.cache_config.cache_dtype),
        "kv_bytes": config.kv_cache_memory_bytes,
        "input": args.input_length,
        "lanes": args.max_decode_lanes,
        "graph_sizes": sorted(set(SIZES).union(batches)),
        "max_num_batched_tokens": config.max_num_batched_tokens,
        "output": OUTPUT,
        "prompt_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "target_sha256": hashlib.sha256(args.targets.read_bytes()).hexdigest(),
        "warmup": WARMUP,
        "steps": STEPS,
        "medians": medians,
        "samples": samples,
    }
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)


if __name__ == "__main__":
    main()
