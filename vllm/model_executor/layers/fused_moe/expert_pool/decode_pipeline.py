# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage one decode miss list in the order Marlin consumes its projections."""

import torch

from vllm.model_executor.layers.fused_moe.expert_pool.row_transfer import RowTransfer
from vllm.model_executor.layers.fused_moe.expert_pool.tables import StepBuffers
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_projection(
    host_w,
    host_s,
    host_g,
    bank_w,
    bank_s,
    bank_g,
    src,
    dst,
    count,
    W: tl.constexpr,
    S: tl.constexpr,
    TILE: tl.constexpr,
    CTAS: tl.constexpr,
):
    # W and S count 32-bit words per packed weight and group-scale row.
    tl.static_assert(W % TILE == 0 and S % TILE == 0)
    pid = tl.program_id(0)
    n = tl.load(count)
    if pid == CTAS:
        # One word per expert. Gather the whole list in parallel.
        i = tl.arange(0, 128)
        valid = i < n
        x = tl.load(src + i, valid, 0)
        y = tl.load(dst + i, valid, 0)
        tl.store(bank_g + y, tl.load(host_g + x, valid, 0), valid)
    else:
        tiles: tl.constexpr = (W + S) // TILE
        task = pid
        while task < n * tiles:
            slot = task // tiles
            start = task % tiles * TILE
            x = tl.load(src + slot).to(tl.int64)
            y = tl.load(dst + slot).to(tl.int64)
            col = start + tl.arange(0, TILE)
            if start < W:
                tl.store(bank_w + y * W + col, tl.load(host_w + x * W + col))
            else:
                scale = col - W
                tl.store(bank_s + y * S + scale, tl.load(host_s + x * S + scale))
            task += CTAS


def _copy(transfer: RowTransfer, plan: StepBuffers, i: int) -> None:
    # TENSORS interleaves the two projections in each weight/scale pair.
    h, b = transfer.host, transfer.bank
    # 24 two-warp CTAs sustain PCIe reads on the 5090 while leaving
    # SM capacity for the other projection. One more handles scalar scales.
    ctas = 24
    _gather_projection[(ctas + 1,)](
        h[i],
        h[i + 2],
        h[i + 4],
        b[i],
        b[i + 2],
        b[i + 4],
        plan.gather_src,
        plan.gather_dst,
        plan.gather_count,
        transfer.words[i],
        transfer.words[i + 2],
        1024,
        ctas,
        num_warps=2,
    )


class DecodePipeline:
    """One copy stream per shared bank. The compute stream joins it before W2."""

    def __init__(self, device: torch.device):
        self.stream = torch.cuda.Stream(device=device)
        self.gate_up_ready = torch.cuda.Event()
        # Up to 64 routes, each starting a distinct eight-row block.
        self.blocks = tuple(
            torch.empty(n, dtype=torch.int32, device=device) for n in (512, 64, 1, 128)
        )

    @staticmethod
    def check_layout(transfer: RowTransfer) -> None:
        if transfer.experts != 128 or transfer.words != (
            393_216,
            196_608,
            49_152,
            24_576,
            1,
            1,
        ):
            raise ValueError("Pipelined decode requires the Qwen3-30B-A3B NVFP4 layout")

    def enqueue(self, transfer: RowTransfer, plan: StepBuffers) -> None:
        # Observe the GPU plan and the last reader of shared staging rows.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            _copy(transfer, plan, 0)
            self.gate_up_ready.record(self.stream)
            _copy(transfer, plan, 1)

    def wait_gate_up(self) -> None:
        torch.cuda.current_stream().wait_event(self.gate_up_ready)

    def wait_down(self) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)

    @staticmethod
    def split(tokens: int) -> bool:
        # Tiny batches often have no misses. For wide batches the cost
        # of a second set of padded blocks erodes the overlap benefit.
        return 8 <= tokens <= 64


@triton.jit
def _split_blocks(
    src,
    count,
    physical,
    ordered,
    experts,
    total,
    late_order,
    late_experts,
    late_total,
    n,
    capacity,
    M: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    # Promotions already own a bank row, but its old contents cannot be read.
    # Identify pending rows from the *current* miss list, not the new hot map.
    i = tl.arange(0, 128)
    cold = tl.histogram(tl.load(src + i, i < tl.load(count), -1), 128)
    bid = tl.arange(0, BLOCKS)
    padded = tl.load(total)
    active = bid * M < padded
    token_expert = tl.load(experts + bid, active, 0)
    active &= (token_expert >= 0) & (token_expert < 128)
    expert = tl.where(active, token_expert, 0)
    pending = tl.gather(cold, expert, 0) > 0
    row = tl.load(physical + expert, active, 0)
    ready = active & ~pending
    late = active & pending

    # Keep each active block at its original index. Marlin reads a scale
    # even for a fully padded block, so redirect it to a row in that pass.
    hit_id = tl.max(tl.where(ready, row, -1), 0)
    miss_id = tl.max(tl.where(late, row, -1), 0)
    lane = tl.arange(0, BLOCKS * M)
    route = tl.load(ordered + lane, lane < capacity, n)
    delayed = tl.gather(pending.to(tl.int32), lane // M, 0) != 0
    tl.debug_barrier()
    tl.store(ordered + lane, tl.where(delayed, n, route), lane < capacity)
    tl.store(late_order + lane, tl.where(delayed, route, n), lane < capacity)
    tl.store(experts + bid, tl.where(ready, row, tl.maximum(hit_id, 0)), active)
    tl.store(late_experts + bid, tl.where(late, row, tl.maximum(miss_id, 0)), active)
    tl.store(total, tl.where(hit_id >= 0, padded, 0))
    tl.store(late_total, tl.where(miss_id >= 0, padded, 0))


def split_blocks(plan, ordered, experts, total, n, block):
    late = (
        torch.empty_like(ordered),
        torch.empty_like(experts),
        torch.empty_like(total),
    )
    _split_blocks[(1,)](
        plan.gather_src,
        plan.gather_count,
        plan.step_map,
        ordered,
        experts,
        total,
        *late,
        n,
        ordered.numel(),
        block,
        triton.next_power_of_2(experts.numel()),
        num_warps=4,
    )
    return (ordered, experts, total), late


@triton.jit
def _sum_routes(rows, ids, output, TILE: tl.constexpr):
    token = tl.program_id(0) // (2048 // TILE)
    col = tl.program_id(0) % (2048 // TILE) * TILE + tl.arange(0, TILE)
    # Match the four FP32 accumulators of torch.sum on [B, 8, 2048].
    # A tree reduction changes the rounding of some BF16 results.
    total = tl.full((TILE,), 0, tl.float32)
    for i in tl.static_range(4):
        pair = tl.full((TILE,), 0, tl.float32)
        for j in tl.static_range(0, 8, 4):
            lane = token * 8 + i + j
            valid = tl.load(ids + lane) >= 0
            pair += tl.load(rows + lane * 2048 + col, valid, 0).to(tl.float32)
        total += pair
    tl.store(output + token * 2048 + col, total)


def sum_routes(rows: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Reduce routed outputs without loading unwritten padding from the bank passes."""
    tokens = ids.shape[0]
    out = rows.new_empty((tokens, 2048))
    tile = 64 if tokens <= 4 else 128 if tokens <= 32 else 256
    _sum_routes[(tokens * 2048 // tile,)](rows, ids, out, tile, num_warps=2)
    return out
