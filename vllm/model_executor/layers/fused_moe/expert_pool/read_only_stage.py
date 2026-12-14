# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy each routed cold expert once, retaining the current expert pool."""

import os

import torch

from vllm.model_executor.layers.fused_moe.expert_pool.row_transfer import RowTransfer
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["n"])
def resolve(
    ids, hot, source, target, physical, count, n, base, E: tl.constexpr, W: tl.constexpr
):
    lane = tl.arange(0, W)
    raw = tl.load(ids + lane, lane < n, -1).to(tl.int32)
    hits = tl.histogram(tl.where((raw >= 0) & (raw < E), raw, -1), E)
    e = tl.arange(0, E)
    resident = tl.load(hot + e)
    cold = (resident < 0) & (hits > 0)
    ordinal = tl.cumsum(cold.to(tl.int32), 0) - 1
    staged = ordinal + base
    tl.store(source + ordinal, e, cold)
    tl.store(target + ordinal, staged, cold)
    tl.store(physical + e, tl.where(cold, staged, resident))
    tl.store(count, tl.sum(cold.to(tl.int32), 0))


class ReadOnlyStage:
    def __init__(self, layer):
        self.transfer = RowTransfer(layer.host, layer.bank)
        self.base = layer.pool.tables.pool_rows
        self.buffers = layer.buffers
        assert layer.staging_rows >= layer.num_experts
        self.calls = self.buffers.gather_count.new_zeros((), dtype=torch.int64)
        self.copies = torch.zeros_like(self.calls)
        self.profile = os.getenv("MOE_STAGE_PROFILE") == "1"
        self.min_rows = int(os.getenv("MOE_STAGE_MIN_ROWS", "65"))
        self.max_rows = int(os.getenv("MOE_STAGE_MAX_ROWS", "128"))
        if (
            not 1 <= self.min_rows <= self.max_rows
            or self.max_rows * layer.top_k > 65536
        ):
            raise ValueError(
                "Expected ordered positive bounds with at most 65536 route lanes"
            )

    def apply(self, layer, x, p, ids):
        b = self.buffers
        n = ids.numel()
        resolve[(1,)](
            ids,
            layer.hot_map,
            b.gather_src,
            b.gather_dst,
            b.step_map,
            b.gather_count,
            n,
            self.base,
            layer.num_experts,
            triton.next_power_of_2(n),
            num_warps=4,
        )
        if self.profile:
            self.calls.add_(1)
            self.copies.add_(b.gather_count.reshape(()))
        if layer.pipeline is not None and ids.shape[0] <= 256:
            return layer._run_pipelined(x, p, ids)
        self.transfer.gather(b)
        return layer._run_marlin(
            x, p, ids, ((layer.bank, b.step_map, layer.bank_rows),)
        )
