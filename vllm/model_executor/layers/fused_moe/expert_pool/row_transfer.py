# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-planned transfers of packed Marlin weights, scales and global scales."""

from functools import lru_cache

import torch

from vllm.model_executor.layers.fused_moe.expert_pool.copy import _word_rows
from vllm.model_executor.layers.fused_moe.expert_pool.tables import TENSORS
from vllm.triton_utils import tl, triton


@triton.jit
def _move_field(
    h,
    b,
    d,
    from_ids,
    to_ids,
    placement,
    count,
    lane,
    programs: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    PACK: tl.constexpr,
    COLD_ONLY: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(COLS, BLOCK)
    task = lane
    while task < count * tiles:
        slot = task // tiles
        col = task % tiles * BLOCK + tl.arange(0, BLOCK)
        if COLD_ONLY:
            resident = tl.load(placement + slot)
            if resident < 0:
                row = slot.to(tl.int64)
                vals = tl.load(h + row * COLS + col, col < COLS, other=0)
                tl.store(d + row * COLS + col, vals, col < COLS)
        else:
            if PACK:
                resident = tl.load(placement + slot).to(tl.int64)
                if resident >= 0:
                    value = tl.load(b + resident * COLS + col, col < COLS, other=0)
                else:
                    value = tl.load(
                        h + slot.to(tl.int64) * COLS + col, col < COLS, other=0
                    )
                dest = slot.to(tl.int64)
            else:
                src = tl.load(from_ids + slot).to(tl.int64)
                dest = tl.load(to_ids + slot).to(tl.int64)
                value = tl.load(h + src * COLS + col, col < COLS, other=0)
            tl.store(d + dest * COLS + col, value, col < COLS)
        task += programs


@triton.jit
def _transfer(
    host,
    bank,
    destination,
    from_ids,
    to_ids,
    placement,
    count_ptr,
    WORDS: tl.constexpr,
    START: tl.constexpr,
    PROGRAMS: tl.constexpr,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
    PACK: tl.constexpr,
    COLD_ONLY: tl.constexpr = False,
):
    pid = tl.program_id(0)
    count = E if PACK else tl.load(count_ptr)
    for i in tl.static_range(6):
        if (pid >= START[i]) & (pid < START[i] + PROGRAMS[i]):
            _move_field(
                host[i],
                bank[i],
                destination[i],
                from_ids,
                to_ids,
                placement,
                count,
                pid - START[i],
                PROGRAMS[i],
                WORDS[i],
                BLOCK,
                PACK,
                COLD_ONLY,
            )


def word_views(tensors):
    return tuple(_word_rows(tensors[name]) for name in TENSORS)


@lru_cache(maxsize=32)
def schedule(words, sm_count):
    """Assign each tensor a grid share proportional to bytes, with at least one CTA."""
    budget = max(len(words), 2 * sm_count)
    spare = budget - len(words)
    total = sum(words)
    counts = [1 + spare * w // total for w in words]
    order = sorted(range(len(words)), key=lambda i: -(spare * words[i] % total))
    for i in order[: budget - sum(counts)]:
        counts[i] += 1
    starts = [sum(counts[:i]) for i in range(len(counts))]
    return tuple(starts), tuple(counts)


class RowTransfer:
    """Bind views once at load time. Keep per-step inputs on the GPU."""

    def __init__(self, host, bank):
        self.host = word_views(host)
        self.bank = word_views(bank)
        self.words = tuple(x.shape[1] for x in self.host)
        if self.words != tuple(x.shape[1] for x in self.bank):
            raise ValueError("expert host and GPU row layouts differ")
        self.experts = self.host[0].shape[0]
        sm_count = torch.cuda.get_device_properties(
            self.bank[0].device
        ).multi_processor_count
        self.starts, self.programs = schedule(self.words, sm_count)
        self.grid = (sum(self.programs),)

    def gather(self, plan):
        self.gather_into(plan, self.bank)

    def gather_into(self, plan, destination):
        _transfer[self.grid](
            self.host,
            self.bank,
            destination,
            plan.gather_src,
            plan.gather_dst,
            plan.step_map,
            plan.gather_count,
            self.words,
            self.starts,
            self.programs,
            self.experts,
            1024,
            False,
            num_warps=4,
        )

    def pack(self, destination, hot, cold_only=False):
        _transfer[self.grid](
            self.host,
            self.bank,
            destination,
            hot,
            hot,
            hot,
            hot,
            self.words,
            self.starts,
            self.programs,
            self.experts,
            1024,
            True,
            cold_only,
            num_warps=4,
        )
