# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One small reduction for the existing expert-pool routing validity contract."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["n"])
def _valid_routes(
    ids,
    weights,
    valid,
    experts: tl.constexpr,
    n,
    k: tl.constexpr,
    is0: tl.constexpr,
    is1: tl.constexpr,
    ws0: tl.constexpr,
    ws1: tl.constexpr,
    block: tl.constexpr,
):
    lane = tl.arange(0, block)
    row, col = lane // k, lane % k
    expert = tl.load(ids + row * is0 + col * is1, mask=lane < n, other=-1)
    weight = tl.load(weights + row * ws0 + col * ws1, mask=lane < n, other=0)
    usable = (
        (expert >= 0) & (expert < experts) & (weight >= 0) & (weight < float("inf"))
    )
    ok = (expert == -1) | usable
    tl.store(valid, tl.sum((~ok).to(tl.int32), axis=0) == 0)


def flag_valid_routes(ids, weights, experts, flag):
    n = ids.numel()
    if n == 0:
        flag.fill_(True)
        return
    _valid_routes[(1,)](
        ids,
        weights,
        flag,
        experts,
        n,
        ids.shape[1],
        *ids.stride(),
        *weights.stride(),
        triton.next_power_of_2(n),
        num_warps=4,
    )


def check_decode_routes(ids, weights, experts, flag):
    flag_valid_routes(ids, weights, experts, flag)
    torch._assert_async(
        flag,
        "Expected valid expert IDs and finite nonnegative weights",
    )
