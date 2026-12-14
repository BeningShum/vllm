# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import triton
import triton.language as tl


@triton.jit
def remap(Ids, M, Out, R: tl.constexpr, RANK: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    e = tl.load(Ids + i, i < R, 0)
    v = tl.load(M + e, (e >= 0) & (e < 256), (1 - RANK) * 128)
    tl.store(Out + i, v, i < R)
