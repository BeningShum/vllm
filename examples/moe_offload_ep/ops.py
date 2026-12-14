# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-local residency replicated on both EP ranks. Slots 0..63 hold resident rows."""

import triton
import triton.language as tl


@triton.jit
def plan(
    Ids,
    Home,
    Slots,
    Heat,
    Flags,
    Work,
    Map,
    Counts,
    R: tl.constexpr,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    WIDE: tl.constexpr,
):
    e = tl.arange(0, 256)
    home = tl.load(Home + e)
    old = tl.load(Slots + e)
    slot = old
    if WIDE:
        seen = tl.full((256,), True, tl.int1)
        promoted = tl.full((256,), False, tl.int1)
    else:
        lane = tl.arange(0, WIDTH)
        raw = tl.load(Ids + lane, lane < R, -1)
        seen = (
            tl.histogram(tl.where((raw >= 0) & (raw < 256), raw, -1).to(tl.int32), 256)
            > 0
        )
        dynamic = tl.load(Flags) != 0
        prior = tl.load(Heat + e)
        score = prior - ((prior + 15) >> 4) + 256 * seen.to(tl.int32)
        tl.store(Heat + e, score, mask=dynamic)
        # Strict admission with deterministic expert ID tie breaks.
        tl.store(Map + e, old)
        tl.debug_barrier()
        for rank in tl.static_range(2):
            cand = tl.sort(
                tl.where(
                    seen & (old < 0) & (home == rank),
                    (4096 - score) * 256 + e,
                    2147483647,
                )
            )
            vic = tl.sort(
                tl.where(
                    (~seen) & (old >= 0) & (home == rank), score * 256 + e, 2147483647
                )
            )
            a = cand & 255
            v = vic & 255
            take = (
                dynamic
                & (cand < 2147483647)
                & (vic < 2147483647)
                & (tl.gather(score, a, 0) > tl.gather(score, v, 0))
            )
            tl.store(Map + v, -1, take)
            tl.store(Map + a, tl.gather(old, v, 0), take)
        tl.debug_barrier()
        slot = tl.load(Map + e)
        tl.store(Slots + e, slot)
        tl.debug_barrier()
        promoted = (old < 0) & (slot >= 0)
    temp = seen & (slot < 0)
    p0 = tl.sum((promoted & (home == 0)).to(tl.int32), 0)
    p1 = tl.sum((promoted & (home == 1)).to(tl.int32), 0)
    t = tl.sum(temp.to(tl.int32), 0)
    dest = home
    if not WIDE:
        # Minimize max(p0+t0,p1+t1), with at most 64 temporaries per rank.
        n0 = tl.minimum(
            tl.minimum(64, t), tl.maximum(tl.maximum(0, t - 64), (t + p1 - p0 + 1) // 2)
        )
        ordinal = tl.cumsum(temp.to(tl.int32), 0) - 1
        pair = tl.minimum(n0, t - n0)
        alt = tl.where(ordinal < 2 * pair, ordinal & 1, tl.where(n0 > pair, 0, 1))
        dest = tl.where(tl.load(Flags + 1) != 0, alt, home)
    local = temp & (dest == RANK)
    row = tl.cumsum(local.to(tl.int32), 0) - 1
    # Work[0:64]: Host source for promoted rows; Work[64:128]: temporary sources.
    tl.store(Work + e, -1, mask=e < 128)
    tl.debug_barrier()
    tl.store(Work + slot, e, promoted & (home == RANK))
    tl.store(Work + 64 + row, e, local)
    # Build a global logical -> physical ID map. Each rank also needs peer IDs
    # to be outside its local CUTLASS interval; exact peer slot is immaterial.
    phys = tl.where(
        slot >= 0,
        home * 128 + slot,
        tl.where(local, RANK * 128 + 64 + row, (1 - RANK) * 128),
    )
    tl.store(Map + e, phys)
    tmp = tl.sum(local.to(tl.int32), 0)
    prom = tl.where(RANK == 0, p0, p1)
    total = t + p0 + p1
    tl.store(Counts, tl.load(Counts) + tmp + prom)
    tl.store(Counts + 1, tl.load(Counts + 1) + prom)
    tl.store(
        Counts + 2, tl.load(Counts + 2) + tl.maximum(tmp + prom, total - tmp - prom)
    )
    tl.store(Counts + 3, tl.load(Counts + 3) + 1)


@triton.jit
def pack(Host, Hot, Window, Work, SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    src = tl.load(Work + row).to(tl.int64)
    if (row < 64) | (src >= 0):
        off = tl.program_id(1) * 1024 + tl.arange(0, 1024)
        for k in range(tl.cdiv(SIZE, 65536)):
            col = off + k * 65536
            if src >= 0:
                v = tl.load(Host + src * SIZE + col, col < SIZE, 0)
                if row < 64:
                    tl.store(Hot + row * SIZE + col, v, col < SIZE)
            else:
                v = tl.load(Hot + row * SIZE + col, col < SIZE, 0)
            tl.store(Window + row * SIZE + col, v, col < SIZE)
