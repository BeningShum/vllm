# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-local admission for Marlin expert pools. All live state is on device."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["logical_n"])
def _plan(
    ids,
    hot,
    cold,
    heat,
    owners,
    used,
    clock_ptr,
    forwards,
    gate_ptr,
    error,
    src,
    dst,
    count,
    routes,
    staged_e,
    staged_r,
    staged_n,
    promoted_n,
    step_map,
    layer,
    pool_rows,
    logical_n,
    E: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    FREQUENCY: tl.constexpr,
):
    e = tl.arange(0, B)
    lane = tl.arange(0, WIDTH)
    # Eager chunk tails can have any number of token rows. The wide graph
    # shares one device program across those sizes, including uncaptured tails.
    active = logical_n if N < 0 else N
    raw = tl.load(ids + lane, mask=lane < active, other=-1).to(tl.int32)
    valid = (raw >= 0) & (raw < E)
    if tl.sum(((raw != -1) & ~valid).to(tl.int32), 0):
        tl.store(error, 1)
    # Negative values are outside the histogram and contribute to no bin.
    seen = tl.histogram(tl.where(valid, raw, -1), B) > 0
    physical = tl.load(hot + e, mask=e < E, other=-1)
    hit = seen & (physical >= 0)
    miss = seen & (physical < 0)
    victim = (e < E) & ~seen & (physical >= 0)
    gate = tl.load(gate_ptr) != 0
    clock = tl.load(clock_ptr) + gate.to(tl.int64)
    if gate:
        tl.store(clock_ptr, clock)
        if layer == 0:
            tl.store(forwards, tl.load(forwards) + 1)
        tl.store(used + tl.maximum(physical, 0), clock, mask=hit)

    if FREQUENCY:
        prior = tl.load(heat + e, mask=e < E, other=0)
        updated = prior - ((prior + 15) >> 4) + 256 * seen.to(tl.int32)
        score = tl.where(gate, updated, prior)
        tl.store(heat + e, score, mask=gate & (e < E))
        candidate_key = (4096 - score) * B + e
        victim_key = score * B + e
        sentinel: tl.constexpr = 2147483647
    else:
        # Timestamp ties break by expert ID, identically to the replay model.
        recency = tl.load(used + tl.maximum(physical, 0), mask=victim, other=0)
        candidate_key = e
        victim_key = recency * B + e
        sentinel: tl.constexpr = 9223372036854775807
    ck = tl.sort(tl.where(miss, candidate_key, 2147483647))
    vk = tl.sort(tl.where(victim, victim_key, sentinel))
    ci = (ck & (B - 1)).to(tl.int32)
    vi = (vk & (B - 1)).to(tl.int32)
    has_miss = ck != 2147483647
    accept = gate & has_miss & (vk != sentinel)
    if FREQUENCY:
        accept &= tl.gather(score, ci, 0) > tl.gather(score, vi, 0)
    # Candidates and victims are sorted in opposite priority order, so all
    # admitted rows precede temporary rows, including with the capture gate shut.
    promoted = tl.sum(accept.to(tl.int32), 0)
    misses = tl.sum(has_miss.to(tl.int32), 0)
    row = tl.where(accept, tl.gather(physical, vi, 0), pool_rows + e - promoted)
    tl.store(src + e, ci, mask=has_miss)
    tl.store(dst + e, row, mask=has_miss)
    tl.store(count, misses)
    tl.store(promoted_n, promoted)
    tl.store(staged_n, misses - promoted)
    stage = has_miss & ~accept
    tl.store(staged_e + tl.maximum(e - promoted, 0), ci, mask=stage)
    tl.store(staged_r + tl.maximum(e - promoted, 0), row, mask=stage)
    tl.store(hot + vi, -1, mask=accept)
    tl.store(cold + vi, vi, mask=accept)
    tl.store(hot + ci, row, mask=accept)
    tl.store(cold + ci, -1, mask=accept)
    tl.store(owners + row, layer * E + ci, mask=accept)
    tl.store(used + row, clock, mask=accept)
    tl.store(step_map + e, physical, mask=e < E)
    tl.debug_barrier()
    tl.store(step_map + vi, -1, mask=accept)
    tl.store(step_map + ci, row, mask=has_miss)
    tl.debug_barrier()
    resolved = tl.load(step_map + tl.maximum(raw, 0), mask=valid, other=-1)
    tl.store(routes + lane, resolved)


def layer_step(tables, layer, ids, buffers, policy):
    """Plan all distinct misses together without scanning rows of other layers."""
    experts = tables.num_experts
    n = ids.numel()
    width = buffers.routes.numel()
    distinct_bound = min(experts, n)
    if (
        not ids.is_contiguous()
        or n > width
        or distinct_bound > min(buffers.gather_src.numel(), tables.staging_rows.numel())
    ):
        raise ValueError("invalid router input for layer-local decode")
    if not 1 < experts <= 512 or policy not in ("layer-lru", "layer-frequency"):
        raise ValueError("unsupported layer-local planner configuration")
    base = layer * experts
    _plan[(1,)](
        ids,
        tables.hot_phys[base:],
        tables.cold_phys[base:],
        tables.miss_count[base:],
        tables.row_key,
        tables.row_use,
        tables.clock,
        tables.forwards,
        tables.gate,
        tables.error,
        buffers.gather_src,
        buffers.gather_dst,
        buffers.gather_count,
        buffers.routes,
        buffers.staged_expert,
        buffers.staged_row,
        buffers.staged_count,
        buffers.promoted_count,
        buffers.step_map,
        layer,
        tables.pool_rows,
        n if width > 128 else 0,
        E=experts,
        B=triton.next_power_of_2(experts),
        N=-1 if width > 128 else n,
        WIDTH=width,
        FREQUENCY=policy == "layer-frequency",
        num_warps=4,
    )
