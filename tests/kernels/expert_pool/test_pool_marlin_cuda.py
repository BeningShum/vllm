# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The expert pool through the real Marlin consumer (CUDA).

A layer with a small `moe_expert_pool_rows` resident count: decode steps
(one token) must match the uncached layer while experts are promoted and
evicted through the shared bank (bank rows > expert count, so the
logical-align + physical-remap path is exercised), and a wider batch must
match through the bank + host-view partition path. The pool tables must
stay consistent throughout."""

import pytest
import torch

from tests.kernels.expert_pool.marlin_fixture import (
    TOP_K,
    E,
    K,
    M,
    dist_env,  # noqa: F401
    make_layer,
    quantized_weights,
    routing,
    vllm_config,
)
from vllm.model_executor.layers.fused_moe.expert_pool.install import (
    install_expert_pool,
)
from vllm.model_executor.layers.fused_moe.expert_pool.pool import verify_bank_rows
from vllm.model_executor.layers.fused_moe.expert_pool.tables import (
    TENSORS,
    check_global_tables,
    resident_per_layer,
    set_gate,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    is_fp4_marlin_supported,
)
from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required"),
    pytest.mark.skipif(
        current_platform.is_cuda() and not is_fp4_marlin_supported(),
        reason="FP4 Marlin not supported on this GPU",
    ),
]

SLOTS = 4  # of E=8 experts resident per layer at start; top_k=2 staging rows


def _decode(order, device):
    logits = torch.full((1, E), -10.0, device=device)
    logits[0, order[0]] = 3.0
    logits[0, order[1]] = 2.0
    return logits


def test_two_layer_pool_decode_prefill_decode_matches_the_uncached_layers(
    dist_env,  # noqa: F811
):
    """Two layers share one bank (2 * SLOTS + staging = 10 rows > E = 8), so
    every bank call takes the logical-align + physical-remap path and a miss
    on one layer can evict the other layer's row. Decode on both layers,
    then a wide batch (bank + host-view partitions), then decode again on
    the same pool; every output must match the uncached layer."""
    device = torch.accelerator.current_accelerator()
    # One config per layer and side: a layer registers in the static forward
    # context of the config it was built under, which set_forward_context
    # must see again at run time (the legacy lookup also resolves layers by
    # call order within a config, so two layers never share one).
    ref_cfgs, pool_cfgs, refs, layers = [], [], [], []
    for seed_offset in (0, 1):
        params = quantized_weights(device, seed_offset=seed_offset)
        ref_cfgs.append(vllm_config(0))
        pool_cfgs.append(vllm_config(SLOTS))
        refs.append(make_layer(ref_cfgs[-1], params))
        layers.append(make_layer(pool_cfgs[-1], params, host_source=True))
    # As after the real loader: the small per-expert globals stay on the
    # device (never allocated in host memory), the big tensors are pinned.
    for layer in layers:
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            p = getattr(layer.routed_experts, name)
            p.data = p.data.to(device)
        # A non-contiguous (strided) host source must be densified into the
        # pool's own pinned copy, values preserved, not stride-preserved.
        p = layer.routed_experts.w2_weight_scale
        wide = torch.zeros((p.shape[0], 2, *p.shape[1:]), dtype=p.dtype).pin_memory()
        wide[:, 0].copy_(p.data)
        strided_values = p.data.clone()
        p.data = wide[:, 0]
        assert not p.data.is_contiguous()
    model = torch.nn.ModuleDict({"a": layers[0], "b": layers[1]})
    pool = install_expert_pool(model, device, max_decode_tokens=1)
    assert pool is not None
    # The pool owns pinned host copies of every source; the initial bank rows
    # match them byte for byte.
    for pl in (layer.routed_experts.expert_pool_layer for layer in layers):
        assert all(
            t.device.type == "cpu" and t.is_pinned() and t.is_contiguous()
            for t in pl.sources.values()
        )
    src = layers[-1].routed_experts.expert_pool_layer.sources["w2_weight_scale"]
    assert src.shape == strided_values.shape and src.dtype == strided_values.dtype
    assert torch.equal(src, strided_values)
    report = verify_bank_rows(pool, model.expert_pool_sources, sample=SLOTS)
    assert report == {"rows_checked": 2 * SLOTS, "rows_resident": 2 * SLOTS}
    assert pool.rows == 2 * SLOTS + TOP_K and pool.rows > E
    assert resident_per_layer(pool.tables) == [SLOTS, SLOTS]
    pls = [layer.routed_experts.expert_pool_layer for layer in layers]
    assert all(pl is not None and pl.bank_rows == pool.rows for pl in pls)
    check_global_tables(pool.tables)
    from vllm.forward_context import set_forward_context

    def run(i, x, logits, n):
        with set_forward_context(None, ref_cfgs[i], num_tokens=n):
            want = refs[i](x, logits)
        with set_forward_context(None, pool_cfgs[i], num_tokens=n):
            got = layers[i](x, logits)
        torch.accelerator.synchronize(device)
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
        check_global_tables(pool.tables)
        assert int(pool.tables.error[0]) == 0

    x = torch.randn(1, K, dtype=torch.bfloat16, device=device)
    tables = pool.tables
    # Gate closed: a miss is staged into a shared staging row (physical row
    # >= E) and the step map must point there; the output still matches.
    set_gate(tables, False)
    run(0, x, _decode([6, 7], device), 1)  # experts 6, 7 are not resident
    step_map = pls[0].buffers.step_map.cpu().tolist()
    assert step_map[6] >= E and step_map[7] >= E, step_map
    assert resident_per_layer(tables) == [SLOTS, SLOTS]  # placement untouched
    set_gate(tables, True)
    # Decode steps whose routes walk every expert of both layers: misses
    # promote (evicting the least recently used row of either layer) or
    # stage into the shared staging rows.
    for order in ([0, 1], [4, 5], [6, 7], [2, 3], [0, 6], [7, 1]):
        run(0, x, _decode(order, device), 1)
    hot0_before = tables.layer_slice(tables.hot_phys, 0).cpu().clone()
    row_key_before = tables.row_key.cpu().clone()
    for order in ([4, 5], [6, 7], [2, 6]):
        run(1, x, _decode(order, device), 1)
    # Cross-layer eviction: layer 1's misses took rows from layer 0.
    hot0_after = tables.layer_slice(tables.hot_phys, 0).cpu()
    assert not torch.equal(hot0_before, hot0_after)
    row_key_after = tables.row_key.cpu()
    changed = (row_key_before != row_key_after).nonzero().flatten().tolist()
    assert changed and all(
        int(row_key_before[r]) // E == 0 and int(row_key_after[r]) // E == 1
        for r in changed
    ), (row_key_before.tolist(), row_key_after.tolist())
    assert sum(resident_per_layer(tables)) == 2 * SLOTS
    # Wide batch on layer 0: resident rows from the bank, the rest through
    # the host view; every route covered exactly once.
    xb = torch.randn(8, K, dtype=torch.bfloat16, device=device)
    run(0, xb, routing(list(range(E)), device), 8)
    assert pls[0].partition_steps == 1
    # Decode again on the same pool after the wide batch.
    for order in ([3, 4], [7, 0]):
        run(0, x, _decode(order, device), 1)
    run(1, x, _decode([0, 1], device), 1)
    assert pls[0].decode_steps == 9 and pls[1].decode_steps == 4  # 1 gate-closed


def test_prefill_staging_matches_the_host_view(dist_env):  # noqa: F811
    """Two layers staged at M tokens: each layer reads its non-resident rows
    from a staging buffer filled while the previous layer ran; the outputs
    equal the host-view read byte for byte, and a smaller batch is not
    staged."""
    device = torch.accelerator.current_accelerator()
    ref_cfgs, pool_cfgs, refs, layers = [], [], [], []
    for seed_offset in (0, 1):
        params = quantized_weights(device, seed_offset=seed_offset)
        ref_cfgs.append(vllm_config(0))
        pool_cfgs.append(vllm_config(SLOTS))
        refs.append(make_layer(ref_cfgs[-1], params))
        layers.append(make_layer(pool_cfgs[-1], params, host_source=True))
    for layer in layers:
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            p = getattr(layer.routed_experts, name)
            p.data = p.data.to(device)
    model = torch.nn.ModuleDict({"a": layers[0], "b": layers[1]})
    pool = install_expert_pool(model, device, max_decode_tokens=1, stage_min_tokens=M)
    assert pool is not None
    pls = [layer.routed_experts.expert_pool_layer for layer in layers]
    stage = pls[0].stage
    assert stage is not None and stage is pls[1].stage and stage.layers == pls
    from vllm.forward_context import set_forward_context

    def forward(i, x, logits):
        with set_forward_context(None, pool_cfgs[i], num_tokens=x.shape[0]):
            out = layers[i](x, logits)
        torch.accelerator.synchronize(device)
        return out

    # Full layers are staged, including resident and unrouted rows, without
    # reading the device-managed placement back to the host.
    logits = routing([0, 4, 1, 5, 2, 3, 0, 1], device)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    for buffer in stage.buffers:
        for t in buffer.values():
            t.zero_()
    staged = [forward(i, x, logits) for i in (0, 1)]
    assert stage.staged == 2 and stage.copied_rows == 2 * E
    for i, pl in enumerate(pls):
        for name in TENSORS:
            buf = stage.buffers[i][name].cpu()
            assert torch.equal(buf, pl.sources[name]), (i, name)
    for i, pl in enumerate(pls):
        pl.stage = None
        assert torch.equal(staged[i], forward(i, x, logits))
        pl.stage = stage
        with set_forward_context(None, ref_cfgs[i], num_tokens=M):
            want = refs[i](x, logits)
        torch.testing.assert_close(staged[i], want, rtol=2e-2, atol=2e-2)
    # Below the threshold (still wider than the decode lanes) the partition
    # step reads the host view.
    assert pls[0].width < TOP_K * (M - 1)
    forward(0, x[: M - 1].contiguous(), logits[: M - 1].contiguous())
    assert stage.staged == 2 and pls[0].partition_steps == 3
    check_global_tables(pool.tables)
    assert int(pool.tables.error[0]) == 0


def test_prefill_staging_reuses_buffers_across_layers_and_steps(dist_env):  # noqa: F811
    """Reuse staging buffers across layers and steps without host synchronization."""
    from vllm.forward_context import set_forward_context

    device = torch.accelerator.current_accelerator()
    cfgs, layers = [], []
    for seed_offset in range(3):
        cfgs.append(vllm_config(SLOTS))
        params = quantized_weights(device, seed_offset=seed_offset)
        layers.append(make_layer(cfgs[-1], params, host_source=True))
    for layer in layers:
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            p = getattr(layer.routed_experts, name)
            p.data = p.data.to(device)
    pool = install_expert_pool(
        torch.nn.ModuleList(layers),
        device,
        max_decode_tokens=1,
        stage_min_tokens=M,
    )
    assert pool is not None
    pls = [layer.routed_experts.expert_pool_layer for layer in layers]
    stage = pls[0].stage
    assert stage is not None and stage.layers == pls
    batches = [
        (
            torch.randn(M, K, dtype=torch.bfloat16, device=device),
            routing(order, device),
        )
        for order in (list(range(E)), list(reversed(range(E))))
    ]

    def run():
        outputs = []
        for x, logits in batches:
            for cfg, layer in zip(cfgs, layers):
                with set_forward_context(None, cfg, num_tokens=M):
                    outputs.append(layer(x, logits))
        return outputs

    for pl in pls:
        pl.stage = None
    expected = run()
    for pl in pls:
        pl.stage = stage
    sync_debug_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        actual = run()
    finally:
        torch.cuda.set_sync_debug_mode(sync_debug_mode)

    assert stage.staged == 6
    assert stage.copied_rows == 6 * E
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    check_global_tables(pool.tables)
    assert int(pool.tables.error[0]) == 0


def test_pipelined_decode_replays_hits_promotions_and_staging():
    """A captured consumer must see all three fields at each projection fence."""
    from vllm.model_executor.layers.fused_moe.expert_pool.decode_pipeline import (
        DecodePipeline,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.layer_planner import (
        layer_step,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.pool import GlobalPool
    from vllm.model_executor.layers.fused_moe.expert_pool.row_transfer import (
        RowTransfer,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.tables import (
        allocate_step_buffers,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    device = torch.device("cuda", 0)
    words = (393216, 196608, 49152, 24576, 1, 1)
    source = {
        name: torch.arange(i, i + 128 * n, dtype=torch.int32, pin_memory=True).reshape(
            128, n
        )
        for i, (name, n) in enumerate(zip(TENSORS, words))
    }
    host = {k: get_accelerator_view_from_cpu_tensor(v) for k, v in source.items()}
    pool = GlobalPool(device, source, [64, 64], staging=64)
    transfer = RowTransfer(host, pool.bank)
    pipeline = DecodePipeline(device)
    pipeline.check_layout(transfer)
    plan = allocate_step_buffers(device, 128, 512, pair_capacity=128)
    ids = torch.arange(96, 104, device=device, dtype=torch.int32).repeat(8, 1)
    for name in TENSORS:
        pool.bank[name][64:128].copy_(source[name][:64])

    def run():
        layer_step(pool.tables, 1, ids, plan, "layer-frequency", pipeline.blocks)
        pipeline.enqueue(transfer, plan)
        row = plan.routes[:8]
        pipeline.wait_gate_up()
        up = [t.index_select(0, row) for t in transfer.bank[::2]]
        pipeline.wait_down()
        down = [t.index_select(0, row) for t in transfer.bank[1::2]]
        return tuple(v for pair in zip(up, down) for v in pair)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = run()
    for gate, start, copies in [(False, 96, 8), (True, 80, 8), (True, 80, 0)]:
        set_gate(pool.tables, gate)
        ids.copy_(torch.arange(start, start + 8, device=device).expand_as(ids))
        graph.replay()
        assert plan.gather_count.item() == copies
        assert plan.promoted_count.item() == (copies if gate else 0)
        for field, name in zip(actual, TENSORS):
            assert torch.equal(field.cpu(), source[name][start : start + 8])
        check_global_tables(pool.tables)


def test_decode_blocks_cover_only_valid_routes_in_logical_expert_order():
    """Duplicate IDs can span multiple blocks. Padding cannot alias a real lane."""
    from vllm.model_executor.layers.fused_moe.expert_pool.decode_pipeline import (
        DecodePipeline,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.layer_planner import (
        layer_step,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.tables import (
        allocate_global_tables,
        allocate_step_buffers,
    )

    device = torch.device("cuda", 0)
    tables = allocate_global_tables(device, 128, [64, 64], 128)
    plan = allocate_step_buffers(device, 128, 512, pair_capacity=128)
    blocks = DecodePipeline(device).blocks
    ordered, rows, total, _ = blocks
    for lanes in (
        list(range(64, 128)),
        [97, 3, -1, 97, 65, 97, -1, 42] * 7,
        [-1] * 8,
    ):
        ids = torch.tensor(lanes, device=device, dtype=torch.int64)
        layer_step(tables, 1, ids, plan, "layer-frequency", blocks)
        tokens = int(total.item())
        assert tokens % 8 == 0
        slots = ordered[:tokens].view(-1, 8)
        live = slots != ids.numel()
        assert torch.equal(slots[live].sort().values, torch.where(ids >= 0)[0])
        assert torch.all(live[:, 0])
        logical = ids[slots[:, 0]]
        assert torch.all(logical[1:] >= logical[:-1])
        assert torch.equal(rows[: tokens // 8], plan.step_map[logical])
        assert torch.equal(ids[slots[live]], logical[:, None].expand_as(slots)[live])


def test_split_blocks_keep_lane_positions_and_exclude_pending_bank_rows():
    """A new resident is still a miss until its copy completes."""
    from vllm.model_executor.layers.fused_moe.expert_pool.decode_pipeline import (
        split_blocks,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.tables import (
        allocate_step_buffers,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    device = torch.device("cuda", 0)
    plan = allocate_step_buffers(device, 128, 512, pair_capacity=128)
    plan.step_map.copy_(torch.arange(128, device=device) + 1024)
    plan.step_map[99] = 3072  # Scratch. Promoted expert 73 has an ordinary row.
    ids = torch.tensor([0, 2, 5, 13, 21, 73, 99, -1], device=device).repeat(17, 1)
    for misses in ([], [73, 99], [0, 2, 5, 13, 21, 73, 99]):
        plan.gather_count.fill_(len(misses))
        if misses:
            plan.gather_src[: len(misses)] = torch.tensor(misses, device=device)
        ordered, experts, total = moe_align_block_size(
            ids, 8, 128, None, ignore_invalid_experts=True
        )
        n = int(total.item())
        logical = experts[: n // 8].clone()
        original = ordered[:n].clone().view(-1, 8)
        pending = torch.isin(logical, plan.gather_src[: len(misses)])
        groups = split_blocks(plan, ordered, experts, total, ids.numel(), 8)

        for group, use in zip(groups, (~pending, pending), strict=True):
            indices, physical, padded = group
            if not use.any():
                assert padded.item() == 0
                continue
            assert padded.item() == n
            wanted = plan.step_map[logical[use].long()]
            rows = physical[: n // 8]
            assert torch.equal(rows[use], wanted)
            assert torch.isin(rows, wanted).all()
            positions = indices[:n].view(-1, 8)
            assert torch.equal(positions[use], original[use])
            assert torch.all(positions[~use] == ids.numel())


def test_wide_admission_deduplicates_routes_and_clears_the_next_short_step():
    """Changing route multiplicity must not change the frequency decision."""
    from vllm.model_executor.layers.fused_moe.expert_pool.layer_planner import (
        layer_step,
    )
    from vllm.model_executor.layers.fused_moe.expert_pool.tables import (
        allocate_global_tables,
        allocate_step_buffers,
    )

    device = torch.device("cuda", 0)
    tables = [allocate_global_tables(device, 128, [64], 128) for _ in range(2)]
    narrow, wide = [
        allocate_step_buffers(device, 128, width, pair_capacity=128)
        for width in (512, 2048)
    ]
    for t in tables:
        set_gate(t, True)
    for repeats, start, moves in ((128, 80, 8), (256, 72, 8), (1, 80, 0)):
        row = torch.arange(start, start + 8, dtype=torch.int32, device=device)
        for t, buf, n in zip(tables, (narrow, wide), (1, repeats), strict=True):
            ids = row.repeat(n, 1)
            layer_step(t, 0, ids, buf, "layer-frequency")
            assert buf.gather_count.item() == buf.promoted_count.item() == moves
            assert torch.all(buf.routes[ids.numel() :] == -1)
            check_global_tables(t)
        assert torch.equal(wide.step_map, narrow.step_map)
        assert torch.equal(tables[0].miss_count, tables[1].miss_count)
        assert torch.equal(tables[0].row_key, tables[1].row_key)


def test_pipelined_sum_skips_unwritten_output_lanes():
    from vllm.model_executor.layers.fused_moe.expert_pool.decode_pipeline import (
        sum_routes,
    )

    device = torch.device("cuda", 0)
    rng = torch.Generator(device=device).manual_seed(5090)
    for batch in (1, 4, 5, 8, 32, 33, 128, 256):
        ids = torch.randint(-8, 128, (batch, 8), generator=rng, device=device)
        ids.masked_fill_(ids < 0, -1)
        ids[0, 0] = -1
        if batch > 1:
            ids[-1] = -1
        shape = (batch, 8, 2048)
        # Exercise addition order with a wide range of magnitudes.
        scales = torch.randint(-26, 4, shape, generator=rng, device=device)
        x = torch.randn(shape, generator=rng, device=device) * (2.0**scales)
        x = x.bfloat16()
        padding = (ids < 0).unsqueeze(-1)
        expected = x.masked_fill(padding, 0).sum(1)
        x.masked_fill_(padding, float("nan"))
        actual = sum_routes(x.view(-1, 2048), ids)
        assert torch.equal(actual, expected)
