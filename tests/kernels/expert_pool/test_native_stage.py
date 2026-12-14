# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of native expert layouts and layer-local replacement."""

import numpy as np
import pytest
import torch
from torch import nn

from examples.moe_offload_ep.layout import build_layout, validate_layout
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.expert_pool.native import (
    NativeStage,
    check_topology,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


def test_unquantized_expert_pool_entry(tmp_path):
    from transformers import Qwen3MoeConfig

    from vllm.config import ModelConfig

    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        num_experts=7,
        num_experts_per_tok=2,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        moe_intermediate_size=64,
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
    cfg = VllmConfig()
    cfg.offload_config.moe_expert_pool_rows = 1
    with set_current_vllm_config(cfg):
        parallel = FusedMoEParallelConfig.make_no_parallel()
        moe = FusedMoEConfig(
            num_experts=7,
            experts_per_token=2,
            hidden_dim=64,
            intermediate_size=64,
            num_local_experts=7,
            num_logical_experts=7,
            activation=MoEActivation.SILU,
            device="cpu",
            routing_method=RoutingMethodType.Default,
            moe_parallel_config=parallel,
            in_dtype=torch.bfloat16,
        )
        mapping = ExpertMapManager(32, 2, 7, 0, None, parallel, "linear", False)
        layer = RoutedExperts("moe", torch.bfloat16, moe, None, mapping)
        assert layer.native_expert_rows == 1
        assert layer.w13_weight.device.type == "cpu"
        assert layer.w2_weight.shape[0] == 7
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.model_executor.utils import weights_already_processed

        # Exercise the loader's prepacked path. Constant rows are invariant
        # under intra-expert packing and need no platform-specific CPU op.
        with torch.no_grad(), weights_already_processed():
            rows = torch.arange(7)[:, None, None]
            layer.w13_weight.copy_(rows)
            layer.w2_weight.copy_(rows + 10)
            process_weights_after_loading(layer, model_config, torch.device("cpu"))
        stage = layer.native_expert_stage
        assert stage is not None
        stage.prepare(torch.tensor([[3, 6]]))
        assert torch.all(layer.w13_weight[3] == 3)
        assert torch.all(layer.w2_weight[6] == 16)
        from vllm.model_executor.layers.fused_moe.expert_pool.install import (
            open_pool_gate,
        )

        open_pool_gate(layer)
        assert stage.placement.resident.tolist() == [0]
        assert stage.placement.score.count_nonzero() == 0
        stage.prepare(torch.tensor([[0, 1]]))
        assert torch.all(layer.w13_weight[0] == 0)


@pytest.mark.parametrize("policy", ["layer-lru", "layer-frequency"])
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.uint8, torch.int32]
)
def test_shared_window_keeps_logical_routes(policy, dtype):
    windows = {}
    layers = []
    for i in range(2):
        layer = nn.Module()
        layer.local_num_experts = 7
        w = (torch.arange(7 * 3 * 5).reshape(7, 3, 5) + i * 110).to(dtype)
        layer.w13_weight = nn.Parameter(w.clone(), requires_grad=False)
        layer.w2_qweight = nn.Parameter(w.transpose(1, 2), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(torch.ones(7), requires_grad=False)
        stage = NativeStage(layer, windows, torch.device("cpu"), 2, policy, False)
        layers.append((layer, stage, w))
    assert len(windows) == 2
    assert layers[0][0].w13_weight.data_ptr() == layers[1][0].w13_weight.data_ptr()
    for batch in ([[6, 6], [3, 5]], [[-1, -1]], [[1, 3]], [[5, 0], [4, 6]], [[6, 3]]):
        ids = torch.tensor(batch).T
        for layer, stage, reference in layers:
            stage.prepare(ids)
            used = ids[ids >= 0]
            assert torch.equal(layer.w13_weight[used], reference[used])
            assert torch.equal(layer.w2_qweight, reference.transpose(1, 2))
            assert layer.w2_qweight.stride() == reference.transpose(1, 2).stride()
            assert torch.equal(stage.fields[0].hot, reference[stage.placement.resident])
    for layer, stage, reference in layers:
        stage.prepare()
        assert torch.equal(layer.w13_weight, reference)


def test_ep_dispatch_cannot_filter_with_global_ids():
    layer = nn.Module()
    layer.local_num_experts = 3
    ref = torch.arange(12).view(3, 4)
    layer.w2_weight = nn.Parameter(ref.clone(), requires_grad=False)
    stage = NativeStage(layer, {}, torch.device("cpu"), 1, "layer-lru", True)
    stage.prepare(torch.tensor([[4, 5]]))
    assert torch.equal(layer.w2_weight, ref)


def test_only_single_and_tp2_ep2():
    for tp, ep in [(1, False), (2, True)]:
        check_topology(
            ParallelConfig(
                tensor_parallel_size=tp,
                enable_expert_parallel=ep,
                distributed_executor_backend="mp",
            )
        )
    for tp, ep, pp in [(2, False, 1), (4, True, 1), (1, False, 2)]:
        config = ParallelConfig(
            tensor_parallel_size=tp,
            enable_expert_parallel=ep,
            pipeline_parallel_size=pp,
            distributed_executor_backend="mp",
        )
        with pytest.raises(ValueError, match="TP=2"):
            check_topology(config)


def test_ep_layout_rejects_corrupt_slots_and_invalid_histograms():
    counts = np.arange(2 * 256, dtype=np.float64).reshape(2, 256)
    layout = build_layout(counts)
    validate_layout(layout, 2)
    bad = layout.copy()
    bad[0, 2, bad[0, 1] == 1] = 65
    with pytest.raises(ValueError, match="slots"):
        validate_layout(bad, 2)
    bad = layout.copy()
    bad[0, 1, bad[0, 1] == 1] = 0
    with pytest.raises(ValueError, match="home"):
        validate_layout(bad, 2)
    for value in [np.inf, np.nan, -1]:
        counts[0, 0] = value
        with pytest.raises(ValueError):
            build_layout(counts)


def test_frequency_preserves_hotter_rows_while_serving_misses():
    from vllm.model_executor.layers.fused_moe.expert_pool.native import Placement

    cache = Placement(4, 1, torch.device("cpu"), frequency=True)
    for _ in range(4):
        cache.plan(torch.tensor([0, 0]))
    active, old, new = cache.plan(torch.tensor([3, 3, -1]))
    assert active.tolist() == [False, False, False, True]
    assert old.tolist() == new.tolist() == [0, -1, -1, -1]
    assert cache.score[3] == 256
    for _ in range(4):
        cache.plan(torch.tensor([3]))
    assert cache.resident.tolist() == [3]


def test_calibrated_placement_preserves_budget(tmp_path):
    import hashlib
    import json

    from vllm.model_executor.layers.fused_moe.expert_pool.residency import load_layout

    config = tmp_path / "config.json"
    config.write_text("{}")
    data = dict(
        format=1,
        layers=2,
        experts=7,
        top_k=1,
        budget=4,
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        resident_ids=[[4], [1, 3, 0]],
    )
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(data))
    assert load_layout(path, tmp_path, 2, 7, 1, 2) == data["resident_ids"]
    data["resident_ids"] = [[4], [1, 3, 3]]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        load_layout(path, tmp_path, 2, 7, 1, 2)
    config.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="digest"):
        load_layout(path, tmp_path, 2, 7, 1, 2)
