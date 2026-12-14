# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One MoE layer on the global expert pool: device-planned decode step and
the two-partition (bank + host) path for wider batches, both without host
code in the forward, so a CUDA graph can capture them.

Marlin consumer only in this version: the bank holds Marlin-format rows for
every layer, so the bank's row count exceeds the layer's expert count.
Alignment therefore happens on logical expert ids (absent experts already
padding) and the aligned blocks are mapped to physical bank rows
afterwards; the align op never sees a row id (it histograms by id in a
num_experts+1 buffer). Ported from the lab expert tier (runtime.py
split_global / _run_marlin_chains).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.fused_moe.expert_pool.layer_planner import layer_step
from vllm.model_executor.layers.fused_moe.expert_pool.packed_prefill import (
    PackedPrefill,
)
from vllm.model_executor.layers.fused_moe.expert_pool.pool import GlobalPool, copy_in
from vllm.model_executor.layers.fused_moe.expert_pool.stage import PrefillStage
from vllm.model_executor.layers.fused_moe.expert_pool.tables import (
    TENSORS,
    StepBuffers,
    step,
)
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from .decode_pipeline import DecodePipeline


@triton.jit
def _remap_blocks(
    block_ids,
    padded,
    physical,
    blocks,
    M: tl.constexpr,
    E: tl.constexpr,
    T: tl.constexpr,
    COLD_BASE: tl.constexpr = -1,
):
    block = tl.program_id(0) * T + tl.arange(0, T)
    valid = (block < blocks) & (block * M < tl.load(padded))
    expert = tl.load(block_ids + block, valid, -1)
    valid &= (expert >= 0) & (expert < E)
    row = tl.load(physical + expert, valid, -1)
    if COLD_BASE >= 0:
        row = tl.where(valid & (row < 0), COLD_BASE + expert, row)
    tl.store(block_ids + block, row, block < blocks)


def mask_routes(ids: torch.Tensor, expert_map: torch.Tensor) -> torch.Tensor:
    """Routes whose expert is absent from `expert_map` become padding (-1)."""
    num_experts = expert_map.shape[0]
    safe = ids.clamp(0, num_experts - 1).long()
    present = (ids >= 0) & (ids < num_experts) & (expert_map[safe] >= 0)
    return torch.where(present, ids, torch.full_like(ids, -1))


def physical_block_experts(
    logical_ids: torch.Tensor,
    post_padded: torch.Tensor,
    block: int,
    expert_map: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Map per-block logical expert ids to physical bank rows.

    Blocks at or beyond `post_padded` tokens are unused by the GEMM and may
    hold uninitialized ids; they become -1 without indexing anything.
    """
    blocks = torch.arange(
        logical_ids.numel(), device=logical_ids.device, dtype=torch.int32
    )
    valid = (blocks * block) < post_padded.reshape(1)
    safe = torch.where(valid, logical_ids, torch.zeros_like(logical_ids))
    safe = safe.clamp(0, num_experts - 1)
    return torch.where(valid, expert_map[safe.long()], torch.full_like(logical_ids, -1))


def marlin_block_size(tokens, top_k, local_experts, global_experts):
    """The stock fused_marlin_moe M-block choice for one expert partition."""
    estimated = math.ceil(tokens * local_experts / global_experts)
    block = 8
    for block in (8, 16, 32, 48, 64):
        if estimated * top_k / local_experts / block < 0.9:
            break
    return block


class PoolLayer:
    """Per-layer view of the pool plus the consumer state."""

    def __init__(
        self,
        index: int,
        pool: GlobalPool,
        slots: int,
        sources: dict[str, torch.Tensor],
        host_views: dict[str, torch.Tensor],
        buffers: StepBuffers,
        experts: Any,
        marlin_workspace: torch.Tensor,
        num_experts: int,
        top_k: int,
        activation: Any,
        apply_router_weight_on_input: bool,
        stage: PrefillStage | PackedPrefill | None = None,
        policy: str = "global-lru",
        transfer_backend: str = "stock",
        fused_check: bool = False,
        decode_choice=None,
        pipeline: DecodePipeline | None = None,
    ) -> None:
        self.policy = policy
        self.index = index
        self.pool = pool
        self.slots = slots
        self.offset = pool.offset(index)
        self.sources = sources  # pinned host rows, final layout
        self.host = host_views  # accelerator (UVA) views of the sources
        self.buffers = buffers
        self.experts = experts  # MarlinExperts bound to the bank tensors
        self.marlin_workspace = marlin_workspace
        self.num_experts = num_experts
        self.top_k = top_k
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.bank = pool.bank
        self.bank_rows = pool.rows
        self.staging_rows = pool.staging_slots
        self.width = buffers.routes.numel()
        self.decode_choice = decode_choice
        self.route_ok = (
            torch.empty((), dtype=torch.bool, device=pool.bank["w13_weight"].device)
            if fused_check
            else None
        )
        self.hot_map = pool.tables.layer_slice(pool.tables.hot_phys, index)
        self.cold_map = pool.tables.layer_slice(pool.tables.cold_phys, index)
        self.stage = stage
        self.transfer_backend = transfer_backend
        self.transfer = None
        self.pipeline = pipeline
        if (
            pipeline is not None
            or transfer_backend == "balanced"
            or getattr(stage, "mode", None)
            in (
                "selective",
                "selective-sync",
                "calibrated",
            )
        ):
            from vllm.model_executor.layers.fused_moe.expert_pool.row_transfer import (
                RowTransfer,
            )

            self.transfer = RowTransfer(host_views, pool.bank)
            if pipeline is not None:
                pipeline.check_layout(self.transfer)
        from vllm.model_executor.layers.fused_moe.expert_pool.read_only_stage import (
            ReadOnlyStage,
        )

        self.read_only_stage = (
            ReadOnlyStage(self)
            if self.policy != "global-lru"
            and self.num_experts
            <= min(self.staging_rows, self.buffers.gather_src.numel())
            and self.num_experts & (self.num_experts - 1) == 0
            else None
        )
        self.decode_steps = 0
        self.partition_steps = 0

    # --- forward -----------------------------------------------------------

    def apply(
        self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        ids = ids.contiguous()
        weights = weights.contiguous()
        self._check_routes(x, weights, ids)
        if not ids.numel():
            return torch.empty_like(x)
        if (
            self.read_only_stage is not None
            # Explicitly wider decode plans take precedence over the
            # historical read-only range starting at token 65.
            and not (512 < ids.numel() <= self.width)
            and self.read_only_stage.min_rows
            <= ids.shape[0]
            <= self.read_only_stage.max_rows
        ):
            return self.read_only_stage.apply(self, x, weights, ids)
        lanes = ids.shape[0] * ids.shape[1]
        distinct_bound = (
            lanes if self.policy == "global-lru" else min(self.num_experts, lanes)
        )
        planned = lanes <= self.width and distinct_bound <= self.staging_rows
        if planned and (
            self.decode_choice is None
            or (
                ids.shape[0] < len(self.decode_choice)
                and self.decode_choice[ids.shape[0]]
            )
        ):
            self.decode_steps += 1
            blocks = None
            if self.policy == "global-lru":
                step(self.pool.tables, self.index, ids, self.buffers)
            else:
                if self.pipeline is not None and lanes < 64:
                    blocks = self.pipeline.blocks
                layer_step(
                    self.pool.tables, self.index, ids, self.buffers, self.policy, blocks
                )
            if self.pipeline is not None:
                return self._run_pipelined(x, weights, ids, blocks)
            if self.transfer_backend == "balanced":
                assert self.transfer is not None
                self.transfer.gather(self.buffers)
            else:
                copy_in(self.host, self.bank, self.buffers)
            return self._run_marlin(
                x, weights, ids, ((self.bank, self.buffers.step_map, self.bank_rows),)
            )
        # Wider batches (prefill): resident rows from the bank, the rest read
        # straight from the pinned host source through its accelerator view,
        # or, for large uncaptured steps, from the prefill staging buffer.
        self.partition_steps += 1
        cold = self.host
        if self.stage is not None and self.stage.applies(x):
            if isinstance(self.stage, PackedPrefill):
                mode = self.stage.mode_for(x.shape[0])
                if mode != "direct":
                    cold = self.stage.acquire(self, mode)
                    if mode != "partition":
                        cold_only = self.stage.cold_only(mode)
                        if cold_only:
                            bank = self.stage.prefill_bank
                            logical_to_physical = (
                                self.stage.identity
                                if self.stage.fixed_slots
                                else self.stage.plans[self.index % 2].step_map
                            )
                            partition = (bank, logical_to_physical, self.num_experts)
                        else:
                            partition = (cold, self.stage.identity, self.num_experts)
                        y = self._run_marlin(
                            x, weights, ids, (partition,), cold_only=cold_only
                        )
                        self.stage.after_compute(self, mode)
                        return y
            else:
                cold = self.stage.acquire(self)
        return self._run_marlin(
            x,
            weights,
            ids,
            (
                (self.bank, self.hot_map, self.bank_rows),
                (cold, self.cold_map, self.num_experts),
            ),
        )

    def _check_routes(self, x, weights, ids) -> None:
        if (
            x.ndim != 2
            or ids.ndim != 2
            or weights.shape != ids.shape
            or ids.shape[0] != x.shape[0]
            or ids.shape[1] != self.top_k
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Unexpected pool routing/input shape or dtype")
        if self.route_ok is not None and ids.numel() <= (
            2048 if self.pipeline else 512
        ):
            from .route_validation import (
                check_decode_routes,
            )

            check_decode_routes(ids, weights, self.num_experts, self.route_ok)
            return
        allowed = (ids >= -1) & (ids < self.num_experts)
        finite = torch.isfinite(weights) & (weights >= 0)
        torch._assert_async(
            (allowed & (finite | (ids == -1))).all(),
            "Invalid routing: ids must be in [-1, num_experts) and weights "
            "finite/nonnegative",
        )

    def _run_pipelined(self, x, weights, ids, blocks=None):
        from ..moe_align_block_size import moe_align_block_size
        from .decode_pipeline import split_blocks

        assert self.pipeline is not None and self.transfer is not None
        plan = self.buffers
        self.pipeline.enqueue(self.transfer, plan)
        tokens = x.shape[0]
        n = ids.numel()
        block = marlin_block_size(tokens, self.top_k, self.bank_rows, self.num_experts)
        if blocks is not None:
            ordered, rows, total, _ = blocks
            groups = ((ordered[: n * block], rows[:n], total),)
        else:
            # All valid experts already have a physical row. Preserve
            # logical order and translate each block just once.
            ordered, rows, total = moe_align_block_size(
                ids, block, self.num_experts, None, ignore_invalid_experts=True
            )
            if self.pipeline.split(tokens):
                groups = split_blocks(plan, ordered, rows, total, n, block)
            else:
                _remap_blocks[(triton.cdiv(rows.numel(), 128),)](
                    rows,
                    total,
                    plan.step_map,
                    rows.numel(),
                    block,
                    self.num_experts,
                    128,
                )
                groups = ((ordered, rows, total),)
        # Both passes read the same bank and write disjoint output lanes.
        partition = (self.bank, plan.step_map, self.bank_rows)
        return self._run_marlin(
            x, weights, ids, (partition,) * len(groups), decode_groups=groups
        )

    def _activate_and_wait(self, *args, **kwargs):
        self.experts.activation(*args, **kwargs)
        assert self.pipeline is not None
        self.pipeline.wait_down()

    def _run_marlin(
        self,
        x,
        weights,
        ids,
        partitions,
        *,
        cold_only=False,
        decode_groups=None,
    ):
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            _fused_marlin_moe,
            marlin_moe_intermediate_size,
        )
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )
        from vllm.scalar_type import ScalarType
        from vllm.v1.worker.workspace import current_workspace_manager

        experts = self.experts
        tokens, hidden = x.shape
        top_k = ids.shape[1]
        rows_count = tokens * top_k
        inner = marlin_moe_intermediate_size(
            self.bank["w13_weight"], self.bank["w2_weight"]
        )
        # Same manager as the stock kernels: stable addresses once locked.
        cache13, cache2, rows = current_workspace_manager().get_simultaneous(
            ((rows_count * max(2 * inner, hidden),), x.dtype),
            ((rows_count, inner), x.dtype),
            ((rows_count, hidden), x.dtype),
        )
        # The pipeline assigns every valid route to exactly one bank pass.
        # Padding is the only unwritten output, so we can mask it at reduction.
        mask_padding = (
            decode_groups is not None and hidden == 2048 and x.dtype == torch.bfloat16
        )
        if not mask_padding:
            rows.zero_()
        for i, (tensors, expert_map, slots) in enumerate(partitions):
            block = marlin_block_size(tokens, top_k, slots, self.num_experts)
            routed = ids
            if decode_groups is not None:
                sorted_ids, expert_ids, post_padded = decode_groups[i]
            elif cold_only:
                assert isinstance(self.stage, PackedPrefill)
                sorted_ids, expert_ids, post_padded = moe_align_block_size(
                    ids,
                    block,
                    self.num_experts,
                    self.stage.identity,
                    ignore_invalid_experts=True,
                )
                blocks = expert_ids.numel()
                mapping = self.hot_map if self.stage.fixed_slots else expert_map
                cold_base = (
                    self.stage.starts[self.index % 2] if self.stage.fixed_slots else -1
                )
                _remap_blocks[(triton.cdiv(blocks, 128),)](
                    expert_ids,
                    post_padded,
                    mapping,
                    blocks,
                    block,
                    self.num_experts,
                    128,
                    cold_base,
                )
            elif slots > self.num_experts:
                # Align by logical id (absent experts already padding), then
                # map the blocks to rows; the align op never sees a row id.
                routed = mask_routes(ids, expert_map)
                sorted_ids, logical_ids, post_padded = moe_align_block_size(
                    routed, block, self.num_experts, None, ignore_invalid_experts=True
                )
                expert_ids = physical_block_experts(
                    logical_ids, post_padded, block, expert_map, self.num_experts
                )
            else:
                sorted_ids, expert_ids, post_padded = moe_align_block_size(
                    ids,
                    block,
                    self.num_experts,
                    expert_map,
                    ignore_invalid_experts=True,
                )
            # Only the final pass depends on host data. A hit pass can
            # consume both of its projections as soon as routing is ready.
            wait = decode_groups is not None and i == len(partitions) - 1
            if wait:
                assert self.pipeline is not None
                self.pipeline.wait_gate_up()
            _fused_marlin_moe(
                hidden_states=x,
                w1=tensors["w13_weight"],
                w2=tensors["w2_weight"],
                bias1=experts.w1_bias,
                bias2=experts.w2_bias,
                w1_scale=self._scale(tensors, "w13_weight_scale"),
                w2_scale=self._scale(tensors, "w2_weight_scale"),
                topk_weights=weights,
                num_topk=top_k,
                quant_type=ScalarType.from_id(experts.quant_type_id),
                apply_router_weight_on_input=self.apply_router_weight_on_input,
                expert_map=expert_map,
                block_size_m=block,
                sorted_token_ids=sorted_ids,
                expert_ids=expert_ids,
                num_tokens_post_padded=post_padded,
                activation=self.activation,
                activation_func=self._activate_and_wait if wait else experts.activation,
                topk_ids=routed,
                global_scale1=self._scale(tensors, "w13_weight_scale_2"),
                global_scale2=self._scale(tensors, "w2_weight_scale_2"),
                w1_zeros=experts.w1_zp,
                w2_zeros=experts.w2_zp,
                workspace=self.marlin_workspace,
                intermediate_cache13=cache13,
                intermediate_cache2=cache2,
                output=rows,
                activation_config=experts.activation_config,
            )
        # Rows already carry the router weights (second GEMM multiplies them).
        if mask_padding:
            from .decode_pipeline import sum_routes

            return sum_routes(rows, ids)
        return torch.sum(rows.view(tokens, top_k, hidden), dim=1)

    @staticmethod
    def _scale(tensors: dict[str, torch.Tensor], name: str) -> torch.Tensor:
        # Scales and globals are indexed by the same physical row as the
        # weights of the partition being run (bank rows or host rows).
        return tensors[name]

    def stats(self) -> dict[str, int]:
        return {
            "decode_steps": self.decode_steps,
            "partition_steps": self.partition_steps,
            "slots": self.slots,
        }


__all__ = [
    "TENSORS",
    "PoolLayer",
    "marlin_block_size",
    "mask_routes",
    "physical_block_experts",
]
