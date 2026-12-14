# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage expert projections for unmodified vLLM MoE kernels.

Keep expert IDs, shapes, strides and quantization metadata in the kernel's
native layout. Layers with the same layout reuse a single address-stable
window. The model runner executes routed experts in layer order.
"""

import torch
from torch import nn

from vllm.config.parallel import ParallelConfig
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


def check_topology(parallel: ParallelConfig) -> None:
    tp = parallel.tensor_parallel_size
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or (tp != 1 and not (tp == 2 and parallel.enable_expert_parallel))
    ):
        raise ValueError("Expert offload requires a single GPU or TP=2 with EP=2")
    if parallel.enable_eplb:
        raise ValueError("Live EPLB would exchange partially staged expert weights")


def use_marlin_pool(layer, config) -> bool:
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
    from vllm.model_executor.utils import is_weights_pre_processed

    parallel = config.parallel_config
    check_topology(parallel)
    opts = config.offload_config
    if opts.moe_expert_pool_backend == "native" or is_weights_pre_processed():
        return False
    return (
        parallel.tensor_parallel_size == 1
        and type(layer.quant_method) is ModelOptNvFp4FusedMoE
        and layer.quant_method.nvfp4_backend == NvFp4MoeBackend.MARLIN
        and not layer.moe_config.moe_parallel_config.use_ep
        and not layer.moe_config.moe_parallel_config.is_sequence_parallel
        and 0 < layer.top_k <= min(64, opts.moe_expert_pool_rows)
        and opts.moe_expert_pool_rows < layer.local_num_experts <= 512
    )


def projections(layer: nn.Module):
    # Leave bias, zero points, scales and routing metadata untouched. Packed
    # quantizers may rename parameters during process_weights_after_loading.
    for name, param in layer.named_parameters(recurse=False):
        if (
            name
            in {
                "w13_weight",
                "w2_weight",
                "w13_qweight",
                "w2_qweight",
                "w13_weight_packed",
                "w2_weight_packed",
                "w13_packed_weight",
                "w2_packed_weight",
            }
            and param.ndim >= 2
            and param.numel()
            and not param.is_meta
        ):
            yield name, param


def offload_projections(layer: nn.Module) -> None:
    # Retain the original Parameter and its checkpoint loader attributes.
    # device_loading_context brings one layer back for native post-processing.
    for _, param in projections(layer):
        param.data = param.data.cpu()


class Placement:
    """Logical expert -> hot slot. All routing decisions stay on device."""

    def __init__(self, experts: int, rows: int, device: torch.device, frequency: bool):
        self.experts = experts
        self.frequency = frequency
        self.resident = torch.arange(rows, device=device)
        self.score = torch.zeros(experts, dtype=torch.int64, device=device)

    def plan(self, ids: torch.Tensor | None):
        e = self.experts
        old = self.score.new_full((e,), -1)
        slots = torch.arange(self.resident.numel(), device=old.device)
        old.scatter_(0, self.resident, slots)
        if ids is None:
            # Internal routing or rank-local dispatch. The caller cannot infer
            # which rows the native kernel will read from global router IDs.
            return torch.ones_like(old, dtype=torch.bool), old, old
        flat = ids.reshape(-1).long()
        seen = old.new_zeros(e + 1, dtype=torch.bool)
        seen.index_fill_(0, torch.where((flat >= 0) & (flat < e), flat, e), True)
        active = seen[:e]
        if self.frequency:
            self.score.sub_((self.score + 15) >> 4).add_(active.long() * 256)
            priority = self.score
        else:
            # Age only resident rows. Active misses outrank every idle slot.
            self.score.sub_(1).masked_fill_(active, 0)
            priority = self.score
        # Pair highest-scoring misses with lowest-scoring idle slots. The
        # two sets are disjoint, so no transfer can overwrite an active hit.
        k = slots.numel()
        candidates = priority.masked_fill(
            ~active | (old >= 0), torch.iinfo(torch.int64).min
        )
        victims = priority[self.resident].masked_fill(
            active[self.resident], torch.iinfo(torch.int64).max
        )
        incoming = candidates.argsort(descending=True, stable=True)[:k]
        outgoing = victims.argsort(stable=True)
        admit = candidates[incoming] > victims[outgoing]
        self.resident.scatter_(
            0, outgoing, torch.where(admit, incoming, self.resident[outgoing])
        )
        new = old.new_full((e,), -1)
        new.scatter_(0, self.resident, slots)
        return active, old, new


@triton.jit
def _stage_rows(
    Host,
    Hot,
    Window,
    Active,
    Old,
    New,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    if tl.load(Active + expert):
        src = tl.load(Old + expert)
        dst = tl.load(New + expert)
        for start in range(tl.program_id(1) * BLOCK, ROW, tl.num_programs(1) * BLOCK):
            col = start + tl.arange(0, BLOCK)
            ix = expert * ROW + col
            if src >= 0:
                data = tl.load(Hot + src * ROW + col, col < ROW, 0)
            else:
                data = tl.load(Host + ix, col < ROW, 0)
                if dst >= 0:
                    tl.store(Hot + dst * ROW + col, data, col < ROW)
            tl.store(Window + ix, data, col < ROW)


class Projection:
    def __init__(self, param, window, experts, rows):
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        cuda = window.is_cuda
        host = param.detach().cpu()
        if cuda and not host.is_pinned():
            host = host.pin_memory()
        self.host = host
        self.window = window
        self.row_bytes = 0
        # Packed opaque layouts without an expert-major axis must be restored
        # whole. In particular, never infer row boundaries from numel alone.
        if host.shape[0] == experts and host.is_contiguous():
            self.row_bytes = host[0].numel() * host.element_size()
            self.hot = host[:rows].to(window.device, copy=True)
            self.source = (
                get_accelerator_view_from_cpu_tensor(host.view(torch.uint8))
                if cuda
                else host
            )
        param.data = window

    def stage(self, active, old, new):
        if not self.row_bytes:
            self.window.copy_(self.host, non_blocking=True)
        elif self.window.is_cuda:
            _stage_rows[(active.numel(), min(128, triton.cdiv(self.row_bytes, 1024)))](
                self.source,
                self.hot.view(torch.uint8),
                self.window.view(torch.uint8),
                active,
                old,
                new,
                self.row_bytes,
                1024,
            )
        else:
            # CPU reference, also usable for validating packed row layouts.
            for expert in active.nonzero().flatten().tolist():
                src = int(old[expert])
                dst = int(new[expert])
                row = self.hot[src] if src >= 0 else self.host[expert]
                if src < 0 and dst >= 0:
                    self.hot[dst].copy_(row)
                self.window[expert].copy_(row)


class NativeStage:
    def __init__(self, layer, windows, device, rows, policy, use_ep):
        self.use_ep = use_ep
        experts = layer.local_num_experts
        self.placement = Placement(experts, rows, device, policy == "layer-frequency")
        self.fields = []
        for name, param in projections(layer):
            key = (name, param.shape, param.stride(), param.dtype, device)
            if key not in windows:
                windows[key] = torch.empty_strided(
                    param.shape, param.stride(), dtype=param.dtype, device=device
                )
            self.fields.append(Projection(param, windows[key], experts, rows))
        if not self.fields:
            raise ValueError(
                f"{layer.layer_name}: no native routed expert projection parameters "
                "were found after weight conversion"
            )
        logger.info_once(
            "Staging expert projections in native kernel layout with "
            "layer-local %s replacement",
            "frequency" if self.placement.frequency else "LRU",
        )

    def reset(self):
        """Discard synthetic profile and CUDA graph capture routes in place."""
        placement = self.placement
        placement.score.zero_()
        rows = placement.resident.numel()
        placement.resident.copy_(torch.arange(rows, device=placement.resident.device))
        for field in self.fields:
            if field.row_bytes:
                field.hot.copy_(field.host[:rows], non_blocking=True)

    def prepare(self, ids=None):
        plan = self.placement.plan(None if self.use_ep else ids)
        for field in self.fields:
            field.stage(*plan)
