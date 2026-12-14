# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build Marlin windows one layer ahead from GPU and pinned rows."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.model_executor.layers.fused_moe.expert_pool.row_transfer import word_views
from vllm.triton_utils import tl, triton


@triton.jit
def cold_plan(
    hot, src, dst, physical, count, start, E: tl.constexpr, BLOCK: tl.constexpr
):
    expert = tl.arange(0, BLOCK)
    row = tl.load(hot + expert, expert < E, 0)
    cold = row < 0
    offset = tl.cumsum(cold.to(tl.int32), 0) - 1
    staged = start + offset
    tl.store(src + offset, expert, cold)
    tl.store(dst + offset, staged, cold)
    tl.store(physical + expert, tl.where(cold, staged, row), expert < E)
    tl.store(count, tl.sum(cold.to(tl.int32), 0))


def allocate_prefill_plan(device, experts):
    def rows():
        return torch.empty(experts, dtype=torch.int32, device=device)

    return SimpleNamespace(
        gather_src=rows(),
        gather_dst=rows(),
        step_map=rows(),
        gather_count=torch.empty((), dtype=torch.int32, device=device),
    )


class PackedPrefill:
    def __init__(
        self, device, sources, pool, num_experts, min_tokens, mode, plan_path=None
    ):
        self.min_tokens = min_tokens
        self.mode = mode
        self.points = []
        if mode == "calibrated":
            if not plan_path:
                raise ValueError("calibrated prefill requires a measured plan")
            plan = json.loads(Path(plan_path).read_text())
            prop = torch.cuda.get_device_properties(device)
            if (
                plan["device"] != prop.name
                or plan["sm_count"] != prop.multi_processor_count
                or plan["row_bytes"] != pool.row_bytes
                or plan["experts"] != num_experts
                or plan["resident_rows"] != pool.tables.pool_rows
            ):
                raise ValueError(
                    "prefill timing plan does not match this device and expert layout"
                )
            self.points = sorted((p["tokens"], p["mode"]) for p in plan["points"])
            allowed = {
                "direct",
                "partition",
                "dense-dma",
                "selective-sync",
                "selective",
            }
            if (
                not self.points
                or len({n for n, _ in self.points}) != len(self.points)
                or any(
                    type(n) is not int or n <= 0 or m not in allowed
                    for n, m in self.points
                )
            ):
                raise ValueError("invalid prefill selection points")
        self.layers = []
        self.identity = torch.arange(num_experts, dtype=torch.int32, device=device)
        self.num_experts = num_experts
        self.prefill_bank = getattr(pool, "prefill_bank", None)
        self.cold_enabled = self.prefill_bank is not None
        self.fixed_slots = os.getenv("MOE_FIXED_PREFILL_SLOTS") == "1"
        self.buffers = []
        self.reused_rows = num_experts if pool.staging_slots >= num_experts else 0
        self.bytes = 0
        if self.prefill_bank is not None:
            base = pool.tables.pool_rows
            self.starts = (base, base + num_experts)
            self.bank_views = word_views(self.prefill_bank)
            self.plans = [
                allocate_prefill_plan(device, num_experts) for _ in self.starts
            ]
            self.buffers = [
                {
                    k: v[start : start + num_experts]
                    for k, v in self.prefill_bank.items()
                }
                for start in self.starts
            ]
            self.bytes = num_experts * pool.row_bytes
        else:
            if self.reused_rows:
                self.buffers.append(
                    {k: v[:num_experts] for k, v in pool.staging.items()}
                )
            while len(self.buffers) < 2:
                buf = {
                    k: torch.empty(v.shape, dtype=v.dtype, device=device)
                    for k, v in sources.items()
                }
                self.bytes += sum(x.numel() * x.element_size() for x in buf.values())
                self.buffers.append(buf)
        self.views = [word_views(b) for b in self.buffers]
        self.stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.staged = 0
        self.lookahead = os.getenv("MOE_EARLY_PREFETCH") == "1"

    def applies(self, x):
        return (
            x.shape[0] >= self.min_tokens
            and not torch.cuda.is_current_stream_capturing()
        )

    def mode_for(self, tokens):
        if self.mode != "calibrated":
            return self.mode
        # Nearest measured size in log space. Selection uses the public shape only.
        for (left, mode), (right, _) in zip(self.points, self.points[1:]):
            if tokens * tokens <= left * right:
                return mode
        return self.points[-1][1]

    def cold_only(self, mode):
        return self.cold_enabled and mode in ("selective", "selective-sync")

    def fill(self, index, mode):
        layer = self.layers[index]
        which = index % 2
        if mode in ("dense-dma", "partition"):
            for name, source in layer.sources.items():
                self.buffers[which][name].copy_(source, non_blocking=True)
        elif self.cold_only(mode) and self.fixed_slots:
            layer.transfer.pack(self.views[which], layer.hot_map, cold_only=True)
        elif self.cold_only(mode):
            plan = self.plans[which]
            cold_plan[(1,)](
                layer.hot_map,
                plan.gather_src,
                plan.gather_dst,
                plan.step_map,
                plan.gather_count,
                self.starts[which],
                self.num_experts,
                triton.next_power_of_2(self.num_experts),
                num_warps=4,
            )
            layer.transfer.gather_into(plan, self.bank_views)
        else:
            layer.transfer.pack(self.views[which], layer.hot_map)

    def enqueue(self, index, compute, mode):
        # The previous consumer of this parity and any prior decode writes to the
        # shared scratch precede this dependency. Record ready only after all fields.
        self.stream.wait_stream(compute)
        with torch.cuda.stream(self.stream):
            self.fill(index, mode)
            self.ready[index % 2].record(self.stream)

    def acquire(self, layer, mode=None):
        index = layer.index
        compute = torch.cuda.current_stream()
        mode = self.mode if mode is None else mode
        if mode == "selective-sync":
            self.fill(index, mode)
        elif self.lookahead and mode == "selective":
            if index == 0:
                self.enqueue(0, compute, mode)
                if len(self.layers) > 1:
                    self.enqueue(1, compute, mode)
            compute.wait_event(self.ready[index % 2])
        else:
            if index == 0:
                self.enqueue(0, compute, mode)
            compute.wait_event(self.ready[index % 2])
            if index + 1 < len(self.layers):
                self.enqueue(index + 1, compute, mode)
        self.staged += 1
        return self.buffers[index % 2]

    def after_compute(self, layer, mode):
        successor = layer.index + 2
        if self.lookahead and mode == "selective" and successor < len(self.layers):
            # enqueue's wait_stream records the compute tail after the last reader
            # of this parity, even though execution of that reader can be in flight.
            self.enqueue(successor, torch.cuda.current_stream(), mode)
