# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from pathlib import Path

import torch
import triton

from .base import BalancedWorker
from .ops import pack, plan
from .remap import remap


class Worker(BalancedWorker):
    @torch.inference_mode()
    def load_model(self, *, load_dummy_weights=False):
        config = self.vllm_config
        parallel = config.parallel_config
        from vllm.model_executor.layers.fused_moe.expert_pool.native import (
            check_topology,
        )

        check_topology(parallel)
        if parallel.tensor_parallel_size != 2 or parallel.nnodes != 1:
            raise ValueError("The BF16 expert offload worker requires TP=2, EP=2, DP=1")
        if (
            config.offload_config.moe_expert_pool_rows
            or config.offload_config.uva.cpu_offload_gb
            or config.offload_config.prefetch.offload_group_size
        ):
            raise ValueError("Use the EP worker without additional offload options")
        if config.model_config.hf_text_config.num_experts != 256:
            raise ValueError("The BF16 EP kernels require 256 logical experts")
        self.layout_path = Path(os.environ["MOE_EP_LAYOUT"]).expanduser().resolve()
        self.model_path = Path(config.model_config.model).expanduser().resolve()
        self.prefill_min_rows = int(
            os.getenv(
                "MOE_EP_PREFILL_MIN_ROWS", config.scheduler_config.max_num_seqs + 1
            )
        )
        if (
            self.prefill_min_rows <= 0
            or not self.model_path.is_dir()
            or not self.layout_path.is_file()
        ):
            raise ValueError(
                "Expected a positive threshold, local checkpoint and EP layout"
            )
        result = super().load_model(load_dummy_weights=load_dummy_weights)
        self.activate()
        self.initial = self.layout[:, 2].clone().masked_fill_(self.layout[:, 1] < 0, -1)
        self.slots = self.initial.clone()
        self.heat = torch.zeros_like(self.slots)
        self.flags = self.slots.new_zeros(2)
        self.windows = [
            [v.new_empty((128, *v.shape[1:])) for v in self.hot[0]] for _ in range(2)
        ]
        self.work = self.slots.new_empty((2, 128))
        self.maps = self.slots.new_empty((2, 256))
        self.count = torch.zeros(2, 4, dtype=torch.int64, device="cuda")
        self.copy = torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.free = [torch.cuda.Event() for _ in range(2)]
        self.ids0 = [
            torch.argsort(
                self.initial[index].masked_fill(
                    self.layout[index, 1] != self.rank, 1000
                ),
                stable=True,
            )[:64].cpu()
            for index in range(self.layer_count)
        ]
        self.policy = os.getenv("MOE_EP_POLICY", "freq-balance")
        self.reset_policy(self.policy)
        return result

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        self.reset_policy(self.policy)
        return result

    @torch.inference_mode()
    def reset_policy(self, name):
        if name not in ("static-fixed", "static-balance", "freq-fixed", "freq-balance"):
            raise ValueError(f"Unknown expert policy {name!r}")
        torch.cuda.synchronize()
        for index in range(self.layer_count):
            for t, obj in zip(self.hot[index], self.host[index]):
                t.copy_(obj.cpu.index_select(0, self.ids0[index]))
        self.slots.copy_(self.initial)
        self.heat.zero_()
        self.flags.copy_(
            torch.tensor(
                [name.startswith("freq"), name.endswith("balance")], dtype=torch.int32
            )
        )
        self.count.zero_()
        torch.cuda.synchronize()

    def fill(self, index, ids, wide):
        s = index % 2
        n = 1 if wide else ids.numel()
        plan[(1,)](
            ids,
            self.layout[index, 0],
            self.slots[index],
            self.heat[index],
            self.flags,
            self.work[s],
            self.maps[s],
            self.count[int(wide)],
            n,
            triton.next_power_of_2(n),
            self.rank,
            wide,
            num_warps=4,
        )
        for h, t, w in zip(self.views[index], self.hot[index], self.windows[s]):
            pack[(128, 64)](h, t, w, self.work[s], t[0].numel(), num_warps=4)

    def dynamic(self, index, x, p, ids, out):
        from flashinfer.fused_moe.core import cutlass_fused_moe

        if ids.numel() == 0:
            out.zero_()
            return
        ids = ids.contiguous()
        wide = x.shape[0] >= self.prefill_min_rows
        s = index % 2
        stream = torch.cuda.current_stream()
        if wide:
            if index == 0:
                self.copy.wait_stream(stream)
                with torch.cuda.stream(self.copy):
                    self.fill(index, ids, True)
                    self.ready[s].record()
            stream.wait_event(self.ready[s])
            if index + 1 < self.layer_count:
                with torch.cuda.stream(self.copy):
                    nxt = 1 - s
                    if index >= 1:
                        self.copy.wait_event(self.free[nxt])
                    self.fill(index + 1, ids, True)
                    self.ready[nxt].record()
        else:
            self.fill(index, ids, False)
        mapped = torch.empty_like(ids)
        remap[(triton.cdiv(ids.numel(), 256),)](
            ids, self.maps[s], mapped, ids.numel(), self.rank
        )
        w1, w2 = self.windows[s]
        cutlass_fused_moe(
            input=x,
            token_selected_experts=mapped,
            token_final_scales=p,
            fc1_expert_weights=w1,
            fc2_expert_weights=w2,
            quant_scales=[],
            output=out,
            output_dtype=torch.bfloat16,
            tp_size=1,
            tp_rank=0,
            ep_size=2,
            ep_rank=self.rank,
        )
        if wide:
            self.free[s].record(stream)
            if index + 1 == self.layer_count:
                stream.wait_stream(self.copy)

    def stats(self):
        return dict(
            rank=self.rank,
            counts=self.count.cpu().tolist(),
            changed=int((self.slots != self.initial).sum().item()),
        )
