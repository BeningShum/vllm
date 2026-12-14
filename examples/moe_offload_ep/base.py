# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the BF16 expert staging callback to each rank's local CUTLASS instance."""

import gc
import re
from functools import partial

import numpy as np
import torch

from vllm.v1.worker.gpu_worker import Worker

from .layout import validate_layout
from .weights import make_banks


class BalancedWorker(Worker):
    def _apply(
        self, index, output, hidden_states, w1, w2, topk_weights, topk_ids, **kwargs
    ):
        self.dynamic(index, hidden_states, topk_weights, topk_ids, output)

    @torch.inference_mode()
    def activate(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts import flashinfer_cutlass_moe

        cfg = self.vllm_config.model_config.hf_text_config
        self.layer_count = cfg.num_hidden_layers
        layouts = np.load(self.layout_path, allow_pickle=False)
        validate_layout(layouts, self.layer_count)
        self.layout = torch.from_numpy(layouts.astype(np.int32, copy=False)).cuda()
        layers = []
        for name, module in self.model_runner.get_model().named_modules():
            match = re.search(r"layers\.(\d+)\.", name)
            if not match or "w13_weight" not in module._parameters:
                continue
            experts = getattr(
                getattr(module.quant_method, "moe_kernel", None), "fused_experts", None
            )
            if (
                not isinstance(experts, flashinfer_cutlass_moe.FlashInferExperts)
                or experts.ep_size != 2
                or experts.ep_rank != self.rank
                or experts.tp_size != 1
                or module.w13_weight.shape
                != (128, 2 * cfg.moe_intermediate_size, cfg.hidden_size)
                or module.w2_weight.shape
                != (128, cfg.hidden_size, cfg.moe_intermediate_size)
                or module.w13_weight.dtype != torch.bfloat16
                or module.w2_weight.dtype != torch.bfloat16
                or module.activation != MoEActivation.SILU
                or module.apply_router_weight_on_input
            ):
                raise ValueError(
                    f"{name}: expected BF16 FlashInfer CUTLASS EP2 with SiLU"
                )
            layers.append((int(match[1]), module, experts))
        layers.sort(key=lambda item: item[0])
        if [idx for idx, _, _ in layers] != list(range(self.layer_count)) or len(
            {id(experts) for _, _, experts in layers}
        ) != self.layer_count:
            raise ValueError(
                "Expected one distinct CUTLASS expert kernel per decoder layer"
            )
        self.hot, self.host, self.views = [], [], []
        for index, module, experts in layers:
            hot, host = make_banks(
                self.model_path, index, layouts[index], self.rank, cfg
            )
            self.host.append(host)
            self.hot.append(hot)
            self.views.append([obj.gpu for obj in host])
            # The prepare/finalize wrapper needs the original problem shape.
            # Only _apply consumes weights and passes the populated window.
            experts.apply = partial(self._apply, index)
            for attr, tensor in zip(("w13_weight", "w2_weight"), hot):
                stub = tensor[:1].expand(128, -1, -1)
                setattr(module, attr, torch.nn.Parameter(stub, requires_grad=False))
        gc.collect()
        torch.cuda.empty_cache()

    def shutdown(self):
        try:
            if getattr(self, "host", None):
                torch.cuda.synchronize()
                self.views.clear()
                for fields in self.host:
                    for obj in fields:
                        obj.close()
                self.host.clear()
        finally:
            super().shutdown()
