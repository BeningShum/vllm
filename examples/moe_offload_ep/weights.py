# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from functools import lru_cache

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from .shared import PinnedShared


@lru_cache(maxsize=4)
def weight_index(model):
    index = model / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_bytes())["weight_map"]
    return {}


def make_banks(model, layer, layout, rank, cfg):
    _, owner, hotrow, _ = layout
    ids = np.flatnonzero(owner == rank)
    ids = ids[np.argsort(hotrow[ids])]
    hot = []
    host = []
    for name in ("gate_up_proj", "down_proj"):
        key = f"model.language_model.layers.{layer}.mlp.experts.{name}"
        shard = weight_index(model).get(key, "model.safetensors")
        if (
            not shard.endswith(".safetensors")
            or (model / shard).parent != model
            or shard.startswith("/")
        ):
            raise ValueError("Invalid checkpoint shard name")
        with safe_open(model / shard, framework="pt", device="cpu") as f:
            raw = f.get_tensor(key)
            dims = (
                (2 * cfg.moe_intermediate_size, cfg.hidden_size)
                if name == "gate_up_proj"
                else (cfg.hidden_size, cfg.moe_intermediate_size)
            )
            if raw.dtype != torch.bfloat16 or raw.shape != (256, *dims):
                raise ValueError(f"Unexpected checkpoint layout for {key}")
            shared = PinnedShared(raw.shape)
            for begin in range(rank * 128, (rank + 1) * 128, 8):
                v = raw[begin : begin + 8]
                if name == "gate_up_proj":
                    gate, up = v.chunk(2, dim=1)
                    v = torch.cat((up, gate), dim=1)
                shared.cpu[begin : begin + 8].copy_(v)
        dist.barrier(device_ids=[torch.cuda.current_device()])
        hot.append(shared.cpu.index_select(0, torch.from_numpy(ids)).cuda())
        host.append(shared)
    return hot, host
