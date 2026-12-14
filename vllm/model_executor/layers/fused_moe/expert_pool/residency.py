# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a calibrated placement while preserving the physical GPU row budget."""

import hashlib
import json
from pathlib import Path

import torch


def load_layout(path, model, layers, experts, top_k, slots):
    data = json.loads(Path(path).read_text())
    expected = {
        "format": 1,
        "layers": layers,
        "experts": experts,
        "top_k": top_k,
        "budget": layers * slots,
    }
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("residency profile does not match the model or weight budget")
    config = Path(model) / "config.json"
    if config.is_file() and hashlib.sha256(config.read_bytes()).hexdigest() != data.get(
        "config_sha256"
    ):
        raise ValueError("residency profile model configuration digest mismatch")
    rows = data["resident_ids"]
    if len(rows) != layers or sum(map(len, rows)) != slots * layers:
        raise ValueError("incorrect total number of resident rows in the profile")
    for ids in rows:
        if (
            not top_k <= len(ids) < experts
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < experts for i in ids)
        ):
            raise ValueError("invalid or duplicate expert ID in residency profile")
    return rows


def initialize_tables(pool, ids_by_layer):
    tables = pool.tables
    e = tables.num_experts
    hot = torch.full((tables.num_layers, e), -1, dtype=torch.int32)
    cold = torch.arange(e, dtype=torch.int32).repeat(tables.num_layers, 1)
    owners = torch.full((tables.pool_rows,), -1, dtype=torch.int32)
    for index, ids in enumerate(ids_by_layer):
        start = pool.offset(index)
        physical = torch.arange(start, start + len(ids), dtype=torch.int32)
        hot[index, ids] = physical
        cold[index, ids] = -1
        owners[start : start + len(ids)] = (
            torch.tensor(ids, dtype=torch.int32) + index * e
        )
    tables.hot_phys.copy_(hot.flatten())
    tables.cold_phys.copy_(cold.flatten())
    tables.row_key[: tables.pool_rows].copy_(owners)
