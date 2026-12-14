# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load device-specific coarse crossover measurements for wide decode graphs."""

import json
from pathlib import Path

import torch


def decode_mask(path, device, pool, experts, top_k, decode_tokens):
    plan = json.loads(Path(path).read_text())
    prop = torch.cuda.get_device_properties(device)
    geometry = (
        prop.name,
        prop.multi_processor_count,
        experts,
        top_k,
        pool.tables.pool_rows,
        pool.row_bytes,
    )
    if geometry != tuple(
        plan.get(k)
        for k in (
            "device",
            "sm_count",
            "experts",
            "top_k",
            "resident_rows",
            "row_bytes",
        )
    ):
        raise ValueError(
            "wide decode plan does not match this device and expert layout"
        )
    pts = sorted((p["tokens"], p["mode"]) for p in plan["points"])
    if (
        not pts
        or len({n for n, _ in pts}) != len(pts)
        or any(
            type(n) is not int or n <= 0 or m not in ("planned", "direct")
            for n, m in pts
        )
    ):
        raise ValueError("invalid wide decode crossover points")
    result = []
    for n in range(decode_tokens + 1):
        if n <= 128 // top_k:
            result.append(True)
            continue
        mode = pts[-1][1]
        for (lo, left), (hi, _) in zip(pts, pts[1:]):
            if n * n <= lo * hi:
                mode = left
                break
        result.append(mode == "planned")
    return tuple(result)
