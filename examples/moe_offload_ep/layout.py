# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate the BF16 EP worker's placement from a per-layer route histogram."""

import argparse

import numpy as np

from vllm.distributed.eplb.policy.default import DefaultEplbPolicy


def validate_layout(layout, layers):
    if layout.shape != (layers, 4, 256) or not np.issubdtype(
        layout.dtype, np.signedinteger
    ):
        raise ValueError("Expected a signed integer array [layers, 4, 256]")
    for home, owner, slots, _ in layout:
        if not np.all((owner == -1) | (owner == home)):
            raise ValueError("Each resident expert must belong to its home rank")
        for rank in range(2):
            if np.count_nonzero(home == rank) != 128 or not np.array_equal(
                np.sort(slots[owner == rank]), np.arange(64)
            ):
                raise ValueError(
                    "Expected 128 experts and 64 distinct hot slots per rank"
                )


def build_layout(counts):
    if (
        counts.ndim != 2
        or counts.shape[1] != 256
        or not counts.shape[0]
        or counts.dtype.kind not in "iuf"
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
    ):
        raise ValueError("Expected nonnegative route counts shaped [layers, 256]")
    counts = counts.astype(np.float64)
    experts = counts.shape[1]
    ranks = 2
    per_rank = experts // ranks
    resident = per_rank // 2
    placement = DefaultEplbPolicy.rebalance_experts_hierarchical(
        counts, experts, num_groups=1, num_nodes=1, num_gpus=ranks
    ).reshape(-1, ranks, per_rank)
    layouts = []
    for layer_counts, slots in zip(counts, placement, strict=True):
        home = np.argsort(slots.ravel()) // per_rank
        owner = np.full(experts, -1)
        hot = np.zeros(experts, dtype=np.int32)
        for rank, shard in enumerate(slots):
            chosen = shard[np.argsort(-layer_counts[shard], kind="stable")[:resident]]
            owner[chosen] = rank
            hot[chosen] = np.arange(resident)
        cold = np.zeros(experts, dtype=np.int32)
        cold[owner == -1] = np.arange(experts - ranks * resident)
        layouts.append(np.stack([home, owner, hot, cold]))
    layout = np.asarray(layouts, dtype=np.int32)
    validate_layout(layout, len(counts))
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", required=True, help="NumPy route histogram")
    parser.add_argument("--output", required=True, help="Output layout .npy path")
    args = parser.parse_args()
    counts = np.load(args.counts, allow_pickle=False)
    np.save(args.output, build_layout(counts))


if __name__ == "__main__":
    main()
