# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the same 48 MoE inputs and placements under two transfer schedules."""

import hashlib
import json
import statistics
from contextlib import contextmanager
from unittest.mock import patch

import torch
from decode import STEPS, measure, setup

from vllm import envs
from vllm.model_executor.layers.fused_moe.expert_pool.layer import PoolLayer
from vllm.model_executor.layers.fused_moe.expert_pool.tables import check_global_tables
from vllm.v1.engine.llm_engine import LLMEngine


def snapshot(tables):
    return [(x, x.clone()) for x in vars(tables).values() if torch.is_tensor(x)]


def restore(state, layers):
    # Reconstruct bank contents as well as placement. Scratch has no live owner
    # between steps and is filled by the next invocation's own gather.
    for dest, saved in state:
        dest.copy_(saved)
    keys = layers[0].pool.tables.row_key
    for layer in layers:
        b = layer.buffers
        start, n = layer.offset, layer.slots
        b.gather_count.fill_(n)
        b.gather_src[:n].copy_(keys[start : start + n] % layer.num_experts)
        torch.arange(start, start + n, out=b.gather_dst[:n])
        layer.transfer.gather(b)


@contextmanager
def balanced(layers):
    original = [(layer.pipeline, layer.transfer_backend) for layer in layers]
    try:
        for layer in layers:
            layer.pipeline = None
            layer.transfer_backend = "balanced"
        yield
    finally:
        for layer, settings in zip(layers, original, strict=True):
            layer.pipeline, layer.transfer_backend = settings


def collect(engine, layers, prompts, targets, batch):
    original = PoolLayer.apply
    tables = layers[0].pool.tables
    trace = []
    initial = []
    recording = False

    def observe(active):
        nonlocal recording
        recording = active
        if active:
            if not trace:
                initial.extend(snapshot(tables))
            trace.append([])

    def capture(layer, x, weights, ids):
        if recording:
            assert x.shape[0] == batch and layer.index == len(trace[-1])
            trace[-1].append((x.clone(), weights.clone(), ids.clone()))
        return original(layer, x, weights, ids)

    # Observe an eager model only while collecting, outside all CUDA timings.
    with balanced(layers), patch.object(PoolLayer, "apply", capture):
        measure(engine, prompts, targets, batch, 0, observe)
    assert len(trace) == STEPS and all(len(rows) == len(layers) for rows in trace)
    inputs = [tuple(torch.stack(v) for v in zip(*rows, strict=True)) for rows in trace]
    return inputs, initial, snapshot(tables)


def metadata(layers):
    def stack(field):
        return torch.stack([getattr(layer.buffers, field) for layer in layers])

    count = stack("gather_count")
    src, dst = stack("gather_src"), stack("gather_dst")
    active = torch.arange(src.shape[1], device=src.device) < count
    return torch.cat(
        (
            count,
            stack("step_map"),
            src.masked_fill(~active, -1),
            dst.masked_fill(~active, -1),
        ),
        dim=1,
    )


def replay(layers, inputs, initial, trials):
    tables = layers[0].pool.tables
    buffers = tuple(v.clone() for v in inputs[0])
    args = list(zip(*buffers, strict=True))

    def update(step):
        for dst, src in zip(buffers, step, strict=True):
            dst.copy_(src)

    def run():
        return [layer.apply(*row) for layer, row in zip(layers, args, strict=True)]

    def capture():
        restore(initial, layers)
        update(inputs[0])
        run()
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = run()
        return graph, output

    with balanced(layers):
        reference = capture()
    candidate = capture()
    expected = []
    outputs = []
    errors = []
    for mode, (graph, out) in enumerate((reference, candidate)):
        restore(initial, layers)
        for i, step in enumerate(inputs):
            update(step)
            graph.replay()
            y = torch.stack(out)
            plan = metadata(layers)
            if mode == 0:
                outputs.append(y)
                expected.append(plan)
            else:
                if not torch.equal(plan, expected[i]):
                    raise RuntimeError(f"Plan differs at step {i}")
                diff = y.float() - outputs[i].float()
                errors.append(
                    torch.stack(
                        (
                            diff.norm(),
                            outputs[i].float().norm(),
                            diff.abs().max(),
                            diff.count_nonzero(),
                        )
                    )
                )
        check_global_tables(tables)
        if mode == 0:
            end_state = snapshot(tables)
        elif any(not torch.equal(a, b) for a, b in end_state):
            raise RuntimeError("Different final table state")
    outputs.clear()
    err = torch.stack(errors)
    if not torch.isfinite(err).all():
        raise RuntimeError("Non-finite MoE output")
    plans = torch.stack(expected)
    rows = int(plans[:, :, 0].sum())
    names = ("balanced", "pipelined")
    graphs = dict(zip(names, (reference[0], candidate[0]), strict=True))
    times = {mode: [] for mode in names}
    for i in range(trials):
        for name in names if i % 2 == 0 else reversed(names):
            restore(initial, layers)
            events = []
            for step in inputs:
                update(step)
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[name].replay()
                stop.record()
                events.append((start, stop))
            torch.cuda.current_stream().synchronize()
            times[name].append(statistics.mean(a.elapsed_time(b) for a, b in events))
    return {
        "rows": rows,
        "bytes": rows * layers[0].pool.row_bytes,
        "plan_sha256": hashlib.sha256(plans.cpu().numpy().tobytes()).hexdigest(),
        "relative_l2": float(err[:, 0].norm() / err[:, 1].norm()),
        "max_abs": float(err[:, 2].max()),
        "unequal": int(err[:, 3].sum()),
        "ms_per_48_layers": times,
        "median_ms": {name: statistics.median(v) for name, v in times.items()},
    }


@torch.inference_mode()
def main():
    args, config, prompts, targets = setup(__doc__, replay=True)
    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise ValueError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 to replay in-process")
    engine = LLMEngine.from_engine_args(config)
    (layers,) = engine.apply_model(
        lambda model: [
            m.expert_pool_layer
            for m in model.modules()
            if getattr(m, "expert_pool_layer", None) is not None
        ]
    )
    if len(layers) != 48 or any(layer.pipeline is None for layer in layers):
        raise ValueError("Expected 48 Qwen3-30B-A3B pipelined Marlin layers")
    stream = torch.cuda.Stream()
    results = []
    for batch in args.batches:
        if batch * 8 > layers[0].width:
            stage = layers[0].read_only_stage
            if stage is None or not stage.min_rows <= batch <= stage.max_rows:
                raise ValueError("Choose a lane cap covering this decode batch")
        inputs, initial, final = collect(engine, layers, prompts, targets, batch)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            row = replay(layers, inputs, initial, args.trials)
            restore(final, layers)
        torch.cuda.current_stream().wait_stream(stream)
        del inputs
        results.append({"batch": batch, **row})
        print(batch, row["median_ms"], row["rows"], row["relative_l2"], flush=True)
    with args.output.open("x") as f:
        json.dump(
            {"steps": STEPS, "lanes": args.max_decode_lanes, "rows": results},
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
