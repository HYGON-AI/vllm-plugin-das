# SPDX-License-Identifier: Apache-2.0
"""Separate graph events for the two Marlin calls on synthetic 32-row input."""

import itertools
import json
import statistics
import sys
from pathlib import Path

import probe_moe_trace
import replay_moe


def run(out):
    import aiter.fused_moe_c as native

    orig = replay_moe.capture
    count = 0

    def capture(torch, fn, buf, other, ref, expected):
        nonlocal count
        result = orig(torch, fn, buf, other, ref, expected)
        count += 1
        if count != 2:
            return result
        saved = native.invoke_fused_moe_kernel_marlin
        events = []

        def mark():
            event = torch.cuda.Event(enable_timing=True, external=True)
            event.record()
            events.append(event)

        def wrapper(*args, **kwargs):
            mark()
            value = saved(*args, **kwargs)
            mark()
            return value

        graph = torch.cuda.CUDAGraph()
        native.invoke_fused_moe_kernel_marlin = wrapper
        try:
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                mark()
                sample = fn()
                mark()
        finally:
            native.invoke_fused_moe_kernel_marlin = saved
        if len(events) != 6:
            raise ValueError(("Expected two staged calls", len(events)))
        rows = []
        for _ in range(34):
            graph.replay()
            torch.cuda.synchronize()
            elapsed = [1000 * a.elapsed_time(b) for a, b in itertools.pairwise(events)]
            if not all(0 < t < 5000 for t in elapsed):
                raise RuntimeError(elapsed)
            rows.append(elapsed)
        ref.checked(sample, expected)
        if not torch.equal(sample, result[1]):
            raise RuntimeError("Changed output")
        d = {
            "rows": 32,
            "pair": replay_moe.PAIRS[1],
            "times_us": rows,
            "median_us": dict(
                zip(
                    ["before", "up", "between", "down", "after"],
                    [statistics.median(ts) for ts in zip(*rows[4:])],
                    strict=True,
                )
            ),
            "total_us": statistics.median(sum(row) for row in rows[4:]),
        }
        (out / "events.json").write_text(json.dumps(d, indent=2))
        return result

    replay_moe.capture = capture
    try:
        probe_moe_trace.main(out, 1, True)
    finally:
        replay_moe.capture = orig


if __name__ == "__main__":
    run(Path(sys.argv[1]))
