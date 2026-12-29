# SPDX-License-Identifier: Apache-2.0
"""Independent AITER MoE profiler coverage diagnostic. Not a performance run."""

import argparse
import json
import os
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import replay_moe


def summarize(events):
    names = Counter()
    spans = []
    for e in events:
        if (
            e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            and e.get("dur", 0) > 0
        ):
            names[e["name"]] += 1
            spans.append((e["ts"], e["ts"] + e["dur"]))
    end = float("-inf")
    busy = 0.0
    for a, b in sorted(spans):
        busy += max(0, b - max(a, end))
        end = max(b, end)
    return {"events": sum(names.values()), "busy_us": busy, "counts": dict(names)}


def main(out, index, external):
    import torch

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.mem_get_info()[0] < 8 * 2**30
        or os.getenv("WHICH_TO_TEST")
    ):
        raise ValueError(
            "Expected an isolated card with at least 8 GiB free and no forced mode"
        )
    props = torch.cuda.get_device_properties(0)
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != ("gfx938", 64):
        raise ValueError(props)
    torch.cuda.set_per_process_memory_fraction(0.05)
    out.mkdir()
    orig = replay_moe.capture
    calls = 0

    def probe(torch, fn, buf, other, ref, expected):
        nonlocal calls
        g, y, info = orig(torch, fn, buf, other, ref, expected)
        calls += 1
        if calls != index + 1:
            return g, y, info
        # Keep the activation, weight and route buffers fixed for both paths.
        data = {"rows": len(buf[0]), "pair": replay_moe.PAIRS[index]}
        for key, invoke in (("eager", fn), ("graph", g.replay)):
            for _ in range(5):
                invoke()
            torch.cuda.synchronize()
            path = out / (key + ".json")
            with (
                nullcontext()
                if external
                else torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as prof
            ):
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    invoke()
                stop.record()
                stop.synchronize()
            item = {}
            if not external:
                prof.export_chrome_trace(str(path))
                item = summarize(json.loads(path.read_text())["traceEvents"])
            item["event_window_us"] = 1000 * start.elapsed_time(stop)
            item["replays"] = 10
            data[key] = item
        (out / "coverage.json").write_text(json.dumps(data, indent=2))
        return g, y, info

    replay_moe.capture = probe
    try:
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            replay_moe.bench(torch, out, [32])
    finally:
        replay_moe.capture = orig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--index", type=int, choices=range(len(replay_moe.PAIRS)), default=0
    )
    parser.add_argument(
        "--external",
        action="store_true",
        help="Collect event windows without activating the Torch profiler",
    )
    a = parser.parse_args()
    main(a.out, a.index, a.external)
