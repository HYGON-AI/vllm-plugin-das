# SPDX-License-Identifier: Apache-2.0
"""Compare pinned eager IndexPool MRoPE with short decode graph replay."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope

from d_rope import rotate_short


def original(path):
    src = path.read_bytes()
    if (
        hashlib.sha256(src).hexdigest()
        != "83bee758d2f2fcbf1cb7e927fb341f81dd377d13ded67c9c1ad958f2da1b1b15"
    ):
        raise ValueError("Unrecognized IndexPool source")
    scope = {"torch": torch, "apply_interleaved_rope": apply_interleaved_rope}
    text = src.decode()
    exec(  # noqa: S102 - verified SHA-256 for pinned, local IndexPool source
        text[text.index("def rotate_indexer(") : text.index("def expand_groups(")],
        scope,
    )
    return scope["rotate_indexer"]


def check(ref, rows, h, theta):
    pos = torch.randint(0, 327680, (3, rows + 10), device="cuda")[:, :rows]
    x = torch.randn(
        (rows, 16, 128) if h == 16 else (rows, 128), device="cuda", dtype=torch.bfloat16
    )
    param = {
        "rope_theta": theta,
        "mrope_section": [12, 10, 10],
        "mrope_interleaved": True,
    }
    gs = []
    for fn in (lambda: ref(x, pos, 64, param), lambda: rotate_short(x, pos, 64, param)):
        for _ in range(3):
            fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = fn()
        gs.append((g, y))
    timings = [[], []]
    count = 0
    for r in range(20):
        x.normal_()
        pos.random_(-1, 1048576)
        pos[0, 0] = [0, 327680, 103521, 306688, -1][r % 5]
        for i in (r % 2, 1 - r % 2):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(30):
                gs[i][0].replay()
            b.record()
            b.synchronize()
            timings[i].append(a.elapsed_time(b) * 1000 / 30)
        count += int((gs[0][1].view(torch.int16) != gs[1][1].view(torch.int16)).sum())
    print(
        json.dumps(
            {
                "rows": rows,
                "heads": h,
                "theta": theta,
                "elements": 20 * x.numel(),
                "bit_diff": count,
                "median_us": list(map(statistics.median, timings)),
            }
        ),
        flush=True,
    )
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    ref = original(args.source)
    torch.manual_seed(45)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one idle device")
    torch.cuda.set_per_process_memory_fraction(0.04)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        errors = sum(
            check(ref, n, h, t)
            for t in (10000000.0, 10000.0)
            for n, h in [
                (32, 16),
                (14, 1),
                (4, 16),
                (1, 1),
                (64, 16),
                (28, 1),
                (128, 16),
                (64, 1),
            ]
        )
    if errors:
        raise RuntimeError(f"{errors} mismatches")
