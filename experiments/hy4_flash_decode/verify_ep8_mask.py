# SPDX-License-Identifier: Apache-2.0
"""Require bitwise agreement of the 16 logical expert IDs and route weights."""

import argparse
import json
import statistics
from pathlib import Path


def compare(n, long_ids):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import fused_routing as gate

    gpu = torch.cuda
    x = torch.randn(n, 512, device="cuda:0", dtype=torch.float32)
    bias = torch.randn_like(x[0]) * 0.05
    mask = torch.zeros(n, dtype=torch.bool, device=x.device)

    def baseline():
        w, i = gate._native_ll_route(x, bias, 1.0, long_ids)
        return w.masked_fill(mask[:, None], 0.0), i.masked_fill(mask[:, None], -1)

    def variant():
        return torch.ops.vllm.hcu_hyv4_flash_ep8_masked(x, bias, 1.0, long_ids, mask)

    def capture(f):
        for _ in range(5):
            f()
        g = gpu.CUDAGraph()
        with gpu.graph(g, stream=gpu.current_stream()):
            w, i = f()
        return g, w, i

    ops = [capture(f) for f in (baseline, variant)]
    diffs = []

    def replay():
        for g, _, _ in ops:
            g.replay()
        _, w, i = ops[0]
        _, v, j = ops[1]
        diffs.append(
            (
                int((w.view(torch.int32) != v.view(torch.int32)).sum()),
                int((i != j).sum()),
                int((mask[:, None] & ((v != 0) | (j != -1))).sum()),
            )
        )

    replay()
    timings = [[], []]
    for it in range(12):
        for which in (it % 2, 1 - it % 2):
            start, end = [gpu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(128):
                ops[which][0].replay()
            end.record()
            end.synchronize()
            if it > 1:
                timings[which].append(start.elapsed_time(end) * 1000 / 128)
    for std in [0.0, 1.0, 0.000001, 5.0, 24.0]:
        x.normal_(std=std)
        bias.zero_()
        mask.copy_(torch.arange(n, device=x.device) % 3 == 0)
        replay()
        x[mask] = float("nan")
        replay()
    x.zero_()
    mask.fill_(True)
    replay()
    mask.zero_()
    replay()
    if not torch.equal(ops[1][2], torch.arange(16, device=x.device).expand(n, -1)):
        raise RuntimeError("tie priority changed")
    return {
        "rows": n,
        "long_ids": long_ids,
        "delta": diffs,
        "match": all(not any(d) for d in diffs),
        "us": list(map(statistics.median, timings)),
    }


def verify(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import fused_routing, sigmoid_gate

    if not all(
        Path(m.__file__).resolve().is_relative_to(args.src.resolve(strict=True))
        for m in (fused_routing, sigmoid_gate)
    ):
        raise RuntimeError("Unexpected route import")
    gpu = torch.cuda
    if (
        gpu.device_count() != 1
        or gpu.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
    ):
        raise RuntimeError("one private gfx938 required")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(301212)
    with torch.inference_mode(), gpu.stream(gpu.Stream()):
        results = []
        for n in range(6, 49, 6):
            for flag in [True, False]:
                r = compare(n, flag)
                results.append(r)
                print("EP8_ROUTER_CHECK", n, flag, r["match"], r["us"], flush=True)
    gpu.synchronize()
    with args.out.open("x") as f:
        json.dump(results, f, allow_nan=False)
    if not all(r["match"] for r in results):
        raise RuntimeError("EP8 padding mask changed route results")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args())
