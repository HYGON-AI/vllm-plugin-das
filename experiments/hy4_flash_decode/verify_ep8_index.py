# SPDX-License-Identifier: Apache-2.0
"""Replay IndexPool query and key writes on one HCU with pinned Torch/Triton references."""

import argparse
import json
import statistics
from pathlib import Path


def compare(dev, rows, stride, planes):
    import torch
    from hcu_vllm_das.models.hy_v4_flash.ep8_index_plan import IndexPlan
    from hcu_vllm_das.models.hy_v4_flash.indexpool_ops import (
        fwht_quantize,
        rotate_indexer,
        write_pool,
    )

    gpu = torch.cuda
    params = {
        "rope_type": "default",
        "rope_theta": 10000000,
        "mrope_interleaved": True,
        "mrope_section": [12, 10, 10],
    }
    groups = (rows + 3 * (rows // 6)) // 4
    plan = IndexPlan(dev, rows, 10000000.0)
    x = torch.randn((rows, 16, 128), device=dev, dtype=torch.bfloat16)
    v = torch.randn((groups, 128), device=dev, dtype=torch.bfloat16)

    def positions(n):
        p = torch.randint(0, 262144, (3, n + 3), device=dev)[:, :n]
        return p if planes == 3 else p[0]

    p, pk = positions(rows), positions(groups)
    slots = torch.arange(groups, dtype=torch.int64, device=dev)
    owners = (slots % 8).int()
    group = slots * 3 + 59
    active = slots % 5 != 1
    table = torch.arange(16, device=dev, dtype=torch.int32).view(8, 2)
    # Keep guard bytes and unselected rows in the comparison.
    origin = torch.randint(0, 256, (16, stride), device=dev, dtype=torch.uint8)
    backing = [origin.clone(), origin.clone()]
    cache = [r[:, :8448].view(-1, 64, 132) for r in backing]

    def old():
        k, s = fwht_quantize(rotate_indexer(v, pk, 64, params))
        write_pool(cache[0], table, owners, group, active, k, s)
        return fwht_quantize(rotate_indexer(x, p, 64, params).reshape(-1, 128))

    def new():
        if not plan.write(v, pk, cache[1], table, owners, group, active):
            raise ValueError("IndexPool key fallback")
        if not (q := plan.score_query(x, p)):
            raise ValueError("IndexPool query fallback")
        return q

    def capture(fn):
        for _ in range(3):
            plan.rotary.clear()
            fn()
        plan.rotary.clear()
        g = gpu.CUDAGraph()
        with gpu.graph(g, stream=gpu.current_stream()):
            q, scale = fn()
        return g, q.view(torch.uint8), scale

    pairs = [capture(old), capture(new)]
    tests = []

    def replay(name):
        for i, (g, q, s) in enumerate(pairs):
            backing[i].copy_(origin)
            q.fill_(3 + i)
            s.fill_(-1 - i)
            g.replay()
        tests.append(
            {
                "case": name,
                "payload_bytes": int((pairs[0][1] != pairs[1][1]).sum()),
                "scales": int((pairs[0][2] != pairs[1][2]).sum()),
                "cache_bytes": int((backing[0] != backing[1]).sum()),
            }
        )

    replay("capture")
    elapsed = [[], []]
    for r in range(10):
        for i in [r % 2, 1 - r % 2]:
            a, b = [gpu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(24):
                pairs[i][0].replay()
            b.record()
            b.synchronize()
            if r > 1:
                elapsed[i].append(a.elapsed_time(b) * 1000 / 24)
    for i in range(5):
        p.random_(-3, 327680)
        pk.random_(-3, 327680)
        table.copy_(torch.randperm(16, device=dev, dtype=torch.int32).view(8, 2))
        x.normal_()
        v.normal_()
        active.copy_(slots % 3 != i % 3)
        group.copy_((slots * 3 + 59 + i) % 128)
        replay("mutation" + str(i))
    active.zero_()
    x.zero_()
    replay("padding")
    active.fill_(True)
    p.fill_(327679)
    pk.fill_(0)
    replay("boundary")
    return {
        "rows": rows,
        "stride": stride,
        "planes": planes,
        "tests": tests,
        "isolated_us": list(map(statistics.median, elapsed)),
        "match": all(not any(v for k, v in t.items() if k != "case") for t in tests),
    }


def run(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import (
        ep8_index_op,
        ep8_index_plan,
        indexpool_ops,
    )

    for mod in (ep8_index_op, ep8_index_plan, indexpool_ops):
        if (
            not Path(mod.__file__)
            .resolve()
            .is_relative_to(args.src.resolve(strict=True))
        ):
            raise ValueError("Unexpected import")
    gpu = torch.cuda
    if (
        gpu.device_count() != 1
        or gpu.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
    ):
        raise RuntimeError("one private gfx938 required")
    if args.out.exists():
        raise ValueError("new result required")
    torch.manual_seed(301234)
    reports = []
    with torch.inference_mode(), gpu.stream(gpu.Stream()):
        for n in args.rows:
            for stride, planes in [(8448, 1), (2015232, 3)]:
                report = compare(torch.device("cuda", 0), n, stride, planes)
                print(
                    "EP8_INDEX_CHECK",
                    n,
                    stride,
                    report["match"],
                    report["isolated_us"],
                    flush=True,
                )
                reports.append(report)
    gpu.synchronize()
    with args.out.open("x") as f:
        json.dump(reports, f, allow_nan=False)
    if not reports or not all(r["match"] for r in reports):
        raise RuntimeError("IndexPool differs from the reference")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument(
        "--rows",
        type=int,
        nargs="+",
        choices=range(6, 49, 6),
        default=list(range(6, 49, 6)),
    )
    run(p.parse_args())
