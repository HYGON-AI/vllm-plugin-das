# SPDX-License-Identifier: Apache-2.0
"""Time full H16 score-to-token chains vs the current TP4 scorer on one HCU."""

import argparse
import json
import statistics
from pathlib import Path


def issue(m, n, cache, table, device, tag):
    import torch
    from hcu_vllm_das.models.hy_v4_flash._tp_index import try_score
    from hcu_vllm_das.models.hy_v4_flash.indexpool_ops import (
        expand_groups,
        select_groups,
    )
    from hcu_vllm_das.models.hy_v4_flash.runtime import get_paged_mqa_provider
    from torch.nn import functional as F

    T = torch.cuda
    schedule, paged = get_paged_mqa_provider()
    if paged.__name__ != "aiter_paged_mqa_logits":
        raise ValueError("Need the AITER paged scorer")

    def normal():
        return (
            (torch.randn(m, 16, 128, device=device) * 50)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )

    q = normal()
    w = torch.randn(m, 16, dtype=torch.float32, device=device)
    owner = torch.arange(m, device=device) // 6
    logical = torch.arange(m, device=device) % 6 + tag - 128
    upper = (logical // 4).int()
    live = torch.ones((m,), dtype=torch.bool, device=device)
    oracle = torch.empty((m, 2048), dtype=torch.int32, device=device)
    candidate = torch.empty_like(oracle)

    def reference():
        qq = F.pad(q.view(torch.uint8), (0, 0, 0, 16)).view(torch.float8_e4m3fn)[
            :, None
        ]
        weights = F.pad(w, (0, 16))
        lengths = upper.clamp_min(1).int()[:, None].contiguous()
        page_table = table[owner]
        plan = schedule(lengths, 64, 64, indices=None)
        logits = paged(
            (qq, None),
            cache.unsqueeze(2),
            weights,
            lengths,
            page_table,
            plan,
            max_model_len=n,
            indices=None,
        )
        groups = select_groups(logits, upper, 511)
        oracle.copy_(expand_groups(groups, logical, 4, active=live))

    def fused():
        if not try_score(q, cache, w, upper, table, owner, n, logical, live, candidate):
            raise RuntimeError("Unexpected fallback")

    def capture(fn):
        for _ in range(3):
            fn()
        stream = T.current_stream()
        graph = T.CUDAGraph()
        with T.graph(graph, stream=stream):
            fn()
        return graph

    a = capture(reference)
    b = capture(fused)
    checks = []

    def compare(case):
        a.replay()
        b.replay()
        differences = oracle != candidate
        checks.append(
            {
                "case": case,
                "rows": int(differences.any(1).sum()),
                "tokens": int(differences.sum()),
            }
        )

    compare("uniform")

    def time_us(graph):
        start, end = [T.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(16):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / 16

    times = [[], []]
    for rep in range(11):
        for j in [(rep % 2), 1 - (rep % 2)]:
            us = time_us([a, b][j])
            if rep > 1:
                times[j].append(us)
    for i in range(3):
        q.copy_(normal())
        w.normal_()
        table.random_(0, cache.shape[0])
        owner.copy_(torch.randint(m // 6, (m,), device=device))
        logical.random_(0, n * 4)
        upper.copy_(logical // 4)
        live.copy_(torch.arange(m, device=device) % 4 != 0)
        compare(f"ragged{i}")
    q.zero_()
    logical.copy_(
        torch.tensor([0, 3, 7, 2047, 2052, tag], device=device).repeat(m // 6)
    )
    upper.copy_(logical // 4)
    live.fill_(True)
    compare("ties")
    old, new = map(statistics.median, times)
    return {
        "m": m,
        "n": n,
        "length": tag,
        "stride": cache.stride(0),
        "before_us": old,
        "after_us": new,
        "samples_us": times,
        "checks": checks,
        "match": not any(c["tokens"] for c in checks),
    }


def run(args):
    import torch

    T = torch.cuda
    if (
        T.device_count() != 1
        or T.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
    ):
        raise RuntimeError("One private gfx938 required")
    dev = "cuda:0"
    stream = T.Stream()
    torch.manual_seed(97103)
    fp = torch.float8_e4m3fn
    reports = []
    with torch.inference_mode(), T.stream(stream):
        raw = torch.empty((1536, args.stride), dtype=torch.uint8, device=dev)
        cache = raw[:, :8448].view(-1, 64, 132)
        raw[:, :8192].view(fp).copy_(
            (torch.randn((1536, 8192), device=dev) * 12).clamp(-448, 448).to(fp)
        )
        raw[:, 8192:8448].view(torch.float32).uniform_(0.0001, 0.01)
        for width, context in [(65536, 103680), (81920, 306688)]:
            for rows in args.rows:
                if rows * width > 134217728 or rows % 6:
                    continue
                table = torch.randint(
                    0, 1536, (rows // 6, width // 64), device=dev, dtype=torch.int32
                )
                result = issue(rows, width, cache, table, dev, context)
                reports.append(result)
                print(
                    "TP_INDEX_CHECK",
                    rows,
                    width,
                    round(result["before_us"], 1),
                    round(result["after_us"], 1),
                    result["match"],
                    flush=True,
                )
    T.synchronize()
    with args.result.open("x") as f:
        json.dump(reports, f, allow_nan=False)
    if not reports or not all(r["match"] for r in reports):
        raise ValueError("H16 differs from TP4 fallback, inspect before rollout")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument(
        "--rows",
        type=int,
        nargs="+",
        choices=range(6, 385, 6),
        default=[6, 12, 24, 48, 96, 192],
    )
    p.add_argument(
        "--stride", type=int, choices=[8448, 41984, 2015232], default=2015232
    )
    run(p.parse_args())
