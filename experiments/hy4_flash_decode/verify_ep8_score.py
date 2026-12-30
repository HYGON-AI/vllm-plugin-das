# SPDX-License-Identifier: Apache-2.0
"""Compare 256K score widths inside two independent HIP graphs on a private gfx938."""

import argparse
import json
import statistics
from pathlib import Path


def check(rows, cache, steps):
    import torch
    from hcu_vllm_das.models.hy_v4_flash._h16_finish import choose
    from hcu_vllm_das.models.hy_v4_flash._h16_scores import score

    dev = cache.device
    gpu = torch.cuda
    index = torch.arange(rows, device=dev)
    owners = index // 6
    logical = 103679 + index % 6
    ends = (logical // 4).int()
    live = torch.ones_like(ends, dtype=torch.bool)
    table = torch.randint(cache.shape[0], (8, 1024), dtype=torch.int32, device=dev)

    def sample():
        return (
            (torch.randn((rows, 16, 128), device=dev) * 16)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )

    q = sample()
    w = torch.randn((rows, 16), device=dev, dtype=torch.float32)

    def capture(n):
        out = torch.empty((rows, 2048), dtype=torch.int32, device=dev)

        def run():
            logits = score(q, cache, w, ends, table, owners, n, 3)
            choose(logits, ends, logical, live, out)

        for _ in range(4):
            run()
        graph = gpu.CUDAGraph()
        with gpu.graph(graph, stream=gpu.current_stream()):
            run()
        return graph, out

    graphs = [capture(65536), capture(32768)]
    cases = []

    def compare(case):
        for j, (graph, out) in enumerate(graphs):
            out.fill_(-7 - j)
            graph.replay()
        ref, actual = graphs[0][1], graphs[1][1]
        mismatch = ref != actual
        invalid = (
            (actual < -1)
            | (actual > logical[:, None])
            | ((~live[:, None]) & (actual != -1))
        )
        missing = live & ~(actual == logical[:, None]).any(1)
        cases.append(
            {
                "case": case,
                "diff_rows": int(mismatch.any(1).sum()),
                "diff_tokens": int(mismatch.sum()),
                "invalid": int(invalid.sum()),
                "missing": int(missing.sum()),
            }
        )

    compare("steady")
    times = [[], []]
    for rep in range(12):
        for j in (rep % 2, 1 - rep % 2):
            a, b = [gpu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(steps):
                graphs[j][0].replay()
            b.record()
            b.synchronize()
            if rep > 1:
                times[j].append(a.elapsed_time(b) * 1000 / steps)
    for i in range(6):
        q.copy_(sample())
        w.normal_()
        table.random_(0, cache.shape[0])
        base = torch.randint(131066, (8,), device=dev)
        logical.copy_(base[owners] + index % 6)
        live.copy_(index % 4 != i % 4)
        ends.copy_(logical // 4)
        compare("ragged" + str(i))
    live.fill_(True)
    logical.copy_(131066 + index % 6)
    ends.copy_(logical // 4)
    compare("boundary")
    q.zero_()
    compare("all_ties")
    logical.copy_(
        torch.tensor([0, 3, 7, 2047, 2052, 104527], device=dev).repeat(rows // 6)
    )
    ends.copy_(logical // 4)
    compare("short_ties")
    live.zero_()
    ends.zero_()
    compare("inactive")
    return {
        "rows": rows,
        "stride": cache.stride(0),
        "cases": cases,
        "median_us": list(map(statistics.median, times)),
        "samples_us": times,
        "match": all(
            not any(c[k] for k in ("diff_rows", "diff_tokens", "invalid", "missing"))
            for c in cases
        ),
    }


def main(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import _h16_finish, _h16_scores

    for mod in [_h16_scores, _h16_finish]:
        if (
            not Path(mod.__file__)
            .resolve()
            .is_relative_to(args.src.resolve(strict=True))
        ):
            raise RuntimeError("Wrong plugin import")
    gpu = torch.cuda
    if (
        gpu.device_count() != 1
        or gpu.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
    ):
        raise ValueError("one private gfx938 required")
    if args.result.exists() or args.steps < 1:
        raise ValueError("Require fresh result and positive loop count")
    dev = "cuda:0"
    torch.manual_seed(301203)
    results = []
    with torch.inference_mode(), gpu.stream(gpu.Stream()):
        raw = torch.empty((1152, args.stride), device=dev, dtype=torch.uint8)
        cache = raw[:, :8448].view(-1, 64, 132)
        raw[:, :8192].view(torch.float8_e4m3fn).copy_(
            (torch.randn(1152, 8192, device=dev) * 12)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        raw[:, 8192:8448].view(torch.float32).uniform_(0.0001, 0.01)
        for rows in args.rows:
            result = check(rows, cache, args.steps)
            results.append(result)
            print(
                "EP8_SCORE_CHECK",
                rows,
                result["match"],
                result["median_us"],
                flush=True,
            )
    gpu.synchronize()
    with args.result.open("x") as f:
        json.dump(results, f, allow_nan=False)
    if not results or not all(r["match"] for r in results):
        raise RuntimeError("H16 score width mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument(
        "--rows",
        type=int,
        nargs="+",
        choices=range(6, 49, 6),
        default=list(range(6, 49, 6)),
    )
    p.add_argument(
        "--stride", type=int, choices=[8448, 41984, 2015232], default=2015232
    )
    main(p.parse_args())
