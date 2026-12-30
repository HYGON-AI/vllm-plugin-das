# SPDX-License-Identifier: Apache-2.0
"""Compare post-activation rows with the original Inductor + Core INT8 path."""

import argparse
import json
import statistics
from pathlib import Path

from ep8_act_config import selection
from ep8_tail_checks import ROWS


def recommend(records):
    result = []
    cases = {(r["rows"], r["width"]) for r in records}
    if len(cases) != len(records) or cases != {
        (r, w) for r in ROWS for w in (1536, 8192, 16384)
    }:
        raise ValueError("Incomplete or duplicate row/width coverage")
    for w in (1536, 8192, 16384):
        subset = [r for r in records if r["width"] == w]
        compatible = set.intersection(
            *({k for k, a in r["trials"].items() if a["match"]} for r in subset)
        )
        valid = []
        for spec in compatible:
            if set(selection(spec)) != {w}:
                raise ValueError("Mismatched activation plan")
            preferred = [
                r["trials"][spec]["us"] / r["baseline_us"]
                for r in subset
                if r["rows"] in (12, 24, 36, 48)
            ]
            if statistics.median(preferred) < 0.95 and max(preferred) < 1.04:
                valid.append((sum(preferred), spec))
        if valid:
            result.append(min(valid)[1])
    return ",".join(result)


def verify(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import ep8_act_runtime as trial
    from vllm import _custom_ops as ops

    gpu = torch.cuda
    if not (
        Path(trial.__file__).resolve().is_relative_to(args.src.resolve(strict=True))
        and gpu.device_count() == 1
        and gpu.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    ):
        raise ValueError("One private gfx938 and correct plugin source required")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(826)

    def original(x, g):
        if g is None:
            a, b = x.chunk(2, -1)
            return torch.nn.functional.silu(a) * b
        return x * torch.sigmoid(g)

    activate = torch.compile(
        original, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
    )

    def compare(w, m):
        shared = w == 1536
        x = torch.randn(
            (m, w * 2 if shared else w), device="cuda", dtype=torch.bfloat16
        )
        g = None if shared else torch.randn_like(x)

        def baseline():
            # Enforce a real BF16 materialization at the custom op boundary.
            q, s, z = ops.scaled_int8_quant(activate(x, g), None, None, symmetric=True)
            if z is not None:
                raise AssertionError("Unexpected zero point")
            return q, s

        def capture(func):
            for _ in range(4):
                func()
            graph = gpu.CUDAGraph()
            with gpu.graph(graph, stream=gpu.current_stream()):
                q, s = func()
            return graph, q, s

        graphs = {"base": capture(baseline)}
        for precise in (True, False):
            for waves in (4, 8) if w == 16384 else (2, 4, 8):
                tag = f"{w}{'p' if precise else 'f'}{waves}"

                def fused(p=precise, b=waves):
                    return trial.activated(x, g, p, b)

                graphs[tag] = capture(fused)
        time = {key: [] for key in graphs}
        errors = {key: [] for key in graphs if key != "base"}
        keys = list(graphs)
        for i in range(12):
            for key in keys:
                graph = graphs[key][0]
                start, end = [gpu.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(128):
                    graph.replay()
                end.record()
                end.synchronize()
                if i > 1:
                    time[key].append(start.elapsed_time(end) * 1000 / 128)
            keys = keys[1:] + keys[:1]
        for j in range(16):
            std = (1.0, 0.0, 1e-6, 20.0)[j % 4] if j < 4 else 1.0
            x.normal_(std=std)
            if g is not None:
                g.normal_(std=std)
            if j == 4:
                x.zero_()
                x[:, 0] = 1
                x[:, 1] = 0.5
                x[:, 2] = -0.5
                if shared:
                    x[:, :w].fill_(1.0)
                    x[:, w : w + 3].copy_(
                        torch.tensor([1.0, 0.5, -0.5], device=x.device, dtype=x.dtype)
                    )
                else:
                    g.zero_()
            if j >= 5:
                x[::4] = 0
            for graph, _, _ in graphs.values():
                graph.replay()
            _, ref, scale = graphs["base"]
            if not torch.isfinite(scale).all():
                raise ValueError("Invalid baseline scales")
            for key, diffs in errors.items():
                _, q, s = graphs[key]
                if (
                    q.shape != ref.shape
                    or s.shape != scale.shape
                    or q.dtype != ref.dtype
                    or s.dtype != scale.dtype
                ):
                    raise ValueError("Mismatched shape or dtype")
                diffs.append(
                    (
                        int((q != ref).sum()),
                        int((s.view(torch.int32) != scale.view(torch.int32)).sum()),
                    )
                )
        elapsed = {k: statistics.median(seq) for k, seq in time.items()}
        return {
            "width": w,
            "rows": m,
            "baseline_us": elapsed["base"],
            "trials": {
                k: {
                    "us": elapsed[k],
                    "match": all(not any(row) for row in e),
                    "deltas": e,
                }
                for k, e in errors.items()
            },
        }

    records = []
    with torch.inference_mode(), gpu.stream(gpu.Stream()):
        for w in (1536, 8192, 16384):
            for m in ROWS:
                r = compare(w, m)
                records.append(r)
                print(
                    "EP8_ACT_CHECK",
                    w,
                    m,
                    round(r["baseline_us"], 2),
                    {
                        k: round(a["us"], 2)
                        for k, a in r["trials"].items()
                        if a["match"]
                    },
                    flush=True,
                )
    gpu.synchronize()
    choices = recommend(records)
    with args.out.open("x") as f:
        json.dump({"records": records, "recommended": choices}, f, allow_nan=False)
    print("EP8_ACT_RECOMMEND", choices or "none", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args())
