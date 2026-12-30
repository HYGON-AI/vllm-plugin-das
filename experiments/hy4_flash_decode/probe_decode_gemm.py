# SPDX-License-Identifier: Apache-2.0
"""Synthetic TP4 decode projections. Capture native kernel names before tuning."""

import argparse
import json
import os
from pathlib import Path


def shapes():
    return {
        "SWA_gate": ("int8", 4096, 3072),
        "SWA_out": ("int8", 3072, 4096),
        "DSA_gate": ("int8", 2048, 3072),
        "DSA_out": ("int8", 3072, 2048),
        "routed_up": ("bf16", 3072, 1536),
        "dense_down": ("int8", 3072, 3456),
    }


def run(out, rows):
    if os.getenv("HIP_GRAPH_ACCUMULATE_DISPATCH") != "0":
        raise ValueError("Export HIP_GRAPH_ACCUMULATE_DISPATCH=0 before running")
    import torch
    from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm as gemm

    if torch.cuda.device_count() != 1:
        raise ValueError("Select an isolated device")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        raise ValueError(props)
    out.mkdir()
    torch.manual_seed(20261230)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for label, (kind, n, k) in shapes().items():
            for m in rows:
                dtype = torch.int8 if kind == "int8" else torch.bfloat16
                x = torch.randint(-31, 32, (m, k), device="cuda", dtype=dtype)
                w = torch.randint(-31, 32, (n, k), device="cuda", dtype=dtype)
                xs = torch.full((m, 1), 1 / 64.0, device="cuda")
                ws = torch.full((n, 1), 1 / 128.0, device="cuda")

                def invoke(kind=kind, x=x, w=w, xs=xs, ws=ws, m=m, n=n, k=k):
                    if kind == "bf16":
                        return torch.nn.functional.linear(x, w)
                    ok, y = gemm(x, w, xs, ws, m, n, k, "NT", torch.bfloat16, None)
                    if ok is not True:
                        raise RuntimeError("Failed LightOp call")
                    return y.view(m, n)

                for _ in range(4):
                    expected = invoke()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    actual = invoke()
                g.replay()
                if not torch.equal(actual, expected):
                    raise ValueError("Graph mismatch")
                x.neg_()
                expected = invoke()
                g.replay()
                if (
                    not torch.equal(actual, expected)
                    or not torch.isfinite(actual).all()
                ):
                    raise ValueError("Changed input failed")
                stream.synchronize()
                path = out / f"{label}_{m}.json"
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as prof:
                    g.replay()
                    stream.synchronize()
                prof.export_chrome_trace(str(path))
                kernels = [
                    e["name"]
                    for e in json.loads(path.read_text())["traceEvents"]
                    if e.get("cat") == "kernel"
                ]
                if not kernels:
                    raise ValueError("Missing GPU event")
                print(
                    json.dumps(
                        {
                            "label": label,
                            "kind": kind,
                            "m": m,
                            "n": n,
                            "k": k,
                            "kernels": kernels,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--rows", type=int, nargs="+", choices=(4, 16, 32, 64), default=[32])
    args = p.parse_args()
    run(args.out, args.rows)
