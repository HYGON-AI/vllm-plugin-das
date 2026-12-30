# SPDX-License-Identifier: Apache-2.0
"""Synthetic TP4 decode projections. Capture native kernel names before tuning."""

import argparse
import json
import os
from pathlib import Path


def shapes():
    return {
        "lm_head": ("bf16_f32", 30208, 3072),
        "router_fp32": ("fp32", 512, 3072),
        "SWA_gate": ("int8", 4096, 3072),
        "SWA_out": ("int8", 3072, 4096),
        "DSA_gate": ("int8", 2048, 3072),
        "DSA_out": ("int8", 3072, 2048),
        "routed_up": ("bf16", 3072, 1536),
        "dense_down": ("int8", 3072, 3456),
    }


def validate_trace(events):
    ids = [
        e["args"]["correlation"]
        for e in events
        if e.get("name") == "hipGraphLaunch" and e.get("ph") == "X"
    ]
    if len(set(ids)) != 16 or len(ids) != 16:
        raise ValueError("Incomplete graph launch sample")
    groups = {i: [] for i in ids}
    for e in events:
        if e.get("cat") == "kernel":
            groups[e["args"]["correlation"]].append(e["name"])
    first = groups[ids[0]]
    if not first or any(seq != first for seq in groups.values()):
        raise ValueError("Incomplete graph sample")
    return first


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
            # A C8 DFly3 cycle has 32 verification rows and 8 per draft slot.
            sizes = (
                sorted(set(rows) | {8}) if label == "lm_head" and 32 in rows else rows
            )
            for m in sizes:
                dtype = {
                    "int8": torch.int8,
                    "bf16": torch.bfloat16,
                    "bf16_f32": torch.bfloat16,
                    "fp32": torch.float32,
                }[kind]
                x = torch.randint(-31, 32, (m, k), device="cuda", dtype=dtype)
                w = torch.randint(-31, 32, (n, k), device="cuda", dtype=dtype)
                xs = torch.full((m, 1), 1 / 64.0, device="cuda")
                ws = torch.full((n, 1), 1 / 128.0, device="cuda")

                def invoke(kind=kind, x=x, w=w, xs=xs, ws=ws, m=m, n=n, k=k):
                    if kind == "bf16_f32":
                        return torch.mm(x, w.t(), out_dtype=torch.float32)
                    if kind != "int8":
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
                # Preserve every incomplete trace. Require a full 16/16 sample
                # from one profile, without combining separate captures.
                for attempt in range(3):
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as prof:
                        begin = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        begin.record()
                        for _ in range(16):
                            g.replay()
                        end.record()
                        end.synchronize()
                    prof.export_chrome_trace(str(path))
                    events = json.loads(path.read_text())["traceEvents"]
                    try:
                        kernels = validate_trace(events)
                    except ValueError:
                        path.rename(path.with_suffix(f".incomplete{attempt}.json"))
                        if attempt == 2:
                            raise
                        torch.cuda.synchronize()
                    else:
                        break
                print(
                    json.dumps(
                        {
                            "label": label,
                            "kind": kind,
                            "m": m,
                            "n": n,
                            "k": k,
                            "replays": 16,
                            "kernels": sorted(set(kernels)),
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
