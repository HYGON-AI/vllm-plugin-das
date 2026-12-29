# SPDX-License-Identifier: Apache-2.0
"""Test route preparation and the GPU-side bounds predicate independently."""

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import tempfile
from pathlib import Path

import torch

from d_routes import checked, launch, supported

SHA = "ebee1333ed319d2b936c46458ea940723df7f3333123ae77e07d56734d733f1a"


def reference(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("Wrong reference")
    with tempfile.TemporaryDirectory() as path:
        f = Path(path) / "stock.py"
        f.write_text(
            source.read_text().replace(
                "from vllm.triton_utils import tl, triton",
                "import triton\nimport triton.language as tl",
            )
        )
        spec = importlib.util.spec_from_file_location("stock", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def run(x, w, ids):
            torch._assert_async(
                torch.all((ids >= -1) & (ids < 512)),
                "AITER W4A8 expert ID out of range",
            )
            return mod.prepare_native_w4a8_routes(x, w, ids)

        yield run


def probe(ref, n, device):
    x = torch.randn(n, 1536, dtype=torch.bfloat16, device=device)
    w = torch.randn(n, 16, device=device)
    ids = torch.empty((n, 16), dtype=torch.int32, device=device)
    if (
        not supported(x, w, ids, 512)
        or supported(x, w, ids.long(), 512)
        or supported(x, w, ids, 128)
    ):
        raise ValueError("Route admission")

    def reset(i):
        x.normal_()
        w.normal_()
        ids.copy_(torch.rand(n, 512, device=device).topk(16, dim=1).indices)
        ids[0, :2] = torch.tensor([0, 511], device=device, dtype=torch.int32)
        if i == 1:
            ids[:, 2::3] = -1
            w[:, 2::3] = float("nan")
            ids[::3] = -1
            x[::3] = float("nan")
        if i == 2:
            ids.fill_(-1)
            w.fill_(float("nan"))
            x.fill_(float("nan"))
        if i == 3:
            w.zero_()
        if i == 4:
            ids.copy_(torch.arange(16, device=device)[None])
            ids[:, ::2] = -1

    def compare(a, b):
        for left, right in zip(a, b, strict=True):
            if not torch.equal(left.view(torch.uint8), right.view(torch.uint8)):
                raise ValueError(f"Mismatched route output at {n}")

    reset(0)
    calls = (ref, checked)
    compare(*(f(x, w, ids) for f in calls))
    graphs = []
    outputs = []
    if x.is_cuda:
        for f in calls:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(16):
                    out = f(x, w, ids)
            graphs.append(g)
            outputs.append(out)
    for i in (1, 2, 3, 4, 0):
        reset(i)
        if graphs:
            for g in graphs:
                g.replay()
            compare(*outputs)
            compare(ref(x, w, ids), outputs[1])
        else:
            compare(*(f(x, w, ids) for f in calls))
    for invalid in (-2, 512, 2147483647):
        ids[-1, -1] = invalid
        if launch(x, w, ids)[1].item():
            raise ValueError("Invalid ID allowed")
    reset(0)
    result = {"rows": n, "byte_equal": True, "rejected_invalid": 3}
    if graphs:
        samples = [[], []]
        for i in range(11):
            for j in (i % 2, 1 - i % 2):
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(16):
                    graphs[j].replay()
                b.record()
                b.synchronize()
                if i >= 2:
                    samples[j].append(a.elapsed_time(b) * 1000 / 256)
        compare(*outputs)
        result.update(
            median_us=list(map(statistics.median, samples)), samples_us=samples
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    torch.manual_seed(230)
    torch.set_num_threads(1)
    if a.cpu:
        if os.getenv("TRITON_INTERPRET") != "1":
            raise ValueError("Need interpreter")
        stream = torch.inference_mode()
    else:
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise ValueError("Select one HCU")
        torch.cuda.set_per_process_memory_fraction(0.04)
        stream = torch.cuda.stream(torch.cuda.Stream())
    with torch.inference_mode(), stream:
        for ref in reference(a.source):
            for n in (1, 4, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128):
                probe(ref, n, "cpu" if a.cpu else "cuda")
