# SPDX-License-Identifier: Apache-2.0
"""Audit the exact IndexPool FWHT at different HCU wave counts."""

import argparse
import hashlib
import importlib.util
import json
import statistics
import tempfile
from pathlib import Path

import torch

SHA = "d7c5ece4fbc58d25b3a4be4e5f5a35a7f70fe9c3aaa45273f0bfa1fc83505205"


def reference(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unknown quantization path")
    with tempfile.TemporaryDirectory() as path:
        f = Path(path) / "fwht_ref.py"
        f.write_text(
            source.read_text().replace(
                "from vllm.triton_utils import tl, triton",
                "import triton\nimport triton.language as tl",
            )
        )
        spec = importlib.util.spec_from_file_location("fwht_ref", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod


def bench(mod, n):
    x = torch.randn(n, 128, dtype=torch.bfloat16, device="cuda")

    def launch(waves):
        if waves == 4:
            return mod.fwht_quantize_triton(x)
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scales = torch.empty(n, device=x.device, dtype=torch.float32)
        mod._fwht_quantize[(n,)](
            x, q, scales, *x.stride(), num_warps=waves, enable_fp_fusion=False
        )
        return q, scales

    graphs = {}
    outputs = {}
    samples = {k: [] for k in (4, 1, 2)}
    for k in samples:
        launch(k)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(16):
                out = launch(k)
        graphs[k] = graph
        outputs[k] = out

    def compare():
        ref = launch(4)
        for k, pair in outputs.items():
            for i, (a, b) in enumerate(zip(ref, pair, strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(
                        f"Different bytes row count {n} wave count {k} slot {i}"
                    )

    for i in range(7):
        if i == 0:
            x.zero_()
        elif i == 1:
            x.fill_(-0.0)
        elif i == 2:
            x.normal_()
            x[0, 0] = float("nan")
            x[-1, 1] = float("inf")
        elif i == 3:
            x.zero_()
            x[:, 0] = 448.0
            x[:, 1] = 0.125
        else:
            x.normal_().mul_([0.001, 64, 1][i - 4])
        for g in graphs.values():
            g.replay()
        compare()
    for i in range(12):
        order = list(samples)
        for k in order[i % 3 :] + order[: i % 3]:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(16):
                graphs[k].replay()
            b.record()
            b.synchronize()
            if i >= 3:
                samples[k].append(a.elapsed_time(b) * 1000 / 256)
    compare()
    print(
        json.dumps(
            {
                "rows": n,
                "byte_equal": True,
                "cases": 7,
                "median_us": {k: statistics.median(t) for k, t in samples.items()},
                "samples_us": samples,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    args = p.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("Select one device")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        raise ValueError("Unexpected GPU")
    torch.manual_seed(935)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.04)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for mod in reference(args.source):
            for n in (
                1,
                4,
                7,
                12,
                14,
                20,
                28,
                36,
                64,
                128,
                192,
                256,
                384,
                512,
                768,
                1024,
                1536,
                2048,
            ):
                bench(mod, n)
