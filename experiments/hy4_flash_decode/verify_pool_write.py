# SPDX-License-Identifier: Apache-2.0
"""Compare complete raw IndexPool allocations with the pinned scatter path."""

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import tempfile
from pathlib import Path

import torch

from d_pool_write import launch, supported
from stage_pool_write import PINS


def reference(path):
    src = path.read_bytes()
    if hashlib.sha256(src).hexdigest() != PINS["indexpool_ops.py"]:
        raise ValueError("Expected TP4 rotation source")
    txt = src.decode()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "ref_write.py"
        f.write_text(
            "import torch, triton\nimport triton.language as tl\nINDEX_DIM = 128\n"
            + txt[txt.index("@triton.jit\ndef _scatter_rows(") :]
        )
        spec = importlib.util.spec_from_file_location("ref_write", f)
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        yield model.write_pool


def check(ref, n, gap, device):
    stride = 64 * 132 + gap
    # Distinct logical groups, nonzero slice, permuted physical pages.
    table = torch.arange(16, 0, -1, dtype=torch.int32, device=device).reshape(4, 4)
    table = torch.nn.functional.pad(table, (0, 3))[:, :4]
    pages = torch.randint(256, (18, stride), dtype=torch.uint8, device=device)
    backing = [pages.clone(), pages.clone()]
    data = [b[1:-1, : 64 * 132].view(16, 64, 132) for b in backing]
    table.sub_(1)
    idx = torch.arange(n, device=device)
    owners = (idx % 4).int()
    groups = ((idx // 4) * 17 + 63) % 256
    live = idx % 3 != 1
    quant = torch.randint(256, (n, 128), device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    scales = torch.randn(n, device=device)
    args = (table, owners, groups, live, quant, scales)
    if not supported(data[1], *args) or supported(
        data[1], table, owners, groups, live, quant, scales.half()
    ):
        raise ValueError("IndexPool layout guard")
    calls = (ref, launch)
    for j, fn in enumerate(calls):
        fn(data[j], *args)

    def compare():
        if not torch.equal(*backing):
            raise RuntimeError(f"{n=} {gap=} storage differs")

    compare()
    graphs = []
    if device == "cuda":
        for j, fn in enumerate(calls):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(16):
                    fn(data[j], *args)
            graphs.append(g)
    for r in range(4):
        live.copy_((idx + r) % 3 != 0 if r != 3 else idx < 0)
        groups.copy_((groups + 61) % 256)
        owners.copy_((owners + 1) % 4)
        table.copy_(torch.roll(table, 1, 1))
        quant.view(torch.uint8).random_(0, 256)
        scales.normal_()
        for j, fn in enumerate(calls):
            backing[j].fill_(15 + r)
            if graphs:
                graphs[j].replay()
            else:
                fn(data[j], *args)
        compare()
    result = {"slots": n, "gap": gap, "bytes_checked": 5 * pages.numel()}
    if graphs:
        live.copy_(idx % 3 != 1)
        samples = [[], []]
        for r in range(11):
            for j in [r % 2, 1 - r % 2]:
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(16):
                    graphs[j].replay()
                b.record()
                b.synchronize()
                if r >= 2:
                    samples[j].append(a.elapsed_time(b) * 1000 / 256)
        compare()
        result.update(
            median_us=list(map(statistics.median, samples)), samples_us=samples
        )
    print(json.dumps(result), flush=True)


def main(args):
    torch.manual_seed(314)
    torch.set_num_threads(1)
    if args.cpu:
        if os.getenv("TRITON_INTERPRET") != "1":
            raise RuntimeError("CPU requires TRITON_INTERPRET=1")
        stream = torch.inference_mode()
    else:
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise RuntimeError("Select one dedicated HCU")
        torch.cuda.set_per_process_memory_fraction(0.04)
        stream = torch.cuda.stream(torch.cuda.Stream())
    with torch.inference_mode(), stream:
        for ref in reference(args.source):
            for n in (1, 4, 7, 12, 14, 20, 28, 36, 64):
                for gap in [0, 512, 2015232 - 8448]:
                    check(ref, n, gap, "cpu" if args.cpu else "cuda")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
