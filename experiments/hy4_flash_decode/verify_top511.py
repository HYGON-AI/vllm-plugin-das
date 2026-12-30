# SPDX-License-Identifier: Apache-2.0
"""Compare fixed native candidate lists on gfx938, including duplicate IDs."""

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import torch

from stage_top511 import DIMS, REF, TAGS, WIDTHS, code


def modules(path):
    with tempfile.TemporaryDirectory() as temp:
        mods = []
        for i, source in enumerate(code(path)):
            src = Path(temp) / f"checkrank{i}.py"
            begin = source.rindex(
                "@triton.jit", 0, source.index("def _indexpool_top511_output(")
            )
            end = source.index("def _indexpool_supported_device", begin)
            src.write_text(
                "import triton\nimport triton.language as tl\n" + source[begin:end]
            )
            spec = importlib.util.spec_from_file_location(src.stem, src)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mods.append(mod._indexpool_top511_output)
        yield mods


def bench(mods, n, width, cpu):
    device = "cpu" if cpu else "cuda"
    x = torch.randn((n, width + 16), device=device, dtype=torch.float32)[:, :width]
    candidates = torch.empty(n, 512, device=device, dtype=torch.int32)
    lengths = torch.full((n,), width, device=device, dtype=torch.int32)
    results = {t: torch.empty((n, 511), device=device, dtype=torch.int32) for t in TAGS}
    rand = torch.randint(0, width, (n, 512), device=device, dtype=torch.int32)
    unique = torch.randperm(width, device=device)[:512].int()
    const = torch.arange(512, device=device, dtype=torch.int32)

    def run(tag):
        kernel, waves = (mods[0], 4) if tag == "base" else (mods[1], int(tag[1:]))
        kernel[(n,)](
            x, candidates, lengths, results[tag], width, x.stride(0), num_warps=waves
        )

    graphs = {}
    if not cpu:
        candidates.copy_(rand)
        for tag in TAGS:
            run(tag)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                for _ in range(16):
                    run(tag)
            graphs[tag] = graph

    def compare():
        if cpu:
            run("base")
            run("w1")
        else:
            for g in graphs.values():
                g.replay()
        for tag in ["w1"] if cpu else TAGS[1:]:
            if not torch.equal(results["base"], results[tag]):
                raise ValueError(("Different indices", n, width, tag))

    for i in range(10):
        lengths.fill_(width)
        candidates.copy_(unique)
        if i == 0:
            lengths.zero_()
        elif i == 1:
            candidates.copy_(const)
            lengths.fill_(511)
        elif i == 2:
            candidates.copy_(const)
            lengths.copy_(torch.arange(n, device=device) * 37 % 513)
            candidates[:, ::4] = -1
            candidates[:, 1::4] = width
        elif i == 3:
            candidates.copy_(rand)
        elif i == 4:
            x.fill_(1)
        elif i == 5:
            x.zero_()
            x[:, ::2] = -0.0
        elif i == 6:
            x.fill_(float("nan"))
        elif i == 7:
            candidates.fill_(13)
        elif i == 8:
            x[:, ::3] = float("-inf")
            x[:, 1::3] = float("inf")
        else:
            x.normal_()
            x[:, ::6] = -x[:, ::6].abs()
        compare()
    if cpu:
        print("CPU reference comparison", n, width, "OK", flush=True)
        return
    samples = {tag: [] for tag in TAGS}
    for rep in range(12):
        for j in range(len(TAGS)):
            tag = TAGS[(j + rep) % len(TAGS)]
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(16):
                graphs[tag].replay()
            b.record()
            b.synchronize()
            if rep >= 3:
                samples[tag].append(a.elapsed_time(b) * 1000 / 256)
    compare()
    print(
        json.dumps(
            {
                "top511": REF,
                "rows": n,
                "width": width,
                "byte_equal": True,
                "cases": 10,
                "us": samples,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(791)
    if args.cpu:
        import os

        if os.environ.get("TRITON_INTERPRET") != "1":
            raise ValueError("Require interpreter")
        for kernels in modules(args.source):
            bench(kernels, 4, 1536, True)
    else:
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise ValueError("Select one HCU")
        props = torch.cuda.get_device_properties(0)
        if (
            props.gcnArchName.split(":")[0] != "gfx938"
            or props.multi_processor_count != 64
        ):
            raise ValueError("Unexpected HCU")
        torch.cuda.set_per_process_memory_fraction(0.04)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            for kernels in modules(args.source):
                for w in WIDTHS:
                    for count in DIMS:
                        bench(kernels, count, w, False)
