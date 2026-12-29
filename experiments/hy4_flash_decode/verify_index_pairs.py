# SPDX-License-Identifier: Apache-2.0
"""Check two independent HY4 IndexPool projection mergers on checkpoint weights."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def load(root, device):
    table = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    suffix = ".self_attn.compressed_indexer."
    layers = sorted({int(k.split(".")[2]) for k in table if suffix in k})
    if layers != [0, *range(1, 42, 4)]:
        raise ValueError(f"Layer map {layers}")

    def weight(layer, stem):
        k = f"model.layers.{layer}{suffix}{stem}"
        file = (root / table[k]).resolve(strict=True)
        if file.parent != root.resolve():
            raise ValueError(file.name)
        with safe_open(file, framework="pt", device="cpu") as f:
            return f.get_tensor(k).to(device).contiguous()

    return {
        i: tuple(
            weight(i, k)
            for k in (
                "key_value_projection.weight",
                "key_gate_projection.weight",
                "token_key_projection.weight",
                "head_weight_projection.weight",
                "intra_group_ape",
                "key_norm.weight",
            )
        )
        for i in layers
    }


def pair(weights, mode):
    v, g, k, h, ape, norm = weights
    first, second = (v, g) if mode == "pool" else (k, h)
    if (first.shape, second.shape, first.dtype, second.dtype) != (
        ((128, 128), (128, 128), torch.float32, torch.float32)
        if mode == "pool"
        else ((128, 3072), (16, 3072), torch.bfloat16, torch.bfloat16)
    ):
        raise ValueError("unexpected projection shapes")
    fused = torch.cat((first, second))

    def project(x, merge):
        if merge:
            a, b = F.linear(x.float() if mode == "pool" else x, fused).split(
                (128, second.shape[0]), dim=-1
            )
        elif mode == "pool":
            a, b = F.linear(x.float(), first), F.linear(x.float(), second)
        else:
            a, b = F.linear(x, first), F.linear(x, second)
        if mode == "pool":
            pooled = (a * (b + ape).softmax(1)).sum(1)
            z = F.rms_norm(pooled, (128,), norm, 1e-5).bfloat16()
        else:
            z = b.float().contiguous()
        return a, b, z

    return project


def check(weights, mode, n, device):
    shape = (n, 4, 128) if mode == "pool" else (n, 3072)
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    mismatches = [0, 0, 0]
    maxerr = [0.0] * 3

    def compare(a, b):
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            if (
                not torch.isfinite(left).all().item()
                or not torch.isfinite(right).all().item()
            ):
                raise ValueError("non-finite")
            mismatches[i] += int(
                torch.count_nonzero(
                    left.contiguous().view(torch.uint8)
                    != right.contiguous().view(torch.uint8)
                ).item()
            )
            maxerr[i] = max(maxerr[i], (left - right).abs().max().item())

    for w in weights.values():
        project = pair(w, mode)
        for mult in (1.0, 0.25, 3.0):
            x.normal_().mul_(mult)
            compare(project(x, False), project(x, True))
    out = {
        "pair": mode,
        "rows": n,
        "layers": len(weights),
        "mismatch_bytes": mismatches,
        "max_abs": maxerr,
    }
    if device == "cuda":
        project = pair(weights[5], mode)
        graphs = []
        results = []
        for merge in (False, True):
            project(x, merge)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                for _ in range(16):
                    y = project(x, merge)
            graphs.append(graph)
            results.append(y)
        for _ in range(3):
            x.normal_()
            for graph in graphs:
                graph.replay()
            compare(*results)
            for j in (0, 1):
                a = project(x, bool(j))
                if not all(
                    torch.equal(u, v) for u, v in zip(a, results[j], strict=True)
                ):
                    raise RuntimeError("stale graph replay")
        samples = [[], []]
        for rep in range(11):
            for j in (rep % 2, 1 - rep % 2):
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(16):
                    graphs[j].replay()
                b.record()
                b.synchronize()
                if rep >= 2:
                    samples[j].append(a.elapsed_time(b) * 1000 / 256)
        out.update(median_us=list(map(statistics.median, samples)), samples_us=samples)
    print(json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cpu", action="store_true")
    opt = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(314)
    device = "cpu" if opt.cpu else "cuda"
    if not opt.cpu:
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise RuntimeError("need one isolated HCU")
        torch.cuda.set_per_process_memory_fraction(0.04)
    with (
        torch.inference_mode(),
        torch.inference_mode() if opt.cpu else torch.cuda.stream(torch.cuda.Stream()),
    ):
        weights = load(opt.root, device)
        for kind, sizes in [("pool", (1, 4, 7, 14, 28)), ("head", (4, 8, 16, 32, 64))]:
            for n in sizes:
                check(weights, kind, n, device)
