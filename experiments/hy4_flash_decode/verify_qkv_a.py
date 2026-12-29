# SPDX-License-Identifier: Apache-2.0
"""Check HY4 BF16 replicated Q/KV input projections with real checkpoint weights."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def load_pairs(model, device):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = []
    for layer in (0, 1, 2, 3, 12, 25, 32, 41):
        pair = []
        for proj, n in (("q_a_proj", 1024), ("kv_a_proj_with_mqa", 576)):
            key = f"model.layers.{layer}.self_attn.{proj}.weight"
            with safe_open(model / index[key], framework="pt", device="cpu") as f:
                w = f.get_tensor(key)
                if w.shape != (n, 3072) or w.dtype != torch.bfloat16:
                    raise ValueError(f"Unsupported {key}")
                pair.append(w.to(device))
        weights.append((*pair, torch.cat(pair, 0)))
    return weights


def capture(fn):
    for _ in range(5):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        output = fn()
    return g, output


def check(rows, weights):
    x = torch.randn((rows, 3072), device="cuda", dtype=torch.bfloat16)
    base, out = capture(
        lambda: [(F.linear(x, q), F.linear(x, kv)) for q, kv, _ in weights]
    )
    fused, both = capture(lambda: [F.linear(x, qkv) for _, _, qkv in weights])
    results = [[], []]
    different = 0
    worst = 0
    counts = 0
    for r in range(10):
        x.normal_(std=[0.5, 1.0, 2.0][r % 3])
        for k in (r % 2, 1 - r % 2):
            g = (base, fused)[k]
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(50):
                g.replay()
            b.record()
            b.synchronize()
            results[k].append(a.elapsed_time(b) * 1000 / (50 * len(weights)))
        original = torch.stack([torch.cat(pair, dim=1) for pair in out])
        joined = torch.stack(both)
        if not torch.isfinite(original).all() or not torch.isfinite(joined).all():
            raise ValueError("Nonfinite projection")
        different += int((original != joined).sum())
        counts += original.numel()
        worst = max(worst, float((original - joined).abs().max()))
    return {
        "rows": rows,
        "values": counts,
        "different": different,
        "max_abs": worst,
        "median_us": list(map(statistics.median, results)),
        "timings_us": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one idle device")
    torch.cuda.set_per_process_memory_fraction(0.04)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        pairs = load_pairs(args.model, "cuda")
        for m in [32, 4, 8, 16, 24, 48, 64, 96, 128, 256, 512]:
            print(json.dumps(check(m, pairs)), flush=True)
