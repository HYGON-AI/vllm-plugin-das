# SPDX-License-Identifier: Apache-2.0
"""Check the service's H16 padding, weights, per-row table and lengths."""

import argparse
import json
import os
from statistics import median

import torch
from torch.nn.functional import pad

from d_score_pack import launch, supported


def ref(x, w, s, t, o, u):
    n = u.numel()
    q = pad(x.view(torch.uint8).reshape(n, 16, 128), (0, 0, 0, 16)).view(
        torch.float8_e4m3fn
    )
    weights = pad(w.float() * (16**-0.5 * 128**-0.5) * s.reshape(n, 16), (0, 16))
    return q, weights, t[o], u.clamp_min(1).int()[:, None].contiguous()


def compare(a, b):
    for x, y in zip(a, b, strict=True):
        if (
            x.shape != y.shape
            or x.dtype != y.dtype
            or x.stride() != y.stride()
            or not torch.equal(x.view(torch.uint8), y.view(torch.uint8))
        ):
            raise RuntimeError(f"Mismatch {x.shape}, {x.stride()}, {y.stride()}")


def check(n, width, dtype, device):
    x = torch.randint(0, 256, (n * 16, 128), dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    s = torch.exp2(torch.randint(-22, 4, (n * 16,), device=device).float())
    w = torch.randn(n, 16, device=device, dtype=dtype)
    table = torch.randint(0, 8192, (17, width + 3), device=device, dtype=torch.int32)[
        :, 1 : 1 + width
    ]
    owner = torch.arange(n, device=device) % 17
    u = torch.arange(n, dtype=torch.int32, device=device) * 137
    args = x, w, s, table, owner, u
    assert supported(*args) and not supported(x, w, s, table, owner.int(), u)
    compare(ref(*args), launch(*args))
    fns = (ref, launch)
    gs = []
    out = []
    if device == "cuda":
        for fn in fns:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(16):
                    y = fn(*args)
            gs.append(g)
            out.append(y)
    for i in range(3):
        x.view(torch.uint8).random_(0, 256)
        w.normal_()
        w[0, :2] = torch.tensor([0.0, -0.0], device=device)
        owner.copy_((owner + 3) % 17)
        u.random_(-1, 81920)
        table.random_(0, 32768)
        s.copy_(torch.exp2(torch.randint(-20, 10, s.shape, device=device).float()))
        if gs:
            for g in gs:
                g.replay()
            compare(*out)
            compare(ref(*args), out[1])
        else:
            compare(ref(*args), launch(*args))
    result = {"n": n, "width": width, "dtype": str(dtype)}
    if gs:
        times = [[], []]
        for i in range(11):
            for j in (i % 2, 1 - i % 2):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(16):
                    gs[j].replay()
                end.record()
                end.synchronize()
                if i >= 2:
                    times[j].append(start.elapsed_time(end) * 1000 / 256)
        result.update(median_us=[median(z) for z in times], samples_us=times)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    if args.cpu:
        if os.getenv("TRITON_INTERPRET") != "1":
            raise RuntimeError("Set TRITON_INTERPRET=1")
        scope = torch.inference_mode()
    else:
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise RuntimeError("Use one dedicated HCU")
        torch.cuda.set_per_process_memory_fraction(0.04)
        scope = torch.cuda.stream(torch.cuda.Stream())
    with torch.inference_mode(), scope:
        for n in (1, 4, 16, 24, 32, 48, 64, 128):
            for width in (1, 513, 1280, 4096) if n == 4 else (1280,):
                for dtype in (torch.bfloat16, torch.float32):
                    check(n, width, dtype, "cpu" if args.cpu else "cuda")
