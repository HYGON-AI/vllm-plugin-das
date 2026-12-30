# SPDX-License-Identifier: Apache-2.0
"""Device A/B using the deployed sparse API with a paged DFly prefix and causal tail."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

from ep8_draft_heads import ROWS


def layout(t, m, pages, device, case):
    if (
        m not in ROWS
        or pages < 64
        or case not in ("full", "short", "padding", "holes", "permuted")
    ):
        raise ValueError("Invalid DFly sample")
    # Simulate a top-k snapshot at an anchor, then the valid prefix of six
    # query positions. Reserve a different physical page for every request.
    base = t.randint(0, pages - 8, (m // 6, 512), device=device)
    offsets = t.randint(0, 16, (m // 6, 512), device=device)
    selected = (base * 64 + offsets * 4).unsqueeze(-1) + t.arange(4, device=device)
    selected = selected.reshape(m // 6, 2048).repeat_interleave(6, dim=0)
    idx = t.full((m, 2176), -1, dtype=t.int32, device=device)
    idx[:, :2048] = selected.int()
    if case == "short":
        idx[:, 241:2048] = -1
    if case == "holes":
        idx[:, 1:2048:17] = -1
    if case == "permuted":
        idx[:, :2048] = idx[:, t.randperm(2048, device=device)]
    row = t.arange(m, device=device)[:, None]
    col = t.arange(6, device=device)[None, :]
    idx[:, 2048:2054] = t.where(
        col <= row % 6, (pages - 8 + row // 6) * 64 + col, -1
    ).int()
    if case == "padding":
        idx[-1:] = -1
    return idx[None]


def compare(t, vendor, kv, m, qstride):
    gpu = t.cuda
    dev = kv.device
    q = t.randn((1, m, qstride, 576), device=dev, dtype=t.bfloat16)[:, :, :32, :]
    q.mul_(0.25)
    idx = layout(t, m, len(kv), dev, "full")
    sinks = t.linspace(-2, 5, 32, device=dev, dtype=t.float32)

    def operation(h):
        x = q.contiguous() if h == 32 else t.nn.functional.pad(q, (0, 0, 0, 32))
        s = (
            sinks
            if h == 32
            else t.nn.functional.pad(sinks, (0, 32), value=-float("inf"))
        )
        scheduler, _ = vendor.get_mla_metadata()
        return vendor.flash_mla_with_kvcache(
            q=x,
            k_cache=kv.unsqueeze(-2),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=scheduler,
            softmax_scale=0.0625,
            is_fp8_kvcache=True,
            indices=idx.clone(),
            attn_sink=s,
        )

    def capture(h):
        for _ in range(5):
            operation(h)
        graph = gpu.CUDAGraph()
        with gpu.graph(graph, stream=gpu.current_stream()):
            out, lse = operation(h)
        if out.shape != (1, m, h, 512) or lse.shape != (1, h, m):
            raise RuntimeError(f"Unexpected FlashMLA outputs {out.shape} {lse.shape}")
        return graph, out[:, :, :32], lse[:, :32]

    g = [capture(h) for h in (64, 32)]
    deltas = []
    for case in ("short", "holes", "permuted", "padding", "full"):
        new = layout(t, m, len(kv), dev, case)
        q.normal_(std=0.125 if case == "full" else 0.5)
        idx.copy_(new)
        for graph, _, _ in g:
            graph.replay()
        if not t.equal(idx, new):
            raise RuntimeError("FlashMLA overwrote logical indices")
        stats = {}
        for op, (ref, got) in zip(("output", "lse"), zip(g[0][1:], g[1][1:])):
            if ref.dtype != got.dtype or ref.shape != got.shape:
                raise RuntimeError("Mismatch in sparse output layout")
            finite = t.isfinite(ref)
            ok = bool(t.isclose(got, ref, atol=0.001, rtol=0.01).all())
            live = ref
            if case == "padding":
                live = ref[:, :-1] if op == "output" else ref[:, :, :-1]
            if not bool(t.isfinite(live).all()):
                raise RuntimeError("Nonfinite baseline on a valid DFly row")
            diff = (got[finite].float() - ref[finite].float()).abs()
            stats[op] = {
                "max_abs": float(diff.max()),
                "mean_abs": float(diff.mean()),
                "close": ok,
                "exact": t.equal(got, ref),
            }
        deltas.append(dict(case=case, **stats))
    times = [[], []]
    for it in range(12):
        for which in (it % 2, 1 - it % 2):
            a, b = [gpu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(48):
                g[which][0].replay()
            b.record()
            b.synchronize()
            if it > 1:
                times[which].append(a.elapsed_time(b) * 1000 / 48)
    return {
        "m": m,
        "query_stride": qstride,
        "page_stride": kv.stride(0),
        "timings_us": list(map(median, times)),
        "details": deltas,
        "match": all(x[y]["close"] for x in deltas for y in ("output", "lse")),
    }


def run(args):
    import torch
    from flash_mla import flash_mla_interface as vendor
    from hcu_vllm_das.models.hy_v4_flash import ep8_draft_heads
    from vllm import _custom_ops as ops

    gpu = torch.cuda
    if not (
        gpu.device_count() == 1
        and gpu.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
        and gpu.get_device_properties(0).multi_processor_count == 64
        and Path(ep8_draft_heads.__file__)
        .resolve()
        .is_relative_to(args.src.resolve(strict=True))
        and not os.getenv("FLASH_MLA_FP8_FIXED_SPLITS")
    ):
        raise RuntimeError(
            "Use a private 64 CU gfx938 card, default split count and specified source"
        )
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(844161)
    device = torch.device("cuda", 0)
    data = []
    with torch.inference_mode(), gpu.stream(gpu.Stream()):
        pages = 2048
        n = pages * 64
        keys = torch.randn(n, 512, device=device, dtype=torch.bfloat16) * 0.25
        rope = torch.randn(n, 64, device=device, dtype=torch.bfloat16) * 0.125
        packed = torch.empty(pages, 64, 656, device=device, dtype=torch.uint8)
        ops.concat_and_cache_mla(
            keys,
            rope,
            packed,
            torch.arange(n, device=device, dtype=torch.int64),
            "fp8_ds_mla",
            torch.ones((), device=device, dtype=torch.float32),
            False,
        )
        for stride in (1, 2):
            kv = packed
            if stride == 2:
                kv = torch.empty(
                    (pages * 2, 64, 656), device=device, dtype=torch.uint8
                )[::2]
                kv.copy_(packed)
            for m in ROWS:
                for qstride in (32, 64):
                    row = compare(torch, vendor, kv, m, qstride)
                    data.append(row)
                    print(
                        "DFLY_COMPARE",
                        stride,
                        m,
                        qstride,
                        row["match"],
                        row["timings_us"],
                        flush=True,
                    )
    gpu.synchronize()
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
    if not all(r["match"] for r in data):
        raise RuntimeError("DFly K2176 H32 mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
