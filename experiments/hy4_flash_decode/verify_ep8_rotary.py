# SPDX-License-Identifier: Apache-2.0
"""Check Q/K rotary results, strided inputs, changed positions and warm graph replays."""

import argparse
import json
from pathlib import Path
from statistics import median

from ep8_rotary_plan import CHOICES
from ep8_tail_checks import ROWS


def reference(pos, q, k, cache):
    import torch

    # The compiled baseline keeps both BF16 products in FP32 through +/-.
    cos, sin = cache[pos.long()].chunk(2, -1)
    col = torch.arange(32, device=q.device)

    def select(axis):
        t = torch.where((col % 3 == 1) & (col < 30), axis[1], axis[0])
        return torch.where((col % 3 == 2) & (col < 30), axis[2], t)[:, None, :].float()

    c, s = select(cos), select(sin)

    def apply(v):
        a = v[..., 0::2].float()
        b = v[..., 1::2].float()
        return torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2).to(v.dtype)

    q[..., 192:] = apply(q[..., 192:])
    return apply(k[:, None, :])


def case(dev, n, h, position_type):
    import torch

    length = 32768
    v = torch.randn((n, h, 256), device=dev, dtype=torch.bfloat16)
    kv = torch.randn((n, 576), device=dev, dtype=torch.bfloat16)
    pos = torch.randint(length, (3, n + 7), device=dev, dtype=position_type)[:, :n]
    pos[:, 0] = 0
    pos[1, -1] = length - 1
    pos[2, -1] = -1
    cache = torch.randn((length, 64), device=dev, dtype=torch.bfloat16)
    return pos, v, kv[:, 512:], cache


def check(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import ep8_rotary as trial

    if (
        not Path(trial.__file__).resolve().is_relative_to(args.src.resolve(strict=True))
        or torch.cuda.device_count() != 1
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938")
    ):
        raise RuntimeError("Isolate one gfx938 device and the staged version")
    torch.manual_seed(3112)
    torch._dynamo.config.recompile_limit = 96
    original = torch.compile(
        reference, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False}
    )
    records = []

    def compare(n, h, position_type):
        pos, source, k, cache = case("cuda", n, h, position_type)
        oldk = k.clone()
        target = source.clone()
        kpos = reference(pos, target, k, cache)

        def capture(tile=0, waves=0):
            q = source.clone()
            out = k.new_empty((n, 1, 64))

            def invoke():
                q.copy_(source)
                if tile:
                    trial.rotate(pos, q, k, cache, out, tile, waves)
                    return out
                return original(pos, q, k, cache)

            for _ in range(3):
                invoke()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = invoke()
            return g, q, y

        calls = {"base": capture()}
        eligible = CHOICES if n in (12, 24, 36, 48) else ((8, 2), (16, 2))
        for b, w in eligible:
            calls[f"{b}x{w}"] = capture(b, w)
        for loop in range(3):
            if loop:
                pos.random_(0, cache.shape[0])
                source.normal_()
                if loop == 2:
                    pos[1:].copy_(pos[:1].expand(2, n))
                target.copy_(source)
                kpos = reference(pos, target, k, cache)
            for name, (g, q, out) in calls.items():
                g.replay()
                if not (same(q, target) and same(out, kpos) and same(k, oldk)):
                    raise RuntimeError(f"Incorrect rotary {n=} {h=} {loop=} {name=}")
        times = {key: [] for key in calls}
        keys = list(calls)
        for i in range(6):
            for name in keys if i % 2 == 0 else keys[::-1]:
                g = calls[name][0]
                g.replay()
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(60):
                    g.replay()
                b.record()
                b.synchronize()
                times[name].append(a.elapsed_time(b) * 1000 / 60)
        result = {key: round(median(vals), 3) for key, vals in times.items()}
        print("Rotary", n, h, position_type, result, flush=True)
        records.append({"rows": n, "heads": h, "pos": str(position_type), "us": result})

    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        for h in (32, 64):
            for n in (*ROWS, 60, 96, 128):
                compare(n, h, torch.int64)
            compare(12, h, torch.int32)
    with args.out.open("x") as f:
        json.dump(records, f, allow_nan=False)
    print(
        "Qualified",
        len(records),
        "Q/K shapes with identical source reset in all timings",
    )


def same(x, y):
    import torch

    return torch.equal(x.view(torch.int16), y.view(torch.int16))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    check(p.parse_args())
