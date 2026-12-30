# SPDX-License-Identifier: Apache-2.0
"""Verify the private Remap + FlashMLA input against the installed vLLM converter."""

import argparse
import json
import statistics
from pathlib import Path


def check(m, block, stride, width):
    import torch
    from hcu_vllm_das.models.hy_v4_flash.ep8_slot_op import map_slots
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )

    gpu = torch.cuda
    device = "cuda:0"
    req = torch.arange(m, dtype=torch.int32, device=device) // 6
    size = 327680 // block
    table = torch.randint(0, 65535, (8, size + 7), device=device, dtype=torch.int32)[
        :, :size
    ]
    keys = torch.randint(
        -block, size * block, (m, 2048), device=device, dtype=torch.int32
    )

    def original():
        full = triton_convert_req_index_to_global_index(
            req,
            table,
            keys,
            BLOCK_SIZE=block,
            BLOCK_STRIDE_ROWS=stride,
            NUM_TOPK_TOKENS=2048,
        )
        return full[:, :width].unsqueeze(0).clone(memory_format=torch.contiguous_format)

    def variant():
        return map_slots(keys, req, table, block, stride, width)

    def graph(f):
        for _ in range(3):
            f()
        g = gpu.CUDAGraph()
        with gpu.graph(g, stream=gpu.current_stream()):
            y = f()
        return g, y

    pairs = [graph(original), graph(variant)]
    if len({keys.data_ptr(), pairs[0][1].data_ptr(), pairs[1][1].data_ptr()}) != 3:
        raise RuntimeError("Private slot buffer aliases input or reference")

    def replay():
        saved = keys.clone()
        for i, (g, y) in enumerate(pairs):
            y.fill_(-777 - i)
            g.replay()
            if not torch.equal(saved, keys):
                raise AssertionError("Logical slots mutated")
        return int((pairs[0][1] != pairs[1][1]).sum())

    diff = [replay()]
    elapsed = [[], []]
    for rep in range(10):
        for i in (rep % 2, 1 - rep % 2):
            start, stop = [gpu.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(64):
                pairs[i][0].replay()
            stop.record()
            stop.synchronize()
            if rep >= 2:
                elapsed[i].append(start.elapsed_time(stop) * 1000 / 64)
    for _ in range(4):
        req.random_(0, 8)
        keys.random_(-block, (size + 2) * block)
        table.random_(0, 65535)
        table[:, 0] = 0
        keys[:, :9] = torch.tensor(
            [
                -1,
                -2,
                0,
                1,
                block - 1,
                block,
                block * size - 1,
                block * size,
                2147483647,
            ],
            device=device,
            dtype=torch.int32,
        )
        diff.append(replay())
    keys.fill_(-1)
    diff.append(replay())
    return {
        "rows": m,
        "block": block,
        "stride": stride,
        "width": width,
        "differences": diff,
        "us": [statistics.median(t) for t in elapsed],
    }


def verify(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import ep8_slot_op

    if (
        not Path(ep8_slot_op.__file__)
        .resolve()
        .is_relative_to(args.src.resolve(strict=True))
    ):
        raise ValueError("Unexpected plugin")
    gpu = torch.cuda
    if (
        gpu.device_count() != 1
        or gpu.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938"
    ):
        raise RuntimeError("one private gfx938 required")
    if args.out.exists():
        raise ValueError("new file required")
    torch.manual_seed(3012)
    with torch.inference_mode(), gpu.stream(gpu.Stream()):
        reports = []
        for b, s in [(64, 64), (128, 128), (256, 3072)]:
            for k in (512, 2048):
                for m in range(6, 49, 6):
                    r = check(m, b, s, k)
                    reports.append(r)
                    print(
                        "EP8_SLOT_DIFF",
                        m,
                        k,
                        b,
                        s,
                        sum(r["differences"]),
                        r["us"],
                        flush=True,
                    )
    gpu.synchronize()
    with args.out.open("x") as fp:
        json.dump(reports, fp, allow_nan=False)
    if any(any(r["differences"]) for r in reports):
        raise RuntimeError("Replayed physical indices do not match Core")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args())
