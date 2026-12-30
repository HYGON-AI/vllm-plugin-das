# SPDX-License-Identifier: Apache-2.0
"""Check greedy TP4 selection against full logits on captured graphs before timing."""

import hashlib
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path


def cases(rows):
    return (
        [
            (512, False, 1),
            (1024, False, 2),
            (2048, False, 4),
            (1024, True, 2),
            (4096, False, 4),
            (8192, False, 4),
        ]
        if rows <= 8
        else [
            (512, False, 1),
            (1024, False, 2),
            (2048, False, 2),
            (1024, True, 2),
            (2048, True, 4),
            (4096, False, 4),
        ]
    )


def inputs(x, t, rank):
    """Deterministic duplicate maxima, NaN priority, padded tile and random tests."""
    x.normal_()
    if t == 1:
        x.fill_(0.0)
    if t == 2:
        x.fill_(-float("inf"))
    if t == 3:
        x.fill_(-100.0)
        x[:, 30207] = float("inf")
        if rank == 2:
            x[:, 23229] = float("nan")
    if t == 4:
        if rank == 1:
            x[:, 30207] = float("nan")
        if rank == 3:
            x[:, 0] = float("nan")
    if t == 5:
        x.fill_(-5.0)
        x[:, 1756] = -0.0
        x[:, 2800] = 0.0
    if t == 6:
        x.fill_(-0.755)
        if rank == 3:
            x[:, 30207] = -0.7
    if t == 7:
        x.fill_(1.0)
        x[:, 0] = 1.0 + (rank + 1) * 2**-22
    if t == 8:
        x.fill_(0.0)
        if rank == 1:
            x[:, 301] = 99.0
        if rank == 3:
            x[:, 13] = 99.0


def run():
    import torch
    import torch.distributed as dist
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    from draft_max import tile_max

    T = torch.cuda
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    if (
        not torch.version.hip
        or T.device_count() != 4
        or int(os.environ["WORLD_SIZE"]) != 4
    ):
        raise ValueError("Run on four dedicated HCUs")
    T.set_device(device)
    if T.get_device_properties(rank).gcnArchName.split(":")[0] != "gfx938":
        raise ValueError("Unsupported HCU")
    nc = None
    dist.init_process_group("gloo", timeout=timedelta(seconds=240))
    try:
        assert dist.get_rank() == rank
        nc = PyNcclCommunicator(dist.group.WORLD, device)
        if nc.disabled:
            raise RuntimeError("Need RCCL")
        stream = T.Stream()
        stream.wait_stream(T.current_stream())

        def gather(x, dim=0):
            if dim < 0:
                dim += x.ndim
            result = torch.empty(
                (x.shape[0] * 4, *x.shape[1:]), dtype=x.dtype, device=device
            )
            nc.all_gather(result, x, stream=stream)
            return (
                result.view(4, *x.shape)
                .movedim(0, dim)
                .reshape(*x.shape[:dim], 4 * x.shape[dim], *x.shape[dim + 1 :])
            )

        offset = rank * 30208

        def measure(m):
            x = torch.randn((m, 30208), device=device)

            def standard():
                val, loc = x.max(dim=-1)
                partial = torch.stack([val.float(), (loc + offset).float()], dim=-1)
                rx = gather(partial, dim=-1).view(m, 4, 2)
                winner = rx[:, :, 0].argmax(dim=-1, keepdim=True)
                return (
                    rx[:, :, 1].gather(dim=-1, index=winner).squeeze(-1).to(torch.int64)
                )

            def full():
                return gather(x, dim=-1).argmax(dim=-1)

            runs = {"full": full, "partial": standard}
            for block, pack, warps in cases(m):
                runs[f"tile{block}x{warps}_pack{int(pack)}"] = (
                    lambda a=block, b=pack, c=warps: tile_max(
                        x, offset, gather, a, b, c
                    )
                )
            graphs = {}
            outputs = {}
            for key, fn in runs.items():
                for _ in range(2):
                    fn()
                stream.synchronize()
                dist.barrier()
                graph = T.CUDAGraph()
                with T.graph(graph, stream=stream):
                    out = fn()
                graphs[key] = graph
                outputs[key] = out
            for t in range(16):
                inputs(x, t, rank)
                for g in graphs.values():
                    g.replay()
                stream.synchronize()
                errors = {
                    k: int((out != outputs["full"]).sum()) for k, out in outputs.items()
                }
                flags = [None] * 4
                dist.all_gather_object(flags, errors)
                if any(any(z.values()) for z in flags):
                    raise RuntimeError((m, t, flags))
            timings = {k: [] for k in runs}
            for r in range(11):
                for key in list(graphs)[:: (-1 if r % 2 else 1)]:
                    g = graphs[key]
                    g.replay()
                    stream.synchronize()
                    dist.barrier()
                    a, b = T.Event(enable_timing=True), T.Event(enable_timing=True)
                    a.record()
                    for _ in range(48):
                        g.replay()
                    b.record()
                    b.synchronize()
                    totals = [None] * 4
                    dist.all_gather_object(totals, a.elapsed_time(b) * 1000 / 48)
                    if r >= 2:
                        timings[key].append(max(totals))
            med = {k: statistics.median(v) for k, v in timings.items()}
            report = {"rows": m, "checks": 16, "median_us": med, "raw_us": timings}
            if rank == 0:
                print("GREEDY", m, {k: round(v, 2) for k, v in med.items()}, flush=True)
            return report

        torch.manual_seed(2202 + rank)
        with torch.inference_mode(), T.stream(stream):
            report = [measure(m) for m in (1, 2, 4, 8, 16, 24, 32, 48, 64)]
            stream.synchronize()
        if rank == 0:
            with Path("draft_max.json").open("x") as f:
                json.dump(
                    {
                        "sha256": hashlib.sha256(
                            Path(__file__).with_name("draft_max.py").read_bytes()
                        ).hexdigest(),
                        "records": report,
                    },
                    f,
                    indent=1,
                    allow_nan=False,
                )
        dist.barrier()
    finally:
        if nc is not None:
            nc.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
