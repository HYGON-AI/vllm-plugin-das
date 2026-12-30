# SPDX-License-Identifier: Apache-2.0
"""Compare the native vLLM CPU vote SUM with HCU local transport, without a model."""

import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def run(out):
    import torch
    import torch.distributed as dist
    from hcu_adapter.features.cpu_metadata import create_transport
    from vllm.distributed.utils import cpu_all_reduce_

    timeout = datetime.timedelta(seconds=45)
    dist.init_process_group(backend="gloo", timeout=timeout)
    shared = None
    rank = dist.get_rank()
    try:
        if dist.get_world_size() != 8:
            raise ValueError("Expected DP8")

        def native(packet):
            return cpu_all_reduce_(packet, dist.group.WORLD, timeout)

        group = SimpleNamespace(
            world_size=8,
            rank_in_group=rank,
            cpu_timeout=timeout,
            cpu_all_reduce_=native,
        )
        shared = create_transport(group, 56)
        if shared is None:
            raise RuntimeError("Shared transport unavailable")
        pool = []
        for i in range(64):
            # Include an idle rank, a partial group, different query lengths
            # and both draft votes. The cold bootstrap uses real native SUM.
            n = (rank + i) % 9
            x = torch.zeros((7, 8), dtype=torch.int32)
            x[:, rank] = torch.tensor(
                [
                    n * 6,
                    (rank + i) % 3,
                    6 if n else 0,
                    -1 if not n else n * 6,
                    (rank * i) % 2,
                    n,
                    int(rank == i % 8),
                ]
            )
            ref = native(x.clone())
            if not torch.equal(ref, shared.all_reduce_(x.clone())):
                raise RuntimeError("CPU consensus mismatch")
            pool.append(x)
        elapsed = {"native": [], "shared": []}
        for r in range(12):
            for j in (r % 2, 1 - r % 2):
                mode, op = [("native", native), ("shared", shared.all_reduce_)][j]
                inputs = [x.clone() for x in pool]
                dist.barrier()
                start = time.perf_counter_ns()
                for x in inputs:
                    op(x)
                took = (time.perf_counter_ns() - start) / 64000
                worst = torch.tensor(took, dtype=torch.float64)
                dist.all_reduce(worst, op=dist.ReduceOp.MAX)
                elapsed[mode].append(worst.item())
        if rank == 0:
            stats = {k: statistics.median(v) for k, v in elapsed.items()}
            payload = {
                "ranks": 8,
                "checks": len(pool),
                "median_us": stats,
                "samples_us": elapsed,
            }
            with Path(out).open("x") as f:
                json.dump(payload, f, allow_nan=False)
            print(
                "EP8 checked",
                len(pool),
                "iterations, median slowest rank us",
                stats,
                flush=True,
            )
    finally:
        if shared is not None:
            shared.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("HIP_VISIBLE_DEVICES") != "":
        raise ValueError("Explicitly hide GPUs for this CPU replay")
    run(sys.argv[1])
