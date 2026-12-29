# SPDX-License-Identifier: Apache-2.0
"""CPU-only check of real Gloo row exchanges with uneven DP traffic."""

import importlib.util
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def lookup(weight, ids, output, start, end):
    valid = (ids >= start) & (ids < end)
    output.zero_()
    output[valid] = weight[ids[valid].long() - start]


def worker(rank, source, file):
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("ep8_impl", source)
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    dist.init_process_group(
        "gloo", init_method=file, world_size=8, rank=rank, timeout=timedelta(seconds=60)
    )
    try:
        generator = torch.Generator().manual_seed(732)
        bound = 23
        tables = torch.randn(
            (4, 16 * bound, 96), generator=generator, dtype=torch.bfloat16
        )
        start = rank * 2 * bound
        local = [table[start : start + 2 * bound].contiguous() for table in tables]
        for slots in (64, 128):
            for rotate in range(8):
                n = (0, 1, 6, 12, 24, 36, slots - 1, slots)[(rank + rotate) % 8]
                ids = torch.randint(
                    bound, (4, n, 16), generator=generator, dtype=torch.int32
                )
                ids += torch.arange(16, dtype=torch.int32) * bound
                expected = tables[torch.arange(4)[:, None, None], ids.long()]
                result = torch.empty_like(expected)
                impl.exchange_rows(
                    ids, local, [start] * 4, slots, result, dist.group.WORLD, lookup
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
        print("DP8 exchange matched", rank, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    source = (
        Path(sys.argv[1]) / "hcu_vllm_das/models/hy_v4_flash/engram_ep8_collective.py"
    )
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            worker,
            args=(source, (Path(d) / "init").as_uri()),
            nprocs=8,
            start_method="fork",
        )
