# SPDX-License-Identifier: Apache-2.0
"""Run the production EP8 collective geometry with eight CPU Gloo ranks.

Uses the same byte lookup semantics as engram_ops.lookup_rows. The real
vLLM custom-op and HCU transport are covered by subsequent service smoke.
"""
import datetime
import importlib.util
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/"
          "hcu_vllm_das/models/hy_v4_flash/engram_ep8_collective.py")
spec = importlib.util.spec_from_file_location("engram_ep8_collective", SOURCE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def lookup_rows(table, ids, output, start, stop):
    assert ids.is_contiguous() and output.is_contiguous()
    assert table.shape == (stop - start, 96)
    output.zero_()
    valid = (ids >= start) & (ids < stop)
    output[valid] = table[(ids[valid] - start).long()]


def fixture(rank, n):
    tables, starts, hashes, expected = [], [], [], []
    for layer in range(4):
        sizes = [3 + ((j * 7 + layer * 3) % 11) for j in range(16)]
        begin = sum(sizes[:2 * rank])
        end = sum(sizes[:2 * rank + 2])
        global_table = torch.arange(sum(sizes) * 96, dtype=torch.int32).view(-1, 96)
        global_table = ((global_table * 31 + layer * 13) % 211 - 105).bfloat16()
        tables.append(global_table[begin:end].contiguous())
        starts.append(begin)
        ids = torch.empty((n, 16), dtype=torch.int32)
        rows = torch.zeros((n, 16, 96), dtype=torch.bfloat16)
        for head, width in enumerate(sizes):
            start = sum(sizes[:head])
            selected = (torch.arange(n) * 3 + layer + rank) % width + start
            if n > 2:
                selected[0], selected[1], selected[-1] = start, start + width - 1, -1
            ids[:, head] = selected
            valid = selected >= 0
            rows[valid, head] = global_table[selected[valid]]
        hashes.append(ids)
        expected.append(rows)
    return torch.stack(hashes), tables, starts, torch.stack(expected)


def worker(rank, uri):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=8,
                            timeout=datetime.timedelta(seconds=90))
    try:
        for n, extent, slots in ((rank + 1, 8, 8),
                                 ((0, 1, 7, 8, 9, 17, 39, 40)[rank], 40, 8),
                                 (0, 40, 8)):
            hashes, tables, starts, expected = fixture(rank, n)
            output = torch.empty((4, n, 16, 96), dtype=torch.bfloat16)
            core.exchange_rows(hashes, tables, starts, slots, output,
                               dist.group.WORLD, lookup_rows, pcp_extent=extent)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print("ENGRAM_EP8_GLOO_CPU_PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    assert not torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(
            worker, args=((Path(tmp) / "gloo").as_uri(),), nprocs=8,
            start_method="fork")
    assert not torch.cuda.is_initialized()
