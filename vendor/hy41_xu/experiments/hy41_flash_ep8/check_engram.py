# SPDX-License-Identifier: Apache-2.0
"""Exercise the EP8 exchange using real Gloo collectives and small CPU tables."""

import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hcu_vllm_das.models.hy_v4_flash.engram_ep16 import WIDTH, exchange_rows


def worker(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=8)
    try:
        torch.manual_seed(5 + rank)
        starts = []
        tables = []
        full = []
        vocab = []
        for layer in range(4):
            sizes = [8 + h + layer for h in range(16)]
            offsets = [sum(sizes[:h]) for h in range(17)]
            vocab.append(offsets)
            table = (
                torch.arange(offsets[-1] * WIDTH).reshape(-1, WIDTH) % 241 + layer * 9
            ).bfloat16()
            full.append(table)
            starts.append(offsets[rank * 2])
            tables.append(table[starts[-1] : offsets[rank * 2 + 2]].contiguous())
        for step in [0, 1, 2]:
            n = [0, 1, 6, 52, 66, 84, 256, 384][rank] if step == 0 else [0, 5, 11][step]
            hashes = torch.empty(4, n, 16, dtype=torch.int32)
            for layer in range(4):
                for h in range(16):
                    hashes[layer, :, h] = torch.randint(
                        vocab[layer][h], vocab[layer][h + 1], (n,)
                    )
            hashes[:, ::3, ::4] = -1
            out = torch.empty(4, n, 16, 96, dtype=torch.bfloat16)
            exchange_rows(hashes, tables, starts, 384, out, dist.group.WORLD, ep_size=8)
            for layer in range(4):
                ids = hashes[layer]
                want = full[layer][ids.clamp_min(0).long()]
                want[ids < 0] = 0
                assert torch.equal(out[layer], want), (rank, layer, step)
        print("verified", rank, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        torch.set_num_threads(1)
        mp.start_processes(
            worker, args=(str(Path(tmp) / "store"),), nprocs=8, start_method="fork"
        )
