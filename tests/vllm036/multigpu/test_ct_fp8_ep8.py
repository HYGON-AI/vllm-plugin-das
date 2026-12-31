# SPDX-License-Identifier: Apache-2.0
"""Channel FP8 experts on real gfx938 ranks, with reduction outside the graph."""
from datetime import timedelta
import os

import pytest
import torch
import torch.distributed as dist

from tests.vllm036.gfx938.test_deepseek_v3_channel_fp8_hcu import (
    _check_ep_replay, _ep_shard, _ep_weights,
)


def _merge(outputs):
    (partial,) = outputs
    total = partial.clone()
    dist.all_reduce(total)
    return total


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(8)
def test_ct_fp8_ep8():
    rank, world, local, count = (int(os.getenv(k, "-1")) for k in
                                 ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"))
    if world != 8 or count != world or rank != local or not 0 <= rank < world:
        pytest.skip("use the dedicated ct-fp8-ep8 tier")
    torch.cuda.set_device(local)
    assert torch.version.hip and torch.cuda.device_count() == world
    assert torch.cuda.get_device_properties(local).gcnArchName.split(":")[0] == "gfx938"
    free, total = torch.cuda.mem_get_info()
    assert free > total * 0.9, "Use an idle allocation for all eight ranks"

    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        assert dist.get_world_size() == world and dist.get_rank() == rank
        raw = _ep_weights()
        topk = 8
        shard = _ep_shard(raw, rank, world, topk)
        # All ranks use the same global IDs but own disjoint, linear expert ranges.
        width = shard[0].problem.experts
        starts = torch.arange(world, device="cuda", dtype=torch.int64) * width
        slots = torch.arange(topk, device="cuda")
        local_only = starts[:, None] + slots
        mixed = starts[None, :] + slots[:, None]
        boundary = torch.where(slots % 2 == 0, starts + width - 1, starts)
        four = torch.stack((local_only[0], local_only[-1] + width - topk, mixed[0], boundary))
        # M=1 changes ownership on replay. A row roll alone would be a no-op.
        _check_ep_replay(raw, [shard], (four[:1], four[1:2], four[2:3]), _merge)
        _check_ep_replay(raw, [shard], (four, four.roll(1, 0), four.roll(2, 0)), _merge)

        # Cross the 16-row boundary using the same resident weights. Include a
        # padded row and an INT64 value that would narrow to valid expert 1.
        mixed[-1, 0] = 2**32 + 1
        mixed[-1, 1] = -1
        rows = torch.cat((local_only, mixed, torch.full_like(four[:1], -1)))
        _check_ep_replay(raw, [shard], (rows, rows.roll(1, 0), rows.roll(2, 0)), _merge)
    finally:
        dist.destroy_process_group()
