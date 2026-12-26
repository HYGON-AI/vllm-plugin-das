# SPDX-License-Identifier: Apache-2.0
"""Exercise the real CPU collectives without loading weights or opening a GPU."""
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hcu_vllm_das.parallel.minimax31_decode_eplb import DecodeEplb


def _check_placements(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        state = object.__new__(DecodeEplb)
        state.ep = SimpleNamespace(rank_in_group=rank, ranks=[0, 1], cpu_group=dist.group.WORLD)
        state.step_number = 16
        state.placement = torch.arange(128).repeat(57, 1)
        moved = state.placement.roll(16, dims=1)
        load = torch.ones_like(state.placement)
        calls = []

        def replay(step):
            calls.append(step)
            return moved if rank == 0 else state.placement

        with torch.inference_mode():
            state.placement_policy = replay
            assert torch.equal(state._shared_placement(load), moved)
            assert calls == ([16] if rank == 0 else [])
            state.placement_policy = lambda _: state.placement
            assert torch.equal(state._shared_placement(load), state.placement)

            # Errors must reach both ranks, including a failure before broadcast.
            def broken(step):
                raise ValueError("replay failed")

            for policy in (broken, lambda _: moved[:, :-1], lambda _: moved * 0):
                state.placement_policy = policy
                with pytest.raises(RuntimeError, match="invalid 128-slot"):
                    state._shared_placement(load)
            state.placement_policy = lambda _: moved
            if rank == 1:
                state.placement = moved
            with pytest.raises(RuntimeError, match="disagree"):
                state._shared_placement(load)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_eplb_placement_consensus(tmp_path):
    mp.spawn(_check_placements, args=((tmp_path / "store").as_uri(),), nprocs=2)
