# SPDX-License-Identifier: Apache-2.0
"""torchrun --standalone --nproc-per-node=2 tests/vllm033/replay_offline_placement.py"""
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from hcu_vllm_das.offline_placement import _transfer


def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    try:
        assert dist.get_world_size() == 2
        cpu = dist.new_group(backend="gloo")
        group = SimpleNamespace(device_group=dist.group.WORLD, cpu_group=cpu,
                                ranks=[0, 1], world_size=2)
        # Core starts with four experts and two replicas per layer.
        start = torch.tensor([0, 1, 2, 3, 0, 1], device="cuda")
        view = slice(local * 3, local * 3 + 3)
        weights = []
        for layer in range(2):
            identifiers = start[view] + 10 * layer
            weights.append([
                identifiers[:, None].expand(-1, 256).to(torch.bfloat16).contiguous(),
                (identifiers + 50)[:, None].expand(-1, 32).to(torch.uint8).contiguous(),
            ])
        model = SimpleNamespace(num_routed_experts=4, num_redundant_experts=2,
                                num_physical_experts=6, expert_weights=weights)
        rows = torch.tensor([[2, 0, 3, 1, 2, 3], [3, 1, 2, 0, 3, 0]])
        wrong = rows.clone()
        if local:
            wrong[0] = wrong[0].roll(1)
        try:
            _transfer(model, wrong, group, "torch_nccl")
        except ValueError as exc:
            assert "differs across EP ranks" in str(exc)
        else:
            raise AssertionError("Rank disagreement went unnoticed")
        _transfer(model, rows, group, "torch_nccl")
        for i, (w, s) in enumerate(weights):
            expected = rows[i, view].cuda() + 10 * i
            torch.testing.assert_close(w, expected[:, None].expand_as(w).to(w))
            torch.testing.assert_close(s, (expected + 50)[:, None].expand_as(s).to(s))
        dist.barrier()
        print(f"PASS rank={local} layers=2 replicas=2 bf16+uint8", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
