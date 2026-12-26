# SPDX-License-Identifier: Apache-2.0
"""Offline EPLB policy, map persistence, and changed-input worker replay."""
import pytest
import torch

from hcu_vllm_das.static_eplb import load_static_eplb_plan
from hcu_vllm_das.static_eplb_record import propose_rows, write_offline_map


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.hcu)])
def test_offline_eplb_roundtrip(tmp_path, device):
    load = torch.tensor([[200, 40, 10, 2], [1, 3, 40, 300]], dtype=torch.int64)
    rows = propose_rows(load, num_physical=6, num_groups=1, num_nodes=1, num_ranks=2)
    path = tmp_path / "placement.json"
    write_offline_map(path, rows, model_key="test", model_name="moe",
                      num_logical=4, num_redundant=2)
    plan = load_static_eplb_plan(
        path, model_key="test", expected_model_name="moe", expected_shape=(2, 6),
        num_logical_experts=4, num_redundant_experts=2,
    )
    slots, counts = plan.logical_maps(torch.device(device))
    physical = plan.physical_to_logical_map.to(device)
    assert counts.sum(dim=1).tolist() == [6, 6]
    assert counts.min().item() >= 1
    assert counts[0, 0] > 1 and counts[1, 3] > 1
    logical = torch.arange(4, device=device).expand(2, -1)
    # Every replica must resolve to its original logical expert.
    positions = torch.arange(slots.shape[-1], device=device)
    valid = positions < counts.unsqueeze(-1)
    restored = physical.gather(1, slots.clamp_min(0).flatten(1)).view_as(slots)
    assert torch.equal(restored[valid], logical.unsqueeze(-1).expand_as(slots)[valid])
    if device == "cuda":
        selected = torch.zeros_like(counts)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            indices = slots.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
            routed = physical.gather(1, indices)
        selected.copy_(counts - 1)
        graph.replay()
        assert torch.equal(indices, slots.gather(-1, selected.unsqueeze(-1)).squeeze(-1))
        assert torch.equal(routed, logical)


def test_export_core_initial_placement(tmp_path, monkeypatch):
    import sys
    from hcu_vllm_das.export_eplb import main
    from vllm.distributed.eplb.initial_placement import InitialPlacement

    proposal = tmp_path / "placement.json"
    output = tmp_path / "placement.npz"
    rows = ((0, 1, 0, 2, 3, 1), (2, 3, 0, 1, 2, 2))
    write_offline_map(proposal, rows, model_key="test", model_name="moe",
                      num_logical=4, num_redundant=2)
    args = ["export", str(proposal), str(output), "--ep-size", "2",
            "--model-key", "test", "--model-name", "moe", "--layer-ids"]
    monkeypatch.setattr(sys, "argv", [*args, "3", "3"])
    with pytest.raises(ValueError, match="layer ID"):
        main()
    monkeypatch.setattr(sys, "argv", [*args, "3", "7"])
    main()
    exported = InitialPlacement(str(output))
    assert exported.row(7, 4, 6, 2).tolist() == list(rows[1])
    with pytest.raises(ValueError):
        exported.row(7, 4, 6, 4)
    with pytest.raises(FileExistsError):
        main()
