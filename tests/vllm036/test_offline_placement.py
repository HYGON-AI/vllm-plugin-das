# SPDX-License-Identifier: Apache-2.0
"""0.36 initial placement admission and target-only routing."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from hcu_vllm_das import offline_placement as placement


@pytest.fixture
def case(tmp_path, monkeypatch):
    import vllm.distributed as dist
    from vllm.model_executor.models import interfaces
    from vllm.distributed.eplb import initial_placement

    path = tmp_path / "placement.npz"
    np.savez(path, layer_ids=[5, 1], world_size=2, phys2log=[[2, 3, 0, 1], [1, 0, 3, 2]])
    cfg = NS(initial_placement=str(path), rebalance=False, communicator=None)
    controller = NS(parallel_config=NS(enable_eplb=True, eplb_config=cfg,
        enable_elastic_ep=False, expert_placement_strategy="linear"))
    moe = NS(num_logical_experts=4, num_routed_experts=4, num_physical_experts=4,
             num_redundant_experts=0, num_moe_layers=2,
             moe_layers=[NS(layer_id=1), NS(layer_id=5)])
    monkeypatch.setattr(interfaces, "get_mixture_of_experts_model", lambda _: moe)
    monkeypatch.setattr(dist, "get_ep_group", lambda: NS(world_size=2))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    return controller, moe, initial_placement.load(str(path))


@pytest.mark.parametrize("mode", ["native", "disabled", "no_plan", "dynamic", "elastic"])
def test_upstream_takes_precedence(case, monkeypatch, mode):
    controller, moe, _ = case
    parallel = controller.parallel_config
    if mode == "native":
        moe.initial_physical_to_logical_map = object()
    if mode == "disabled":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    if mode == "no_plan":
        parallel.eplb_config.initial_placement = None
    if mode == "dynamic":
        parallel.eplb_config.rebalance = True
    if mode == "elastic":
        parallel.enable_elastic_ep = True
    model, config = object(), object()
    assert placement._register(lambda *args: args, controller, model, config) == (
        controller, model, config)


@pytest.mark.parametrize("fail", [False, True])
def test_offline_uses_core_rows_once_and_restores_hook(case, monkeypatch, fail):
    controller, moe, _ = case
    events = []

    def register(*args):
        events.append(moe.initial_physical_to_logical_map().clone())
        return True

    def transfer(model, rows, group, backend):
        assert model is moe and group.world_size == 2
        torch.testing.assert_close(rows, events[0])
        if fail:
            raise ValueError("transfer failure")

    monkeypatch.setattr(placement, "_transfer", transfer)
    if fail:
        with pytest.raises(ValueError, match="transfer failure"):
            placement._register(register, controller, moe, None)
    else:
        assert placement._register(register, controller, moe, None)
    assert len(events) == 1 and events[0].tolist() == [[1, 0, 3, 2], [2, 3, 0, 1]]
    assert not hasattr(moe, "initial_physical_to_logical_map")


@pytest.mark.parametrize("invalid", ["duplicate", "missing", "world", "layout"])
def test_plan_rejected_before_transfer(case, invalid):
    _, moe, plan = case
    if invalid == "duplicate":
        moe.moe_layers[0].layer_id = 5
    if invalid == "missing":
        moe.moe_layers[0].layer_id = 42
    if invalid == "layout":
        moe.num_physical_experts += 1
    with pytest.raises(ValueError):
        placement._plan_rows(moe, plan, 4 if invalid == "world" else 2)
