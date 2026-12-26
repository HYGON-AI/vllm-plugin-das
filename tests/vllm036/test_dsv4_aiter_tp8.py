# SPDX-License-Identifier: Apache-2.0
"""Core EP routing and SlimQuant storage on the BW1000 TP8 path."""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.moe import dsv4_aiter as local


def inputs():
    parallel = NS(use_ep=True, tp_size=1, dp_size=1, ep_size=8, pcp_size=1,
                  sp_size=1, ep_rank=3, enable_eplb=False, use_passthrough_all2all=False)
    moe = NS(moe_backend="aiter", max_num_tokens=16384, moe_parallel_config=parallel,
             hidden_dim=4096, intermediate_size_per_partition=2048,
             num_experts=256, num_logical_experts=256, num_local_experts=32, experts_per_token=6,
             in_dtype=torch.bfloat16, is_act_and_mul=True, activation="silu",
             is_lora_enabled=False, has_bias=False, swiglu_limit=10,
             swiglu_alpha=None, swiglu_beta=None)
    target = NS(tensor_parallel_size=8, data_parallel_size=1,
                pipeline_parallel_size=1, decode_context_parallel_size=1,
                enable_expert_parallel=True, enable_eplb=False,
                enable_elastic_ep=False, enable_dbo=False)
    return moe, NS(parallel_config=target, scheduler_config=NS(max_num_batched_tokens=16384))


def test_only_tp8_ep8(monkeypatch):
    moe, config = inputs()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert local.supported(moe, config, "gfx936")
    assert not local.supported(moe, config, "gfx938")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not local.supported(moe, config, "gfx936")


@pytest.mark.parametrize("scope,field,value", [
    ("moe", "experts_per_token", 8), ("moe", "num_local_experts", 64),
    ("moe", "moe_backend", "deep_gemm"), ("moe", "swiglu_limit", None),
    ("moe", "in_dtype", torch.float16), ("moe", "hidden_dim", 2048),
    ("moe", "intermediate_size_per_partition", 256),
    ("ep", "ep_rank", 8), ("ep", "sp_size", 8), ("ep", "dp_size", 8),
    ("ep", "tp_size", 8), ("ep", "pcp_size", 8), ("ep", "use_ep", False),
    ("ep", "use_passthrough_all2all", True), ("moe", "num_logical_experts", 128),
    ("target", "tensor_parallel_size", 1), ("target", "enable_eplb", True),
    ("target", "enable_expert_parallel", False), ("target", "enable_dbo", True),
])
def test_neighbor_rejected(scope, field, value):
    moe, config = inputs()
    obj = {"moe": moe, "ep": moe.moe_parallel_config, "target": config.parallel_config}
    setattr(obj[scope], field, value)
    assert not local.supported(moe, config, "gfx936")


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_each_route_contributes_once(interleaved, dtype):
    # The layer's map, not rank arithmetic, defines local storage order.
    ids = torch.tensor([[0, 31, 32, 95, 126, 255], [1, 8, 9, 16, 140, -1],
                        [-1] * 6], dtype=dtype)
    weights = torch.arange(1, 19).reshape(3, 6).float()
    weights[ids < 0] = float("nan")
    x = torch.ones(3, 4, dtype=torch.bfloat16)
    x[2] = float("nan")
    total = torch.zeros(3)
    order = torch.arange(256).reshape(32, 8).T if interleaved else torch.arange(256).view(8, 32)
    for owned in order:
        mapping = torch.full((256,), -1, dtype=torch.int32)
        mapping[owned] = torch.arange(32, dtype=torch.int32)
        h, w, i, active = local.local_routes(x, weights, ids, mapping)
        assert i.dtype == torch.int32 and 0 <= i.min() and i.max() < 32
        assert all(row.unique().numel() == 6 for row in i)
        assert torch.isfinite(h).all() and torch.isfinite(w).all()
        assert (h[~active.squeeze(-1)] == 0).all()
        total += (w * (owned[i.long()] + 1)).sum(-1)
    torch.testing.assert_close(total, (weights.nan_to_num() * (ids + 1)).sum(-1))


@pytest.mark.parametrize("value", [-2, 256])
def test_invalid_global_route_rejected(value):
    with pytest.raises(RuntimeError, match="global expert"):
        local.local_routes(torch.ones(1, 4), torch.ones(1, 6),
                           torch.full((1, 6), value), torch.arange(256))


@pytest.mark.parametrize("budget", [1, 16384, 16385, 32768])
def test_tp8_budget_checked_before_packing(budget, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    moe, config = inputs()
    moe.max_num_tokens = config.scheduler_config.max_num_batched_tokens = budget
    assert local.supported(moe, config, "gfx936") is (budget <= 16384)
    if budget > 16384:
        monkeypatch.setattr(local, "_device_architecture", lambda: "gfx936")
        with pytest.raises(ValueError, match="max-num-batched-tokens.*16384"):
            local.V4AiterTP8Method(moe, config)
