# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""LightOp ignores routed_scaling_factor for num_expert_group == 1.

Kimi-Linear uses the degenerate single-group configuration
(``num_expert_group=1``, ``topk_group=1``, ``routed_scaling_factor=2.446``).
On the DCU builds we tested the fused gate returns renormalized but
**unscaled** routing weights for that configuration, while
``num_expert_group > 1`` scales them correctly.  The router therefore has to
apply the scale itself for the single-group case and must not rely on the
kernel for it.
"""

import sys
from types import ModuleType

import torch

from vllm_hcu.model_executor.layers.fused_moe import router_runtime
from vllm_hcu.model_executor.layers.fused_moe.router_runtime import (
    make_hcu_grouped_topk_router,
)


def _install_fake_lightop(monkeypatch, calls, weights, ids):
    """Install a LightOp stub that reproduces the observed DCU behaviour."""

    def moe_fused_gate(
        logits,
        bias,
        num_expert_group,
        topk_group,
        top_k,
        num_fused_shared_experts,
        routed_scaling_factor,
        apply_scaling_on_output,
        **kwargs,
    ):
        calls.append(
            {
                "num_expert_group": num_expert_group,
                "routed_scaling_factor": routed_scaling_factor,
                "apply_scaling_on_output": apply_scaling_on_output,
            }
        )
        if num_expert_group == 1:
            # Observed DCU behaviour: the argument is silently ignored.
            return weights.clone(), ids.clone()
        return weights.clone() * routed_scaling_factor, ids.clone()

    lightop = ModuleType("lightop")
    lightop.__path__ = []
    moe = ModuleType("lightop.moe")
    moe.moe_fused_gate = moe_fused_gate
    lightop.moe = moe
    monkeypatch.setitem(sys.modules, "lightop", lightop)
    monkeypatch.setitem(sys.modules, "lightop.moe", moe)
    monkeypatch.setattr(router_runtime, "lightop_moe_gate_kwargs", lambda *args: {})

    from vllm_hcu.platforms import envs as henvs

    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSE_MOE_GATE", True)


class _BaseRouter:
    """Fails the test if the official router fallback is taken."""

    def _compute_routing(self, *args, **kwargs):
        raise AssertionError("LightOp path must not fall back to the official router")


def _make_router(num_expert_group, routed_scaling_factor, top_k=2):
    router = make_hcu_grouped_topk_router(_BaseRouter)()
    router.num_expert_group = num_expert_group
    router.topk_group = 1
    router.top_k = top_k
    router.e_score_correction_bias = torch.zeros(8)
    router.routed_scaling_factor = routed_scaling_factor
    router.scoring_func = "sigmoid"
    router.renormalize = True
    return router


def test_single_group_router_applies_scale_once(monkeypatch):
    calls = []
    weights = torch.tensor([[0.25, 0.75], [0.4, 0.6]])
    ids = torch.tensor([[0, 1], [2, 3]])
    _install_fake_lightop(monkeypatch, calls, weights, ids)

    router = _make_router(num_expert_group=1, routed_scaling_factor=2.446)
    out_weights, out_ids = router._compute_routing(
        None, torch.ones((2, 8)), None
    )

    assert calls[0]["routed_scaling_factor"] == 1.0
    assert calls[0]["apply_scaling_on_output"] is False
    torch.testing.assert_close(out_weights, weights * 2.446)
    torch.testing.assert_close(out_ids, ids)


def test_multi_group_router_keeps_kernel_scaling(monkeypatch):
    calls = []
    weights = torch.tensor([[0.25, 0.75]])
    ids = torch.tensor([[0, 1]])
    _install_fake_lightop(monkeypatch, calls, weights, ids)

    # 8 experts must be strictly more than the number of groups, otherwise
    # `valid_grouping` in router_runtime falls back to the official router.
    router = _make_router(num_expert_group=2, routed_scaling_factor=2.446)
    out_weights, out_ids = router._compute_routing(
        None, torch.ones((1, 8)), None
    )

    # Existing multi-group behaviour must stay untouched: the kernel keeps
    # receiving the effective scale and applies it internally.
    assert calls[0]["num_expert_group"] == 2
    assert calls[0]["routed_scaling_factor"] == 2.446
    assert calls[0]["apply_scaling_on_output"] is True
    torch.testing.assert_close(out_weights, weights * 2.446)
    torch.testing.assert_close(out_ids, ids)


def test_single_group_router_with_unit_scale_is_noop(monkeypatch):
    calls = []
    weights = torch.tensor([[0.5, 0.5]])
    ids = torch.tensor([[0, 1]])
    _install_fake_lightop(monkeypatch, calls, weights, ids)

    router = _make_router(num_expert_group=1, routed_scaling_factor=1.0)
    out_weights, _ = router._compute_routing(None, torch.ones((1, 8)), None)

    assert calls[0]["routed_scaling_factor"] == 1.0
    assert calls[0]["apply_scaling_on_output"] is False
    torch.testing.assert_close(out_weights, weights)
