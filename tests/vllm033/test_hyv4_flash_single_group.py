# SPDX-License-Identifier: Apache-2.0
"""Compare expert IDs and weights with Core, including ties and padding."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import single_group as route
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import grouped_topk


@pytest.mark.parametrize("experts,k", [(32, 3), (80, 8), (512, 16)])
@pytest.mark.parametrize("sorted_ids", [False, True])
@pytest.mark.parametrize("normalize,scale", [(False, 1.0), (True, 3.998)])
def test_single_group_selection(experts, k, sorted_ids, normalize, scale):
    gen = torch.Generator().manual_seed(1303)
    x = torch.randn(31, experts, generator=gen)
    x[:2].zero_()
    x[2, :k + 1] = 15
    bias = torch.randn(experts, generator=gen) * 0.01
    bias[:k + 1].zero_()
    expected = getattr(grouped_topk, "_torchdynamo_orig_callable", grouped_topk)
    select = getattr(route._select, "_torchdynamo_orig_callable", route._select)
    with patch.object(route.envs, "VLLM_BATCH_INVARIANT", sorted_ids), patch.object(
        route.envs, "VLLM_USE_FUSED_MOE_GROUPED_TOPK", False
    ):
        ref = expected(x, x, k, normalize, 1, 1, "sigmoid", scale, bias)
        actual = select(x, bias, k, normalize, scale, sorted_ids)
    for a, b in zip(ref, actual):
        assert a.dtype == b.dtype and torch.equal(a, b)


def test_padding():
    r = SimpleNamespace(e_score_correction_bias=torch.zeros(8), top_k=2,
                        renormalize=True, routed_scaling_factor=1., skip_padding=True)
    x = torch.zeros(3, 8)
    context = SimpleNamespace(is_padding=torch.tensor([False, True, False, True]))
    select = getattr(route._select, "_torchdynamo_orig_callable", route._select)
    with patch.object(route, "_select", select), patch.object(
        route.envs, "VLLM_MOE_SKIP_PADDING", True
    ), patch.object(route, "is_forward_context_available", return_value=True), patch.object(
        route, "get_forward_context", return_value=context
    ):
        w, ids = route._route(r, x, x, None)
    assert torch.equal(w.sum(-1), torch.tensor([1., 0., 1.]))
    assert (ids[1] == -1).all() and (ids[::2] >= 0).all()
