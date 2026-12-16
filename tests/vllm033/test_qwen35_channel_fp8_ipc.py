# SPDX-License-Identifier: Apache-2.0
"""Admission for Qwen3.5 target and MTP channel FP8 experts."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import qwen35_channel_fp8 as target


def _moe(tp_size, hidden, local_intermediate):
    return SimpleNamespace(
        moe_backend="aiter",
        in_dtype=torch.bfloat16,
        activation=target.MoEActivation.SILU,
        is_act_and_mul=True,
        has_bias=False,
        is_lora_enabled=False,
        num_logical_experts=256,
        experts_per_token=8,
        hidden_dim=hidden,
        intermediate_size_per_partition=local_intermediate,
        moe_parallel_config=SimpleNamespace(
            tp_size=tp_size, dp_size=1, pcp_size=1, sp_size=1,
            use_ep=False, enable_eplb=False,
        ),
    )


@pytest.mark.parametrize("tp,hidden,local_intermediate", [(1, 2048, 512), (4, 3072, 256)])
def test_admits_only_the_bound_rank_local_geometry(monkeypatch, tp, hidden, local_intermediate):
    monkeypatch.setattr(target.CompressedTensorsMoEMethod, "__init__", lambda self, moe: None)
    monkeypatch.setattr(target, "adapter_module", lambda _: SimpleNamespace(op_disabled=lambda _: False))
    method = target.Qwen35ChannelFp8Method(None, None, _moe(tp, hidden, local_intermediate))
    assert method.experts_cls is target.Qwen35ChannelFp8Experts
    assert (method.problem.experts, method.problem.k, method.problem.n1) == (
        256, hidden, 2 * local_intermediate
    )


@pytest.mark.parametrize("tp,hidden,local_intermediate,ep", [
    (2, 3072, 512, False), (4, 3072, 1024, False),
    (4, 3072, 256, True), (4, 2048, 512, False),
])
def test_rejects_other_profiles(tp, hidden, local_intermediate, ep):
    moe = _moe(tp, hidden, local_intermediate)
    moe.moe_parallel_config.use_ep = ep
    with pytest.raises(ValueError, match="supported BW1100 AITER TP profile"):
        target.Qwen35ChannelFp8Method(None, None, moe)


@pytest.mark.parametrize("problem,solution", [(target._A3B, None), (target._A10B, "triton")])
def test_queries_the_vendor_with_the_profile_layout(monkeypatch, problem, solution):
    def query(request, *, use_shuffle, solution_type):
        assert request.weight_key == problem.weight_key
        assert request.tokens == 512
        assert use_shuffle is False
        assert solution_type == solution
        return SimpleNamespace(
            vendor_config=SimpleNamespace(need_shuffle=False, need_shuffle_scale=False)
        )

    monkeypatch.setattr(target.aiter_fp8, "shared_config", query)
    target.resolve_aiter_config(problem, 512)
