"""GLM-5.3 Flash TP8 must preserve the SwiGLU limit on public AITER."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
)

from hcu_vllm_das.moe import fused_moe_aiter as dispatch
from hcu_vllm_das.moe import int8_experts as experts


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.setattr(experts, '_device_architecture', lambda *args: 'gfx936')
    return FusedMoEConfig(
        num_experts=288, num_logical_experts=288, num_local_experts=288,
        experts_per_token=8, hidden_dim=4096, intermediate_size=2048,
        activation=MoEActivation.SILU, device='cuda', in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.DeepSeekV3, moe_backend='aiter',
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=8, tp_rank=7, pcp_size=1, pcp_rank=0, dp_size=1, dp_rank=0,
            ep_size=1, ep_rank=0, sp_size=1, use_ep=False,
            all2all_backend='allgather_reducescatter', enable_eplb=False,
        ),
        swiglu_limit=10,
    )


@pytest.mark.parametrize('field,value', [
    ('num_experts', 256), ('num_local_experts', 36), ('num_logical_experts', 280),
    ('hidden_dim', 3072), ('intermediate_size_per_partition', 512),
    ('experts_per_token', 6), ('swiglu_limit', 9), ('moe_backend', 'auto'),
    ('routing_method', RoutingMethodType.MiniMax2), ('in_dtype', torch.float16),
    ('swiglu_alpha', 1), ('activation_situ_beta', 1),
])
def test_unsupported_variants(profile, field, value):
    setattr(profile, field, value)
    assert experts.config_rejection(profile)


@pytest.mark.parametrize('field,value', [
    ('tp_rank', 8), ('tp_size', 4), ('use_ep', True), ('ep_size', 8),
    ('pcp_size', 2), ('enable_eplb', True), ('dp_size', 2),
])
def test_unsupported_parallel(profile, field, value):
    setattr(profile.moe_parallel_config, field, value)
    assert experts.config_rejection(profile)


def test_wrong_architecture(profile, monkeypatch):
    monkeypatch.setattr(experts, '_device_architecture', lambda: 'gfx938')
    assert experts.config_rejection(profile)


@pytest.mark.parametrize('plan', ['triton', 'asm', 'missing', 'shuffle'])
def test_tp8_clamped_apply(profile, monkeypatch, plan):
    assert experts.config_rejection(profile) is None
    calls = []
    output = torch.empty((3, 4096), device='meta', dtype=torch.bfloat16)

    def query(*args, **kwargs):
        assert args[:6] == (3, 288, 512, 4096, 4096, 8)
        assert kwargs['spec_sol_type'] == 'triton'
        return plan != 'missing', SimpleNamespace(
            solution_type='asm' if plan == 'asm' else 'triton',
            need_shuffle=plan == 'shuffle', need_shuffle_scale=False, config={},
        )

    def execute(**kwargs):
        calls.append(kwargs)
        return output

    monkeypatch.setattr(experts, '_require_active', lambda: 'gfx936')
    monkeypatch.setattr(dispatch, '_load_aiter_api', lambda: dispatch._AiterApi(
        quant_type_w8a8='w8a8', get_config=query, aiter_moe=execute,
    ))
    monkeypatch.setattr(dispatch, '_triton_fallback', lambda **kw: pytest.fail('lost clamp'))
    expert = SimpleNamespace(
        moe_config=profile, required_vendor_solution=None, _triton_fallback=None,
        quant_config=SimpleNamespace(use_int8_w8a8=True, per_act_token_quant=True),
    )
    args = (
        expert, output, output.clone(),
        torch.empty((288, 512, 4096), device='meta', dtype=torch.int8),
        torch.empty((288, 4096, 256), device='meta', dtype=torch.int8),
        torch.empty((3, 8), device='meta'), torch.empty((3, 8), device='meta', dtype=torch.int32),
        MoEActivation.SILU, 288, None, None, None, None, None, None, False,
    )
    if plan != 'triton':
        with pytest.raises(ValueError, match='clamp10'):
            experts.HcuAiterInt8Experts.apply(*args)
        assert not calls
        return
    experts.HcuAiterInt8Experts.apply(*args)
    assert len(calls) == 1
    assert calls[0]['gemm1_limit'] == 10
    assert calls[0]['expert_map'] is None
    assert calls[0]['routed_scaling_factor'] == 1.0
