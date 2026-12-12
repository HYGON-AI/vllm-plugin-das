"""Exact DeepSeekV4 EP8 top6/clamp10 admission and public AITER dispatch contracts."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.moe import fused_moe_aiter as dispatch
from hcu_vllm_das.moe import int8_experts as experts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
)


@pytest.fixture(params=['gfx936', 'gfx938'])
def profile(monkeypatch, request):
    monkeypatch.setattr(experts, '_device_architecture', lambda *args: request.param)
    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=1, ep_size=8,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1,
        use_ep=True, all2all_backend='allgather_reducescatter', enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=256, num_logical_experts=256, num_local_experts=32,
        experts_per_token=6, hidden_dim=4096, intermediate_size=2048,
        activation=MoEActivation.SILU, device='cuda', in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.DeepseekV4, moe_backend='aiter',
        moe_parallel_config=parallel, swiglu_limit=10,
    )


def test_exact_deepseek_v4_top6_clamp10_is_admitted(profile):
    assert experts.config_rejection(profile) is None


@pytest.mark.parametrize('field,value', [
    ('swiglu_limit', 9), ('experts_per_token', 8), ('hidden_dim', 2048),
    ('num_local_experts', 16), ('has_bias', True), ('is_lora_enabled', True),
    ('swiglu_alpha', 1.2), ('in_dtype', torch.float16),
    ('routing_method', RoutingMethodType.Default),
])
def test_clamp_admission_does_not_expand_to_other_profiles(profile, field, value):
    setattr(profile, field, value)
    assert experts.config_rejection(profile) is not None


@pytest.mark.parametrize('architecture', ['gfx928', 'gfx942', None])
def test_deepseek_v4_does_not_claim_unqualified_architectures(profile, monkeypatch, architecture):
    monkeypatch.setattr(experts, '_device_architecture', lambda *args: architecture)
    assert experts.config_rejection(profile) is not None


@pytest.mark.parametrize('found,solution', [(True, 'triton'), (False, 'triton'), (True, 'asm')])
def test_clamp_uses_explicit_native_plan_or_fails_without_fallback(profile, monkeypatch, found, solution):
    calls = []
    output = object()
    selected = SimpleNamespace(solution_type=solution, config={},
                               need_shuffle=False, need_shuffle_scale=False)

    def query(*args, **kwargs):
        calls.append(('query', args, kwargs))
        return found, selected

    def execute(**kwargs):
        calls.append(('execute', kwargs))
        return output

    def forbidden(**kwargs):
        pytest.fail('A clamped request must not use the unclamped Core fallback')

    monkeypatch.setattr(dispatch, '_load_aiter_api', lambda: dispatch._AiterApi(
        quant_type_w8a8='w8a8', get_config=query, aiter_moe=execute,
    ))
    monkeypatch.setattr(dispatch, '_triton_fallback', forbidden)
    arguments = dict(
        hidden_states=SimpleNamespace(shape=(4, 4096), dtype=torch.bfloat16),
        w1=SimpleNamespace(shape=(32, 4096, 4096)),
        w2=SimpleNamespace(shape=(32, 4096, 2048)),
        topk_weights=SimpleNamespace(shape=(4, 6)), topk_ids=SimpleNamespace(shape=(4, 6)),
        moe_config=profile, activation=MoEActivation.SILU,
        expert_map=object(), output_dtype=torch.bfloat16,
        quant_config=SimpleNamespace(use_int8_w8a8=True, w1_bias=None, w2_bias=None),
    )
    if found and solution == 'triton':
        assert dispatch.apply_aiter_int8_moe(**arguments) is output
        assert calls[-1][1]['gemm1_limit'] == 10
        assert calls[-1][1]['moe_config'] is selected
        assert calls[-1][1]['expert_map'] is arguments['expert_map']
    else:
        with pytest.raises(ValueError, match='clamp10'):
            dispatch.apply_aiter_int8_moe(**arguments)
        assert len(calls) == 1
    assert calls[0][2]['spec_sol_type'] == 'triton'
