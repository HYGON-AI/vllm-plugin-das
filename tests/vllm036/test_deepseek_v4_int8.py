"""Exact DeepSeekV4 EP8 top6/clamp10 admission and public AITER dispatch contracts."""

from types import SimpleNamespace
from pathlib import Path
import runpy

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


def test_v4_uses_same_uniform_shard_contract_as_v3(profile):
    profile.moe_parallel_config.ep_size = 4
    profile.num_local_experts = 64
    profile.experts_per_token = 8
    profile.swiglu_limit = 7.5
    profile.routing_method = RoutingMethodType.Default
    assert experts.config_rejection(profile) is None


@pytest.mark.parametrize('field,value', [
    ('swiglu_limit', float('inf')), ('experts_per_token', 257), ('hidden_dim', 2048),
    ('num_local_experts', 16), ('has_bias', True), ('is_lora_enabled', True),
    ('swiglu_alpha', 1.2), ('in_dtype', torch.float16),
    ('swiglu_limit', float('nan')),
    ('swiglu_beta', 0.0), ('activation_situ_beta', 1.0),
    ('activation_situ_linear_beta', 1.0), ('apply_router_weight_on_input', True),
    ('aiter_fmoe_shared_expert_enabled', True), ('elastic_ep_max_dp_size', 2),
    ('intermediate_pad', 128), ('tp_shard_with_padding', True),
])
def test_clamp_rejects_invalid_contracts(profile, field, value):
    setattr(profile, field, value)
    assert experts.config_rejection(profile) is not None


@pytest.mark.parametrize('architecture', ['gfx928', 'gfx942', None])
def test_deepseek_v4_does_not_claim_unqualified_architectures(profile, monkeypatch, architecture):
    monkeypatch.setattr(experts, '_device_architecture', lambda *args: architecture)
    assert experts.config_rejection(profile) is not None


@pytest.mark.parametrize('field,value', [
    ('use_ep', False), ('ep_size', 2), ('tp_size', 2), ('dp_size', 2),
    ('pcp_size', 2), ('enable_eplb', True), ('all2all_backend', 'deepep_low_latency'),
])
def test_clamp_rejects_unqualified_parallel_configs(profile, field, value):
    setattr(profile.moe_parallel_config, field, value)
    assert experts.config_rejection(profile) is not None


@pytest.mark.parametrize('found,solution,layout', [
    (True, 'triton', None), (False, 'triton', None), (False, None, None),
    (True, 'asm', None), (True, 'ck', None), (True, 'moe_c', None),
    (True, 'triton', 'need_shuffle'), (True, 'triton', 'need_shuffle_scale'),
])
def test_clamp_uses_explicit_native_plan_or_fails_without_fallback(profile, monkeypatch, found, solution, layout):
    calls = []
    output = object()
    selected = SimpleNamespace(solution_type=solution, config={},
                               need_shuffle=False, need_shuffle_scale=False)
    if layout is not None:
        setattr(selected, layout, True)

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
    if found and solution == 'triton' and layout is None:
        assert dispatch.apply_aiter_int8_moe(**arguments) is output
        assert calls[-1][1]['gemm1_limit'] == 10
        for request in (dict(asm_only=True), dict(required_vendor_solution='asm')):
            with pytest.raises(ValueError, match='clamp'):
                dispatch.apply_aiter_int8_moe(**arguments, **request)
        assert calls[-1][1]['moe_config'] is selected
        assert calls[-1][1]['expert_map'] is arguments['expert_map']
    else:
        with pytest.raises(ValueError, match='clamp'):
            dispatch.apply_aiter_int8_moe(**arguments)
        assert len(calls) == 1
    assert calls[0][2]['spec_sol_type'] == 'triton'


@pytest.mark.parametrize('scale_index,axis', [(0, 0), (0, 1), (1, 0), (1, 1), (None, None)])
def test_nonuniform_reference_detects_scale_broadcasts_and_missing_clamp(scale_index, axis):
    reference = runpy.run_path(str(Path(__file__).with_name('_deepseek_v4_int8_device.py')))[
        '_nonuniform_reference']
    expert_axis = torch.arange(4)[:, None]
    channel_axis = torch.arange(4096)[None, :]
    scale1 = (2.0 ** ((expert_axis + channel_axis) % 4) / 16).unsqueeze(-1)
    scale2 = (2.0 ** ((expert_axis + channel_axis) % 4) / 64).unsqueeze(-1)
    hidden = torch.zeros((16, 4096), dtype=torch.bfloat16)
    hidden[:, 0] = torch.where(torch.arange(16) % 3 == 0, -32, 32)
    hidden[:, 1] = torch.where(torch.arange(16) % 2 == 0, -32, 32)
    ids = torch.arange(16 * 6).reshape(16, 6) % 4
    routing = torch.tensor([.5, .25, .125, .0625, .03125, .03125]).expand(16, 6)
    coefficients = 2 ** torch.arange(4)
    expert_map = torch.arange(4)
    expected = reference(hidden, ids, routing, coefficients, scale1, scale2, expert_map)
    scales = [scale1, scale2]
    if scale_index is not None:
        scale = scales[scale_index]
        scales[scale_index] = scale.narrow(axis, 0, 1).expand_as(scale)
    incorrect = reference(hidden, ids, routing, coefficients, *scales, expert_map,
                          clamp=scale_index is not None)
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    assert torch.isfinite(incorrect).all()
    assert not torch.allclose(incorrect, expected, rtol=0.02, atol=0.02)
    assert (incorrect.float() - expected.float()).norm() / expected.float().norm() > 0.02


@pytest.mark.parametrize('value', [0.0, 0.001, float('nan')])
def test_all_nonlocal_routes_require_exact_zero_output(value):
    assert_numerics = runpy.run_path(str(Path(__file__).with_name('_deepseek_v4_int8_device.py')))[
        '_assert_numerics']
    expected = torch.ones((2, 4096), dtype=torch.bfloat16)
    expected[1].zero_()
    actual = expected.clone()
    actual[1].fill_(value)
    ids = torch.tensor([[0, 1], [1, 1]])
    expert_map = torch.tensor([0, -1])
    if value == 0:
        assert_numerics(actual, expected, 'nonuniform', ids, expert_map)
    else:
        with pytest.raises(AssertionError):
            assert_numerics(actual, expected, 'nonuniform', ids, expert_map)


@pytest.mark.parametrize('variant', ['clamp', 'nonuniform'])
def test_truncated_local_expert_ids_fail_numerics(variant):
    helper = runpy.run_path(str(Path(__file__).with_name('_deepseek_v4_int8_device.py')))
    coefficients = helper['_expert_coefficients']('cpu', 32)
    assert len(coefficients.unique(dim=0)) == 32
    expert_map = torch.arange(33)
    expert_map[-1] = -1
    ids = torch.arange(32 * 6).reshape(32, 6) % 32
    ids[:, -1] = 32
    weights = torch.tensor([.5, .25, .125, .0625, .03125, .03125]).expand_as(ids)
    hidden = torch.full((32, 4096), 32, dtype=torch.bfloat16)
    scales = (2.0 ** ((torch.arange(32)[:, None] + torch.arange(4096)) % 4)).unsqueeze(-1)

    def reference(mapping):
        if variant == 'clamp':
            return helper['_clamp_reference'](ids, weights, coefficients, mapping, torch.ones(32), 10)
        return helper['_nonuniform_reference'](
            hidden, ids, weights, coefficients, scales / 16, scales / 64, mapping,
        )

    truncated = torch.where(expert_map < 0, -1, expert_map % 4)
    with pytest.raises(AssertionError):
        helper['_assert_numerics'](reference(truncated), reference(expert_map), variant, ids, expert_map)
