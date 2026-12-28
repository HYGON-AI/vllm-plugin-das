# SPDX-License-Identifier: Apache-2.0
"""Portable instance-owned router admission, padding and rollback contracts."""
from importlib import import_module

import pytest
import torch

from tests.fixtures.v41_router_fusion import (
    _assert_topk_binding, _owned_host_layer, _TopKDispatchTrace, routing,
)


@pytest.mark.parametrize("module,function,expected", [('hcu_vllm_das.moe.router_stagger', 'bind_router', False)])
@pytest.mark.parametrize("value", ["0", "false", "no", "off", "NO", " 0 ", " false "])
def test_master_rollback_leaves_consumers_untouched(monkeypatch, module, function, expected, value):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", value)
    # Accessing config/model attributes would fail: OFF must exit first.
    assert getattr(import_module(module), function)(object(), object()) is expected


@torch.inference_mode()
def test_owned_host_constructor_installs_live_projection_and_top6(routing, monkeypatch):
    original = routing.core.FusedTopKBiasRouter._compute_routing
    layer, gate, cfg = _owned_host_layer(routing, monkeypatch)
    assert layer.ffn is routing.moe
    assert getattr(gate, '_hcu_stagger_router_binding', None) is not None
    assert getattr(routing.router, '_hcu_topk_384_k6_binding', None) is not None
    assert routing.binding.bind_router(cfg, layer.ffn)
    assert torch.equal(gate.forward(torch.zeros(2))[0], torch.full((2,), 7.))
    weights, ids = routing.router.select_experts(torch.zeros(2, 4), torch.zeros(2, 384), torch.int32)
    assert torch.equal(weights, torch.ones(2, 6))
    assert torch.equal(ids[0], torch.arange(6))
    assert routing.core.FusedTopKBiasRouter._compute_routing is original
    options = [opts for name, opts in routing.calls if name == 'fused'][0]
    assert options['scoring_func'] == 'sqrtsoftplus'
    assert options['routed_scaling_factor'] == 2.5
    assert options['renormalize'] is False


@torch.inference_mode()
def test_dispatch_coverage_counts_preserve_the_routing_leaves(routing, monkeypatch):
    provider = routing.binding.optional_adapter_module('fused_topk')
    layer, _, _ = _owned_host_layer(routing, monkeypatch)
    _assert_topk_binding(routing, layer.ffn.experts.router, provider)
    trace = _TopKDispatchTrace(routing, provider, monkeypatch)
    hidden, logits = torch.zeros(2, 4), torch.zeros(2, 384)
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    with trace.expect(native=1, supported=0):
        native_w, _ = routing.router.select_experts(hidden, logits, torch.int32)
    assert torch.equal(native_w, torch.zeros(2, 6))
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
    with trace.expect(fused=1):
        fused_w, _ = routing.router.select_experts(hidden, logits, torch.int32)
    assert torch.equal(fused_w, torch.ones(2, 6))
    assert [name for name, _ in routing.calls] == ['native', 'supported', 'fused']


@pytest.mark.parametrize('defect', ['old_contract', 'unbound', 'unsupported'])
@torch.inference_mode()
def test_numerical_coverage_rejects_native_only_controls(routing, monkeypatch, defect):
    provider = routing.binding.optional_adapter_module('fused_topk')
    if defect == 'old_contract':
        provider.TOPK_384_K6_CONTRACT_VERSION = 1
        assert not routing.binding.bind_topk_router(routing.moe)
        with pytest.raises(AssertionError, match='v3 provider contract'):
            _assert_topk_binding(routing, routing.router, provider)
    elif defect == 'unbound':
        with pytest.raises(AssertionError, match='not bound'):
            _assert_topk_binding(routing, routing.router, provider)
    else:
        assert routing.binding.bind_topk_router(routing.moe)
        monkeypatch.setattr(provider, 'supported_topk_384_k6', lambda *a, **k: False)
        trace = _TopKDispatchTrace(routing, provider, monkeypatch)
        hidden, logits = torch.zeros(2, 4), torch.zeros(2, 384)
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
        with trace.expect(native=1, supported=0):
            expected_w, expected_ids = routing.router.select_experts(hidden, logits, torch.int32)
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
        with pytest.raises(AssertionError, match='Top-6 dispatch mismatch'):
            with trace.expect(fused=1):
                weights, ids = routing.router.select_experts(hidden, logits, torch.int32)
        # Output parity alone would falsely qualify this native-only execution.
        assert torch.equal(weights, expected_w) and torch.equal(ids, expected_ids)
        assert [name for name, _ in routing.calls] == ['native', 'native']


@pytest.mark.parametrize('reason', [
    'hash', 'shape', 'sigmoid', 'feature_off', 'master_off', 'shared_slots',
    'hidden_rank', 'hidden_device', 'hidden_rows',
])
@torch.inference_mode()
def test_active_top6_keeps_exact_native_fallback(routing, monkeypatch, reason):
    assert routing.binding.bind_topk_router(routing.moe)
    logits = torch.zeros(2, 384)
    hidden = torch.zeros(2, 4)
    if reason == 'hidden_rank':
        hidden = torch.zeros(2, 1, 4)
    elif reason == 'hidden_device':
        hidden = torch.empty(2, 4, device='meta')
    elif reason == 'hidden_rows':
        hidden = torch.zeros(3, 4)
    elif reason == 'hash':
        routing.router._hash_indices_table = torch.zeros(1, 6, dtype=torch.int32)
    elif reason == 'shape':
        logits = torch.zeros(2, 383)
    elif reason == 'sigmoid':
        routing.router.scoring_func = 'sigmoid'
    elif reason == 'feature_off':
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    elif reason == 'master_off':
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    else:
        routing.router.num_fused_shared_experts = 1
    token_ids = torch.tensor([11, 12])
    routing.router.select_experts(hidden, logits, torch.int64, input_ids=token_ids)
    assert not any(name == 'fused' for name, _ in routing.calls)
    native = [kwargs for name, kwargs in routing.calls if name == 'native'][0]
    assert native['hidden_states'] is hidden and native['gating_output'] is logits
    assert native['input_tokens'] is token_ids and native['indices_type'] == torch.int64


def test_missing_adapter_keeps_router_unmodified(routing, monkeypatch):
    original = routing.router._compute_routing
    monkeypatch.setattr(routing.binding, 'optional_adapter_module', lambda name: None)
    assert not routing.binding.bind_topk_router(routing.moe)
    assert routing.router._compute_routing == original


@pytest.mark.parametrize('contract', [None, 1, 2])
def test_old_provider_cannot_install_default_enabled_top6(routing, monkeypatch, contract):
    provider = routing.binding.optional_adapter_module('fused_topk')
    if contract is None:
        del provider.TOPK_384_K6_CONTRACT_VERSION
    else:
        provider.TOPK_384_K6_CONTRACT_VERSION = contract
    monkeypatch.delenv('HCU_VLLM_TOPK_384_K6')
    original = routing.router._compute_routing
    assert not routing.binding.bind_topk_router(routing.moe)
    assert routing.router._compute_routing == original
    routing.router.select_experts(torch.zeros(1, 4), torch.zeros(1, 384), torch.int32)
    assert [name for name, _ in routing.calls] == ['native']


@pytest.mark.parametrize('version', [1, 2])
def test_bound_provider_losing_contract_uses_saved_native(routing, version):
    assert routing.binding.bind_topk_router(routing.moe)
    routing.router._hcu_topk_384_k6_binding[1].TOPK_384_K6_CONTRACT_VERSION = version
    routing.router.select_experts(torch.zeros(1, 4), torch.zeros(1, 384), torch.int32)
    assert [name for name, _ in routing.calls] == ['native']


@pytest.mark.parametrize('name', ['supported_topk_384_k6', 'fused_topk_bias_384_k6'])
@pytest.mark.parametrize('after_binding', [False, True])
def test_incomplete_provider_preserves_native_routing(routing, name, after_binding):
    provider = routing.binding.optional_adapter_module('fused_topk')
    if after_binding:
        assert routing.binding.bind_topk_router(routing.moe)
    setattr(provider, name, None)
    if not after_binding:
        assert not routing.binding.bind_topk_router(routing.moe)
    routing.router.select_experts(torch.zeros(1, 4), torch.zeros(1, 384), torch.int32)
    assert [name for name, _ in routing.calls] == ['native']


@pytest.mark.parametrize('name', ['e_score_correction_bias', 'bias_vl'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_non_fp32_bias_keeps_core_validation(routing, name, dtype):
    assert routing.binding.bind_topk_router(routing.moe)
    setattr(routing.router, name, torch.zeros(384, dtype=dtype))
    routing.router.image_sentinel_lo = 1000
    routing.router.select_experts(torch.zeros(1, 4), torch.zeros(1, 384), torch.int32,
                                  input_ids=torch.tensor([1001]))
    assert [name for name, _ in routing.calls] == ['native']
    assert routing.calls[0][1][name].dtype == dtype


@pytest.mark.parametrize('length', [0, 1, 2, 4])
@torch.inference_mode()
def test_active_padding_preserves_short_mask_rejection(routing, length):
    routing.mask[0] = torch.ones(length, dtype=torch.bool)
    assert routing.binding.bind_topk_router(routing.moe)
    call = lambda: routing.router.select_experts(torch.zeros(2, 4), torch.zeros(2, 384), torch.int32)
    if length < 2:
        with pytest.raises(ValueError, match='native padding length mismatch'):
            call()
        assert not any(name == 'fused' for name, _ in routing.calls)
        assert len(routing.calls[0][1]['is_padding']) == length
    else:
        call()
        fused = [kwargs for name, kwargs in routing.calls if name == 'fused'][0]
        assert torch.equal(fused['is_padding'], routing.mask[0][:2])
