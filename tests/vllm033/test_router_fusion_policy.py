# SPDX-License-Identifier: Apache-2.0
"""Master rollback must refuse binding before touching any model state."""
from importlib import import_module
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.parametrize("module,function,expected", [('hcu_vllm_das.moe.router_stagger', 'bind_router', False)])
@pytest.mark.parametrize("value", ["0", "false", "no", "off", "NO", " 0 ", " false "])
def test_master_rollback_leaves_consumers_untouched(monkeypatch, module, function, expected, value):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", value)
    # Accessing config/model attributes would fail: OFF must exit first.
    assert getattr(import_module(module), function)(object(), object()) is expected


@pytest.fixture
def routing(monkeypatch):
    from hcu_vllm_das.moe import router_stagger as binding
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router as core

    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
    monkeypatch.delenv('VLLM_MOE_ROUTING_SIMULATION_STRATEGY', raising=False)
    calls = []
    mask = [None]
    native_fused = core.fused_topk_bias
    monkeypatch.setattr(core, '_get_padding_mask', lambda n: mask[0][:n] if mask[0] is not None else None)
    def native(**kwargs):
        calls.append(('native', kwargs))
        pad = core._get_padding_mask(kwargs['gating_output'].shape[0])
        if pad is not None and len(pad) != kwargs['gating_output'].shape[0]:
            raise ValueError('native padding length mismatch')
        m = kwargs['hidden_states'].shape[0]
        return torch.zeros(m, 6), torch.zeros(m, 6, dtype=torch.int32)
    monkeypatch.setattr(core, 'fused_topk_bias', native)
    def supported(logits, bias, **kwargs):
        calls.append(('supported', kwargs))
        pad = kwargs['is_padding']
        return (logits.shape[1] == 384 and kwargs['topk'] == 6
                and (pad is None or len(pad) >= logits.shape[0]))
    def fused(logits, bias, **kwargs):
        calls.append(('fused', kwargs))
        return torch.ones(logits.shape[0], 6), torch.arange(6, dtype=torch.int32).expand(logits.shape[0], -1)
    provider = NS(supported_topk_384_k6=supported, fused_topk_bias_384_k6=fused,
                  TOPK_384_K6_CONTRACT_VERSION=2)
    monkeypatch.setattr(binding, 'optional_adapter_module', lambda name: provider if 'fused_topk' in name else None)
    router = core.FusedTopKBiasRouter(
        6, 384, torch.zeros(384), scoring_func='sqrtsoftplus',
        renormalize=False, routed_scaling_factor=2.5,
    )
    return NS(binding=binding, core=core, router=router, calls=calls, mask=mask,
              native_fused=native_fused,
              moe=NS(experts=NS(router=router)))


def _owned_host_layer(routing, monkeypatch):
    from hcu_vllm_das.models import v41_pcp as model

    cfg = NS(parallel_config=NS(tensor_parallel_size=1,
        prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=NS(hf_config=NS(hidden_size=4, rms_norm_eps=1e-6,
            hc_mult=1, hc_sinkhorn_iters=1, hc_eps=1e-6)))
    gate = NS(weight=torch.ones(1), forward=lambda x: x, _return=lambda x: (x, None))
    routing.moe.gate = gate
    projection = NS(supported=lambda x, w: True, project=lambda x, w: x + 7)
    top6 = routing.binding.optional_adapter_module('fused_topk')
    monkeypatch.setattr(routing.binding, 'optional_adapter_module',
        lambda name: top6 if 'fused_topk' in name else projection)
    monkeypatch.setattr(routing.binding, '_eligible', lambda gate: True)
    monkeypatch.setattr(routing.binding, '_eligible_bound', lambda gate: True)
    # Execute the reviewed Core constructor, doubling only allocation/device
    # leaves in its private namespace. Do not replace the constructor/binder.
    namespace = model._HOST_DECODER_INIT.__globals__
    leaves = {
        '_use_sequence_parallel': lambda cfg: False,
        '_select_dsv4_attn_cls': lambda cfg: lambda *a, **k: NS(),
        'DeepseekV4MoE': lambda *a, **k: routing.moe,
        'RMSNorm': lambda *a, **k: torch.nn.Identity(),
        'MHCPreDelayedOp': torch.nn.Identity,
        'MHCPostOp': torch.nn.Identity,
        'MonoDecodeLayer': NS(create=lambda *a: None),
    }
    for name, value in leaves.items():
        monkeypatch.setitem(namespace, name, value)
    layer = model.HcuV41HostDecoderLayer(vllm_config=cfg, prefix='layers.0')
    return layer, gate, cfg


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


@pytest.mark.parametrize('reason', ['hash', 'shape', 'sigmoid', 'feature_off', 'master_off', 'shared_slots'])
@torch.inference_mode()
def test_active_top6_keeps_exact_native_fallback(routing, monkeypatch, reason):
    assert routing.binding.bind_topk_router(routing.moe)
    logits = torch.zeros(2, 384)
    if reason == 'hash':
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
    hidden = torch.zeros(2, 4)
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


@pytest.mark.parametrize('contract', [None, 1])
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


def test_bound_provider_losing_contract_uses_saved_native(routing):
    assert routing.binding.bind_topk_router(routing.moe)
    routing.router._hcu_topk_384_k6_binding[1].TOPK_384_K6_CONTRACT_VERSION = 1
    routing.router.select_experts(torch.zeros(1, 4), torch.zeros(1, 384), torch.int32)
    assert [name for name, _ in routing.calls] == ['native']


@torch.inference_mode()
def test_packaged_host_decoder_bias_roundtrip_against_native(routing, monkeypatch):
    if (not torch.cuda.is_available() or torch.version.hip is None
            or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938'):
        pytest.skip('requires gfx938 and installed native router')
    from hcu_adapter.kernels import fused_topk_bias_384_triton as provider

    monkeypatch.setattr(routing.binding, 'optional_adapter_module',
                        lambda name: provider if 'fused_topk' in name else None)
    # Restore the real native routing leaf used for the rollback comparison.
    monkeypatch.setattr(routing.core, 'fused_topk_bias', routing.native_fused)
    layer, _, _ = _owned_host_layer(routing, monkeypatch)
    router = layer.ffn.experts.router
    router.renormalize = True
    router.e_score_correction_bias = torch.zeros(384, device='cuda')
    router.e_score_correction_bias[:6] = 1.
    logits = torch.full((2, 384), -24., device='cuda')
    logits[:, :5] = -16.
    logits[:, 5] = -14.
    hidden = torch.zeros(2, 4, device='cuda')

    def select():
        return router.select_experts(hidden, logits, torch.int32)

    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    expected_w, expected_ids = select()
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
    weights, ids = select()
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(weights, expected_w, atol=1e-5, rtol=1e-5)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_w, captured_ids = select()
    for offset in (0, 100, 378):
        logits.fill_(-24.)
        logits[:, offset:offset + 6] = -14.
        router.e_score_correction_bias.zero_()
        router.e_score_correction_bias[offset:offset + 6] = 1.
        graph.replay()
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
        expected_w, expected_ids = select()
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
        assert torch.equal(captured_ids, expected_ids)
        torch.testing.assert_close(captured_w, expected_w, atol=1e-5, rtol=1e-5)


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
