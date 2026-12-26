# SPDX-License-Identifier: Apache-2.0
"""Shared owned decoder/router fixture for portable policy and HCU numerics."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from types import SimpleNamespace as NS

import pytest
import torch


def _assert_topk_binding(routing, router, provider):
    assert getattr(provider, 'TOPK_384_K6_CONTRACT_VERSION', None) == 3, \
        'Top-6 numerical coverage requires the v3 provider contract'
    binding = getattr(router, '_hcu_topk_384_k6_binding', None)
    assert binding is not None, 'Top-6 provider was not bound by the owned constructor'
    original, bound_provider = binding
    assert bound_provider is provider, 'Top-6 bound an unexpected provider'
    assert original.__self__ is router
    assert original.__func__ is routing.core.FusedTopKBiasRouter._compute_routing
    assert router._compute_routing.__func__ is routing.binding._compute_routing


class _TopKDispatchTrace:
    """Count dispatch leaves while preserving their actual calls and results."""

    def __init__(self, routing, provider, monkeypatch, *, native=None):
        self.calls = []

        def track(label, function):
            @wraps(function)
            def call(*args, **kwargs):
                self.calls.append(label)
                return function(*args, **kwargs)
            return call

        monkeypatch.setattr(routing.core, 'fused_topk_bias', track(
            'native', routing.core.fused_topk_bias if native is None else native))
        for name, label in (('supported_topk_384_k6', 'supported'),
                            ('fused_topk_bias_384_k6', 'fused')):
            monkeypatch.setattr(provider, name, track(label, getattr(provider, name)))

    @contextmanager
    def expect(self, *, native=0, fused=0, supported=None):
        start = len(self.calls)
        yield
        calls = Counter(self.calls[start:])
        assert calls['native'] == native and calls['fused'] == fused, \
            f'Top-6 dispatch mismatch: expected native={native}, fused={fused}; got {calls}'
        if supported is not None:
            assert calls['supported'] == supported, calls
        if fused:
            # The real provider may also validate internally before launching.
            assert calls['supported'] >= 1, calls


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
    adapter_lookup = binding.optional_adapter_module
    monkeypatch.setattr(core, 'get_moe_padding_mask', lambda n: mask[0][:n] if mask[0] is not None else None)
    def native(**kwargs):
        calls.append(('native', kwargs))
        pad = core.get_moe_padding_mask(kwargs['gating_output'].shape[0])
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
                  TOPK_384_K6_CONTRACT_VERSION=3)
    monkeypatch.setattr(binding, 'optional_adapter_module', lambda name: provider if 'fused_topk' in name else None)
    router = core.FusedTopKBiasRouter(
        6, 384, torch.zeros(384), scoring_func='sqrtsoftplus',
        renormalize=False, routed_scaling_factor=2.5,
    )
    return NS(binding=binding, core=core, router=router, calls=calls, mask=mask,
              native_fused=native_fused, adapter_lookup=adapter_lookup,
              moe=NS(experts=NS(router=router)))


def _owned_host_layer(routing, monkeypatch, *, use_installed=False):
    from hcu_vllm_das.models import v41_pcp as model

    cfg = NS(parallel_config=NS(tensor_parallel_size=1,
        prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=NS(hf_config=NS(hidden_size=4, rms_norm_eps=1e-6,
            hc_mult=1, hc_sinkhorn_iters=1, hc_eps=1e-6)))
    gate = NS(weight=torch.ones(1), forward=lambda x: x, _return=lambda x: (x, None))
    routing.moe.gate = gate
    if use_installed:
        # Exercise the production import path and provider name on HCU.
        monkeypatch.setattr(routing.binding, 'optional_adapter_module', routing.adapter_lookup)
    else:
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
