# SPDX-License-Identifier: Apache-2.0
"""Use Core's actual meta-to-IPC registration, without allocating a full model."""
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
from vllm.model_executor.models.mimo_v2 import MiMoV2Attention, MiMoV2MoE
from vllm.v1.attention.backends.triton_attn_diffkv import TritonAttentionDiffKVImpl

from hcu_vllm_das.mimo_channel_int8_activation import QUANTIZATION
from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader


def _module(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


def _entry(value):
    return NS(kind="param", rebuild=lambda device: value)


def _loader(mode="zero_copy", quant=QUANTIZATION):
    obj = IpcModelLoader.__new__(IpcModelLoader)
    obj.mode = mode
    obj._mapping_config = NS(quantization=quant)
    obj._cache_key = None
    return obj


def _moe():
    model = _module(MiMoV2MoE)
    model.gate = nn.Module()
    model.experts = nn.Module()
    model.experts.routed_experts = nn.Module()
    bias = nn.Parameter(torch.empty(256, device="meta"))
    model.gate.e_score_correction_bias = bias
    model.experts.routed_experts.e_score_correction_bias = bias
    model.experts.router = _module(GroupedTopKRouter)
    model.experts.router.e_score_correction_bias = bias
    return model


def _map_bias(model, value, mode="zero_copy", quant=QUANTIZATION):
    name = "gate.e_score_correction_bias"
    alias = "experts.routed_experts.e_score_correction_bias"
    state = NS(entries={name: _entry(value)}, aliases={alias: name})
    _loader(mode, quant)._apply_entries(model, state, 0)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
def test_mapped_grouped_topk_uses_exact_gate_bias(mode):
    model = _moe()
    bias = torch.arange(256, dtype=torch.float32)
    _map_bias(model, bias, mode)
    routed = model.experts.router.e_score_correction_bias
    assert routed is model.gate.e_score_correction_bias
    assert routed is model.experts.routed_experts.e_score_correction_bias
    assert (routed.data_ptr() == bias.data_ptr()) == (mode == "zero_copy")
    scores = torch.zeros(2, 256) + routed.unsqueeze(0)
    torch.testing.assert_close(scores, bias.expand(2, -1))


def test_other_quantizations_preserve_core_behavior():
    model = _moe()
    old = model.experts.router.e_score_correction_bias
    _map_bias(model, torch.ones(256), quant="compressed-tensors")
    assert model.experts.router.e_score_correction_bias is old


def test_missing_registered_expert_alias_is_rejected():
    entries = {"gate.e_score_correction_bias": _entry(torch.ones(256))}
    with pytest.raises(RuntimeError, match="MiMo expert bias alias"):
        _loader()._apply_entries(_moe(), NS(entries=entries, aliases={}), 0)


def test_do_not_replace_transformed_non_meta_reference():
    model = _moe()
    model.experts.router.e_score_correction_bias = nn.Parameter(torch.zeros(256), requires_grad=False)
    with pytest.raises(RuntimeError, match="MiMo router bias"):
        _map_bias(model, torch.ones(256))


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
def test_mapped_sink_is_used_by_diffkv(mode):
    module = _module(MiMoV2Attention)
    module.attention_sink_bias = nn.Parameter(torch.empty(8, device="meta"))
    module.attn = NS(impl=TritonAttentionDiffKVImpl.__new__(TritonAttentionDiffKVImpl))
    module.attn.impl.sinks = module.attention_sink_bias
    value = torch.arange(8, dtype=torch.float32)
    state = NS(entries={"attention_sink_bias": _entry(value)}, aliases={})
    _loader(mode)._apply_entries(module, state, 0)
    assert module.attn.impl.sinks is module.attention_sink_bias
    torch.testing.assert_close(module.attn.impl.sinks, value)


def test_global_attention_has_no_sink():
    module = _module(MiMoV2Attention)
    module.attention_sink_bias = None
    module.attn = NS(impl=NS(sinks=None))
    _loader()._apply_entries(module, NS(entries={}, aliases={}), 0)
    assert module.attn.impl.sinks is None


@pytest.mark.parametrize("bad", [
    torch.empty(256, device="meta"), torch.empty(255), torch.empty(256, dtype=torch.int32)
])
def test_incompatible_mapped_bias_is_rejected(bad):
    with pytest.raises(RuntimeError, match="MiMo"):
        _map_bias(_moe(), bad)


def test_missing_attention_sink_is_not_materialized_as_empty():
    module = _module(MiMoV2Attention)
    module.attention_sink_bias = nn.Parameter(torch.empty(8, device="meta"))
    module.attn = NS(impl=NS(sinks=module.attention_sink_bias))
    with pytest.raises(RuntimeError, match="MiMo"):
        _loader()._apply_entries(module, NS(entries={}, aliases={}), 0)
