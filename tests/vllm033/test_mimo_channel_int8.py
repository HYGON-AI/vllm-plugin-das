# SPDX-License-Identifier: Apache-2.0
"""MiMo-V2-Flash Channel INT8 IPC admission and raw expert restoration."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from hcu_vllm_das.quantization import mimo_channel_int8 as provider


def _checkpoint():
    return SimpleNamespace(
        model_type="mimo_v2_flash", architectures=["MiMoV2FlashForCausalLM"],
        hidden_size=4096, num_hidden_layers=48, n_routed_experts=256,
        moe_intermediate_size=2048, num_experts_per_tok=8,
    )


@pytest.mark.parametrize("draft", [True, False])
def test_explicit_selection_only(draft):
    cfg = _checkpoint()
    if draft:
        cfg.model_type = "mimo_v2_mtp"
        cfg.num_hidden_layers = 0
        cfg.architectures = ["MiMoV2MTPModel"]
    q = {"format": "int-quantized", "quant_method": "compressed-tensors"}
    select = provider.MiMoChannelInt8Config.override_quantization_method
    assert select(q, None, hf_config=cfg) is None
    assert select(q, "compressed-tensors", hf_config=cfg) is None
    assert select(q, provider.QUANTIZATION, hf_config=cfg) == provider.QUANTIZATION
    with pytest.raises(ValueError, match="MiMo"):
        select(dict(q, format="float-quantized"), provider.QUANTIZATION, hf_config=cfg)
    cfg.hidden_size = 8192
    with pytest.raises(ValueError, match="MiMo"):
        select(q, provider.QUANTIZATION, hf_config=cfg)


def _layer():
    parallel = SimpleNamespace(
        use_ep=True, ep_size=8, ep_rank=7, tp_size=1, dp_size=1, pcp_size=1,
        sp_size=1, enable_eplb=False, all2all_backend="allgather_reducescatter",
        is_sequence_parallel=False, use_passthrough_all2all=False,
    )
    moe = SimpleNamespace(
        moe_parallel_config=parallel, moe_backend="aiter", in_dtype=torch.bfloat16,
        num_experts=256, num_logical_experts=256, num_local_experts=32,
        hidden_dim=4096, intermediate_size_per_partition=2048, experts_per_token=8,
    )
    return SimpleNamespace(
        moe_config=moe, ckpt_gate_proj_name="gate_proj",
        ckpt_up_proj_name="up_proj", ckpt_down_proj_name="down_proj",
    )


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(provider, "RoutedExperts", SimpleNamespace)
    monkeypatch.setattr(provider.int8_experts, "_device_architecture", lambda: "gfx936")
    cfg = object.__new__(provider.MiMoChannelInt8Config)
    cfg.kv_cache_scheme = None
    w = QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True)
    a = QuantizationArgs(
        num_bits=8, type="int", strategy="token", dynamic=True, symmetric=True,
    )
    scheme = dict(weights=w, input_activations=a, format="int-quantized")
    cfg._add_fused_moe_to_target_scheme_map = Mock()
    cfg.get_scheme_dict = Mock(return_value=scheme)
    return cfg


@pytest.mark.parametrize("field,value", [
    ("moe_backend", "auto"), ("in_dtype", torch.float16), ("num_experts", 512),
    ("num_logical_experts", 128), ("num_local_experts", 64), ("hidden_dim", 3072),
    ("intermediate_size_per_partition", 1536), ("experts_per_token", 6),
    ("ep_rank", 8), ("ep_rank", -1), ("use_ep", False), ("ep_size", 4),
    ("dp_size", 2), ("tp_size", 2), ("pcp_size", 2), ("sp_size", 2),
    ("enable_eplb", True), ("all2all_backend", "deepep_high_throughput"),
    ("is_sequence_parallel", True), ("use_passthrough_all2all", True),
])
def test_reject_wrong_geometry_before_provider(config, field, value):
    layer = _layer()
    m = layer.moe_config
    setattr(m if hasattr(m, field) else m.moe_parallel_config, field, value)
    with pytest.raises(ValueError, match="EP8"):
        config.get_quant_method(layer, "model.layers.12.mlp.experts")
    config.get_scheme_dict.assert_not_called()


def test_reject_unqualified_architecture(config, monkeypatch):
    monkeypatch.setattr(provider.int8_experts, "_device_architecture", lambda: "gfx938")
    with pytest.raises(ValueError, match="EP8"):
        config.get_quant_method(_layer(), "model.layers.12.mlp.experts")


def test_reject_ignored_last_expert(config):
    config.get_scheme_dict.side_effect = lambda layer, key: (
        None if key.endswith(".255.down_proj") else config.get_scheme_dict.return_value
    )
    with pytest.raises(ValueError, match="uniform"):
        config.get_quant_method(_layer(), "model.layers.12.mlp.experts")


def test_preserve_normal_provider_fallback(config, monkeypatch):
    method = Mock()
    monkeypatch.setattr(provider, "ChannelInt8IpcMoEMethod", method)
    layer = _layer()
    key = "model.layers.12.mlp.experts"
    assert config.get_quant_method(layer, key) is method.return_value
    scheme = config.get_scheme_dict.return_value
    method.assert_called_once_with(
        scheme["weights"], scheme["input_activations"], layer.moe_config, key,
        vendor_solution=None,
    )


def test_checkpoint_expert_mapping(monkeypatch):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8,
    )
    from vllm.model_executor.model_loader.weight_cache.protocol import check_ipc_quant_support

    quant = dict(type="int", num_bits=8, symmetric=True)
    group = {
        "targets": ["Linear"],
        "weights": dict(quant, dynamic=False, strategy="channel"),
        "input_activations": dict(quant, dynamic=True, strategy="token"),
    }
    cfg = provider.MiMoChannelInt8Config.from_config({
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "ignore": ["re:^(?!.*mlp.experts).*"],
        "config_groups": {"group_0": group},
    })
    layer = object.__new__(provider.RoutedExperts)
    torch.nn.Module.__init__(layer)
    for k, v in vars(_layer()).items():
        setattr(layer, k, v)
    monkeypatch.setattr(provider.int8_experts, "_device_architecture", lambda: "gfx936")
    monkeypatch.setattr(
        compressed_tensors_moe_w8a8_int8, "select_int8_moe_backend",
        lambda **kw: (None, provider.int8_experts.HcuAiterInt8Experts),
    )
    layer.quant_method = cfg.get_quant_method(layer, "model.layers.14.mlp.experts")
    assert type(layer.quant_method) is provider.ChannelInt8IpcMoEMethod
    assert layer.quant_method.vendor_solution is None
    check_ipc_quant_support(layer)
    cfg.ignore.append("model.layers.14.mlp.experts.255.down_proj")
    with pytest.raises(ValueError, match="uniform"):
        cfg.get_quant_method(layer, "model.layers.14.mlp.experts")


def test_no_dense_quantization(config, monkeypatch):
    dense = object.__new__(provider.CompressedTensorsLinearMethod)
    monkeypatch.setattr(
        provider.CompressedTensorsConfig, "get_quant_method", lambda *args: dense,
    )
    with pytest.raises(ValueError, match="unquantized dense"):
        config.get_quant_method(torch.nn.Module(), "model.layers.2.self_attn.q_proj")
