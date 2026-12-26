# SPDX-License-Identifier: Apache-2.0
"""Packed channel INT4 is expanded once without rescaling or requantization."""
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import channel_w4a8 as provider


def test_signed_codes_and_expert_order():
    # Low nibble first, CT unsigned storage offset 8, including both extremes.
    packed = torch.tensor([[[0x76543210, -0x01234568]], [[-1, 0]]], dtype=torch.int32)
    expected = torch.tensor(
        [[list(range(-8, 8))], [[7] * 8 + [-8] * 8]], dtype=torch.int8,
    )
    assert torch.equal(provider.expand_codes(packed), expected)
    with pytest.raises(ValueError):
        provider.expand_codes(packed.float())


@pytest.mark.parametrize("kind,bits", [("int", 8), ("float", 8), ("float", 4)])
def test_other_formats_remain_upstream(monkeypatch, kind, bits):
    monkeypatch.setattr(provider, "_is_hcu", lambda: True)
    group = {
        "weights": {"type": kind, "num_bits": bits, "strategy": "channel"},
        "input_activations": {"type": "int", "num_bits": 8, "strategy": "token", "dynamic": True},
    }
    cfg = {"quant_method": "compressed-tensors", "format": "pack-quantized",
           "config_groups": {"experts": group}}
    override = provider.ChannelW4A8Config.override_quantization_method
    assert override(cfg, None, SimpleNamespace()) is None
    group["weights"].update(type="int", num_bits=4)
    assert override(cfg, "awq", SimpleNamespace()) is None
    for model in ("hy_v4", "deepseek_v41"):
        assert override(cfg, None, SimpleNamespace(model_type=model)) is None


@pytest.mark.parametrize("backend", ["auto", "aiter", "deep_gemm"])
def test_public_moe_backend_owns_packing(monkeypatch, backend):
    from hcu_vllm_das.quantization import ct_w4a8

    scheme = {"weights": object(), "input_activations": object()}
    moe = SimpleNamespace(moe_backend=backend)
    monkeypatch.setattr(ct_w4a8, "make_packed_method", lambda *args: ("packed", *args))
    monkeypatch.setattr(provider, "ChannelW4A8Method", lambda *args: ("int8", *args))
    method = provider.channel_moe_method(scheme, moe, "model.mlp.experts")
    if backend == "deep_gemm":
        assert method == ("packed", scheme, moe)
    else:
        assert method == ("int8", scheme["weights"], scheme["input_activations"],
                          moe, "model.mlp.experts")


def test_packed_topology_error_is_not_silently_widened(monkeypatch):
    from hcu_vllm_das.quantization import ct_w4a8

    def unsupported(config, moe):
        raise ValueError("unsupported topology")

    monkeypatch.setattr(ct_w4a8, "get_current_vllm_config", object)
    monkeypatch.setattr(ct_w4a8, "validate_topology", unsupported)
    with pytest.raises(ValueError, match="unsupported topology"):
        provider.channel_moe_method({}, SimpleNamespace(moe_backend="deep_gemm"), "")


@pytest.mark.parametrize("alias", [None, "language_model.lm_head"])
@pytest.mark.parametrize("ignore", [False, True])
def test_ct_output_head_mapping(alias, ignore):
    from vllm.model_executor.models.utils import WeightsMapper

    config = object.__new__(provider.ChannelW4A8Config)
    config.target_scheme_map = {"Linear": "shared", "lm_head": "int8"}
    config.ignore = ["lm_head"] if ignore else []
    config.kv_cache_scheme = None
    mapper = WeightsMapper(orig_to_new_prefix={"lm_head": alias} if alias else {})
    config.apply_vllm_mapper(mapper)
    expected = {"Linear": "shared", "lm_head": "int8"}
    if alias:
        expected[alias] = "int8"
    assert config.target_scheme_map == expected
    assert config.ignore == (["lm_head", alias] if ignore and alias else
                             ["lm_head"] if ignore else [])


def test_ct_head_explicit_wrapped_scheme_has_priority():
    from vllm.model_executor.models.utils import WeightsMapper

    config = object.__new__(provider.ChannelW4A8Config)
    config.target_scheme_map = {"lm_head": "int8", "language_model.lm_head": "bf16"}
    config.ignore = []
    config.kv_cache_scheme = None
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={
        "lm_head": "language_model.lm_head",
    }))
    assert config.target_scheme_map["language_model.lm_head"] == "bf16"
