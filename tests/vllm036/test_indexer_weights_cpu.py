# SPDX-License-Identifier: Apache-2.0
"""Core DSA packed checkpoints must preserve both scale ownership and reload."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.quantization import indexer_weights as bridge


def _owner():
    class Reader:
        def __init__(self):
            self.config = NS(quantization_config={
                "quant_method": "compressed-tensors", "format": "pack-quantized",
            })
            self.wk = NS(weight=torch.empty(2, 2, dtype=torch.bfloat16))

        def named_modules(self):
            return [("layers.0.self_attn.indexer.wk", self.wk)]

        def load_weights(self, weights):
            return dict(weights)

    return Reader


@pytest.mark.parametrize("enabled", [True, False])
def test_core_reader_registration(monkeypatch, enabled):
    """Exercise the CLI-aware GLM reader as well as the platform and MTP readers."""
    from hcu_adapter.infra import post_import

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1" if enabled else "0")
    modules = {
        "vllm.model_executor.models.deepseek_v2": NS(
            GlmMoeDsaForCausalLM=_owner(), DeepseekV2ForCausalLM=_owner()),
        "vllm.models.deepseek_v32.amd.model": NS(DeepseekV32ForCausalLM=_owner()),
        "vllm.models.deepseek_v32.amd.mtp": NS(DeepseekV32MTP=_owner()),
    }
    monkeypatch.setattr(post_import, "on_module_loaded", lambda name, callback: callback(modules[name]))
    bridge.install()
    key = "model.layers.0.self_attn.indexer.wk.weight"
    matrix = torch.tensor([[1, -4], [3, -8]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [0.5]])
    for module in modules.values():
        for name, reader in vars(module).items():
            pair = [(key + "_scale", scale), (key, matrix)]
            result = reader().load_weights(iter(pair))
            if enabled and name != "DeepseekV2ForCausalLM":
                assert set(result) == {key}
                torch.testing.assert_close(result[key], (matrix.float() * scale).bfloat16(), rtol=0, atol=0)
            else:
                assert result[key] is matrix and result[key + "_scale"] is scale


@pytest.mark.parametrize("layer", [0, 78])
@pytest.mark.parametrize("scale_first", [True, False])
def test_packed_dsa_core_load_and_reload(monkeypatch, layer, scale_first):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    owner = _owner()
    bridge._bind_core_loader(owner)
    loader = owner.load_weights
    bridge._bind_core_loader(owner)
    assert owner.load_weights is loader
    model = owner()
    key = f"model.layers.{layer}.self_attn.indexer.wk.weight"
    matrix = torch.tensor([[1, -4], [3, -8]], dtype=torch.int8)
    for multiplier in (1, 2):
        scale = torch.tensor([[0.25], [0.5]]) * multiplier
        pair = [(key, matrix), (key + "_scale", scale)]
        if scale_first:
            pair.reverse()
        head = ("lm_head.weight", torch.ones(1))
        loaded = model.load_weights(iter((pair[0], head, pair[1])))
        assert set(loaded) == {key, head[0]}
        assert loaded[head[0]] is head[1]
        torch.testing.assert_close(loaded[key], (matrix.float() * scale).bfloat16(),
                                   rtol=0, atol=0)
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights(iter(pair[:1]))


@pytest.mark.parametrize("case", ["disabled", "foreign", "unpacked", "has_scale", "int8", "no_indexer"])
def test_native_reader_owns_other_formats(monkeypatch, case):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if case == "disabled" else "1")
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    if case == "foreign":
        model.config.quantization_config["quant_method"] = "other"
    if case == "unpacked":
        model.config.quantization_config["format"] = "float-quantized"
    if case == "has_scale":
        model.wk.weight_scale = torch.ones(2, 1)
    if case == "int8":
        model.wk.weight = model.wk.weight.to(torch.int8)
    if case == "no_indexer":
        model.named_modules = lambda: []
    key = "model.layers.0.self_attn.indexer.wk.weight"
    matrix = torch.ones(2, 2, dtype=torch.int8)
    assert model.load_weights(iter([(key, matrix)]))[key] is matrix
