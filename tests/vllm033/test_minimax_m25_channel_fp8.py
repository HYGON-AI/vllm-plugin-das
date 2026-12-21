from types import SimpleNamespace

from hcu_vllm_das.quantization import minimax_m2_channel_fp8 as candidate


def scheme(*, weight_strategy="channel", input_strategy="token", block_structure=None):
    return {
        "format": "float-quantized",
        "weights": {
            "type": "float", "num_bits": 8, "strategy": weight_strategy,
            "dynamic": False, "symmetric": True,
            "block_structure": block_structure,
        },
        "input_activations": {
            "type": "float", "num_bits": 8, "strategy": input_strategy,
            "dynamic": True, "symmetric": True,
            "block_structure": None,
        },
    }


def test_channel_fp8_scheme_is_exact():
    assert candidate._is_channel_fp8_scheme(scheme(), "float-quantized")
    assert not candidate._is_channel_fp8_scheme(
        scheme(weight_strategy="tensor"), "float-quantized"
    )
    assert not candidate._is_channel_fp8_scheme(
        scheme(block_structure=[1, 128]), "float-quantized"
    )


def test_quantization_override_is_model_and_device_scoped(monkeypatch):
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: True)
    config = {"quant_method": "compressed-tensors", "config_groups": {"group_0": scheme()}}
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, "slimquant_marlin", SimpleNamespace(model_type="minimax_m2")
    ) == candidate.NAME
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, "slimquant_marlin", SimpleNamespace(model_type="other")
    ) is None
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: False)
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, "slimquant_marlin", SimpleNamespace(model_type="minimax_m2")
    ) is None
