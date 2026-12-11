"""Actual Core instance dispatch under Plugin defaults; CPU, no vendor doubles."""
import pytest
import torch


@pytest.mark.parametrize("policy", ["all", "none"])
@pytest.mark.parametrize("switch", ["default", "master-off", "child-off"])
def test_explicit_core_disable_selects_native(monkeypatch, policy, switch):
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from hcu_vllm_das.gemma_rms_norm import HcuGemmaRMSNorm
    for key in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM"):
        monkeypatch.delenv(key, raising=False)
    if switch != "default":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS" if switch == "master-off"
                           else "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "0")
    config = VllmConfig(device_config=DeviceConfig("cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=[policy, "-gemma_rms_norm"]))
    with set_current_vllm_config(config):
        layer = GemmaRMSNorm(128)
        assert isinstance(layer, HcuGemmaRMSNorm)
        assert layer._forward_method.__name__ == "forward_native"
        x = torch.randn(4, 128)
        torch.testing.assert_close(layer(x), layer.forward_native(x))


def test_conflicting_core_directives_raise(monkeypatch):
    from vllm.config import CompilationConfig, DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    import hcu_vllm_das.gemma_rms_norm  # noqa: F401
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", raising=False)
    config = VllmConfig(device_config=DeviceConfig("cpu"), compilation_config=CompilationConfig(
        mode=0, custom_ops=["none"]))
    # Exercise CustomOp's runtime validation independently of config validation.
    config.compilation_config.custom_ops = ["none", "+gemma_rms_norm", "-gemma_rms_norm"]
    with set_current_vllm_config(config), pytest.raises(ValueError, match="both enable and disable"):
        GemmaRMSNorm(128)
