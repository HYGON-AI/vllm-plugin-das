# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Qwen3.5 GemmaRMSNorm LightOp route: ownership, gating and numerics.

The production owner is ``hcu_vllm_das.gemma_rms_norm.HcuGemmaRMSNorm`` reached
through vLLM's official ``register_oot`` hook, so these cases construct the
real ``GemmaRMSNorm`` and assert both the selected forward method and the
kernel numerics. No implementation is copied into the test.
"""

from __future__ import annotations

import multiprocessing

import pytest


SUPPORTED_LIVE_ARCHITECTURES = frozenset({"gfx936", "gfx938"})


def _reference(value, weight, epsilon: float):
    import torch

    # Gemma convention: scale by (1 + weight), computed in FP32.
    value_float = value.float()
    return (
        value_float
        * torch.rsqrt(value_float.square().mean(dim=-1, keepdim=True) + epsilon)
        * (weight.float() + 1.0)
    )


def _loaded_layers():
    import torch  # noqa: F401

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.plugins import load_general_plugins

    load_general_plugins()

    from hcu_vllm_das.gemma_rms_norm import HcuGemmaRMSNorm

    def cpu_config():
        return VllmConfig(device_config=DeviceConfig(device="cpu"))

    return cpu_config, set_current_vllm_config, GemmaRMSNorm, HcuGemmaRMSNorm


def test_disabled_switch_falls_back_to_official_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    VllmConfig, set_config, GemmaRMSNorm, HcuGemmaRMSNorm = _loaded_layers()

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "0")

    with set_config(VllmConfig()):
        layer = GemmaRMSNorm(256)
        # The OOT owner still replaces the class, but dispatch must stay on the
        # official native path so the disabled switch costs nothing.
        assert isinstance(layer, HcuGemmaRMSNorm)
        assert layer._forward_method.__name__ == "forward_native"

        value = torch.randn((4, 256), dtype=torch.float32)
        expected = layer.forward_native(value)
        torch.testing.assert_close(layer(value), expected)


def test_master_switch_off_disables_gemma_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The Adapter freezes the master policy at registration. Changing it in
    # a live process invalidates its health checks for all subsequent tests.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    child = multiprocessing.get_context("spawn").Process(target=_check_master_off)
    child.start()
    try:
        child.join(timeout=180)
        assert child.exitcode == 0, f"Gemma master-off probe: {child.exitcode=}"
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def _check_master_off() -> None:
    import torch

    from hcu_vllm_das.environment import gemma_rms_norm_enabled

    VllmConfig, set_config, GemmaRMSNorm, _ = _loaded_layers()
    assert gemma_rms_norm_enabled() is False

    with set_config(VllmConfig()):
        layer = GemmaRMSNorm(256)
        value = torch.randn((4, 256), dtype=torch.float32)
        torch.testing.assert_close(layer.forward_hip(value), layer.forward_native(value))


def test_keyword_only_gemma_provider_returns_owned_output(monkeypatch):
    import torch
    from types import SimpleNamespace
    from hcu_vllm_das import gemma_rms_norm as provider

    def gemma(value, weight, epsilon, *, out):
        out.copy_(_reference(value, weight, epsilon).to(value.dtype))
        return None
    monkeypatch.setattr(provider, "_lightop", lambda: SimpleNamespace(gemma_rmsnorm=gemma))
    value = torch.randn(3, 256)
    before = value.clone()
    weight = torch.randn(256)
    result = provider._gemma_rms_norm_impl(value, weight, 1e-6, False)
    assert result.data_ptr() != value.data_ptr()
    torch.testing.assert_close(result, _reference(before, weight, 1e-6))
    torch.testing.assert_close(value, before)


@pytest.mark.parametrize("dtype_name", ("bfloat16", "float16"))
def test_default_enabled_gemma_falls_back_cleanly_on_cpu_tensors(
    monkeypatch: pytest.MonkeyPatch, dtype_name: str,
) -> None:
    import torch

    dtype = getattr(torch, dtype_name)
    VllmConfig, set_config, GemmaRMSNorm, HcuGemmaRMSNorm = _loaded_layers()

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", raising=False)

    with set_config(VllmConfig()):
        layer = GemmaRMSNorm(256).to(dtype=dtype)
        assert isinstance(layer, HcuGemmaRMSNorm)
        value = torch.randn((4, 256), dtype=dtype)
        residual = torch.randn((4, 256), dtype=dtype)

        torch.testing.assert_close(layer.forward_hip(value), layer.forward_native(value))
        out, res = layer.forward_hip(value.clone(), residual.clone())
        exp_out, exp_res = layer.forward_native(value.clone(), residual.clone())
        torch.testing.assert_close(out, exp_out)
        torch.testing.assert_close(res, exp_res)
