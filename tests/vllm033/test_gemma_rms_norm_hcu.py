# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Qwen3.5 GemmaRMSNorm LightOp route: ownership, gating and numerics.

The production owner is ``hcu_vllm_das.gemma_rms_norm.HcuGemmaRMSNorm`` reached
through vLLM's official ``register_oot`` hook, so these cases construct the
real ``GemmaRMSNorm`` and assert both the selected forward method and the
kernel numerics. No implementation is copied into the test.
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.hcu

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

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.plugins import load_general_plugins

    load_general_plugins()

    from hcu_vllm_das.gemma_rms_norm import HcuGemmaRMSNorm

    return VllmConfig, set_current_vllm_config, GemmaRMSNorm, HcuGemmaRMSNorm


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
    import torch

    from hcu_vllm_das.environment import gemma_rms_norm_enabled

    VllmConfig, set_config, GemmaRMSNorm, _ = _loaded_layers()

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    assert gemma_rms_norm_enabled() is False

    with set_config(VllmConfig()):
        layer = GemmaRMSNorm(256)
        value = torch.randn((4, 256), dtype=torch.float32)
        torch.testing.assert_close(layer(value), layer.forward_native(value))


def test_installed_lightop_gemma_rms_norm_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from vllm.platforms import current_platform

    VllmConfig, set_config, GemmaRMSNorm, HcuGemmaRMSNorm = _loaded_layers()

    assert current_platform.__class__.__module__ == "hcu_adapter.bridges.vllm"
    assert current_platform.__class__.__name__ == "HcuPlatform"

    properties = torch.cuda.get_device_properties(0)
    architecture = properties.gcnArchName.split(":", 1)[0]
    assert architecture in SUPPORTED_LIVE_ARCHITECTURES

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", raising=False)
    torch.manual_seed(20261204)

    with set_config(VllmConfig()):
        for dtype in (torch.bfloat16, torch.float16):
            layer = GemmaRMSNorm(256).to(device="cuda", dtype=dtype)
            assert isinstance(layer, HcuGemmaRMSNorm)
            assert layer._forward_method.__name__ == "forward_hip"
            # Gemma stores the offset weight: the kernel applies (1 + w).
            layer.weight.data.normal_(mean=0.0, std=0.1)

            value = torch.randn((17, 256), device="cuda", dtype=dtype)
            expected = _reference(value, layer.weight.data, layer.variance_epsilon)
            optimized = layer(value)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                optimized.float(), expected, rtol=4e-2, atol=4e-2
            )

            # The fused variant updates (x, residual) in place, so both
            # references must be derived from the inputs before the call.
            residual = torch.randn_like(value)
            x_in, res_in = value.clone(), residual.clone()
            fused_expected = _reference(res_in.float() + x_in.float(),
                                        layer.weight.data,
                                        layer.variance_epsilon)
            sum_expected = res_in.float() + x_in.float()
            x_out, res_out = layer(x_in, res_in)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                x_out.float(), fused_expected, rtol=4e-2, atol=4e-2
            )
            torch.testing.assert_close(res_out.float(), sum_expected, rtol=4e-2, atol=4e-2)
            assert x_out.data_ptr() != x_in.data_ptr()
            assert res_out.data_ptr() != res_in.data_ptr()
            torch.testing.assert_close(x_in, value)
            torch.testing.assert_close(res_in, residual)

            # 3-D qk_norm shape (tokens, heads, head_dim) used by Qwen3.5.
            qk = torch.randn((5, 8, 256), device="cuda", dtype=dtype)
            qk_expected = _reference(qk, layer.weight.data, layer.variance_epsilon)
            qk_got = layer(qk)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                qk_got.float(), qk_expected, rtol=4e-2, atol=4e-2
            )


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
        assert layer._forward_method.__name__ == "forward_hip"
        value = torch.randn((4, 256), dtype=dtype)
        residual = torch.randn((4, 256), dtype=dtype)

        torch.testing.assert_close(layer(value), layer.forward_native(value))
        out, res = layer(value.clone(), residual.clone())
        exp_out, exp_res = layer.forward_native(value.clone(), residual.clone())
        torch.testing.assert_close(out, exp_out)
        torch.testing.assert_close(res, exp_res)
