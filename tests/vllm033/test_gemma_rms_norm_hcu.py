# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Qwen3.5 GemmaRMSNorm LightOp route: ownership, gating and numerics.

The production owner is ``hcu_vllm_das.gemma_rms_norm.HcuGemmaRMSNorm`` reached
through vLLM's official ``register_oot`` hook, so these cases construct the
real ``GemmaRMSNorm`` and assert both the selected forward method and the
kernel numerics. No implementation is copied into the test.
"""

from __future__ import annotations

import os

import pytest


pytestmark = pytest.mark.hcu

SUPPORTED_LIVE_ARCHITECTURES = frozenset({"gfx936", "gfx938"})


def _live_requested() -> bool:
    return os.environ.get("HCU_VLLM033_GEMMA_RMSNORM_LIVE") == "1"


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


@pytest.mark.skipif(
    not _live_requested(),
    reason=(
        "set HCU_VLLM033_GEMMA_RMSNORM_LIVE=1 for installed-wheel HCU "
        "GemmaRMSNorm validation"
    ),
)
def test_installed_lightop_gemma_rms_norm_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from vllm.platforms import current_platform

    _, set_config, GemmaRMSNorm, HcuGemmaRMSNorm = _loaded_layers()

    assert current_platform.__class__.__module__ == "hcu_adapter.bridges.vllm"
    assert current_platform.__class__.__name__ == "HcuPlatform"

    properties = torch.cuda.get_device_properties(0)
    architecture = properties.gcnArchName.split(":", 1)[0]
    assert architecture in SUPPORTED_LIVE_ARCHITECTURES

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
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
            assert x_out.data_ptr() == x_in.data_ptr()
