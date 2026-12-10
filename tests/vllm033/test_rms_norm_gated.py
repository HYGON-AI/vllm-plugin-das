# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for HcuRMSNormGated."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

PLUGIN_SOURCE_ROOT = (
    Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
)
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))

from hcu_vllm_das import environment


def test_environment_policy_and_compile_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", raising=False)
    assert environment.rms_norm_gated_enabled() is True

    envs = SimpleNamespace(environment_variables={}, compile_factors=dict)
    environment.register_compile_factors(envs)
    getter = envs.environment_variables["VLLM_HCU_DAS_RMS_NORM_GATED_ENABLED"]
    assert getter() is True

    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "0")
    assert environment.rms_norm_gated_enabled() is False
    assert getter() is False

    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert environment.rms_norm_gated_enabled() is False
    assert getter() is False


def test_disabled_switch_uses_official_native_or_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from hcu_vllm_das.rms_norm_gated import HcuRMSNormGated

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "0")
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        layer = RMSNormGated(128, eps=1e-6, norm_before_gate=True, activation="silu")
        assert isinstance(layer, HcuRMSNormGated)
        x = torch.randn((4, 128), dtype=torch.bfloat16)
        z = torch.randn((4, 128), dtype=torch.bfloat16)
        expected = layer.forward_native(x, z)
        torch.testing.assert_close(layer(x, z), expected)
