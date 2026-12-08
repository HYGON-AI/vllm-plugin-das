# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU numerics and Graph replay tests for HcuRMSNormGated."""

from __future__ import annotations

import os
from functools import wraps
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

PLUGIN_SOURCE_ROOT = (
    Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
)
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))

pytestmark = pytest.mark.hcu


def _reference_rms_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    xf = x.float()
    zf = z.float()
    wf = weight.float()
    rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    normed = xf * rms * wf
    return (normed * F.silu(zf)).to(x.dtype)


def test_hcu_lightop_rms_norm_gated_numerics_and_changed_input_graph(
    monkeypatch: pytest.MonkeyPatch,
    record_property,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from hcu_vllm_das.rms_norm_gated import (
        HcuRMSNormGated,
        _hcu_lightop_qwen_rmsnorm_gated_impl,
    )
    from hcu_vllm_das.extension import get_lightop_gated_norm

    provider = get_lightop_gated_norm()
    native = provider.layer_norm_fwd_1pass_opt
    calls = []

    @wraps(native)
    def tracked(*args, **kwargs):
        calls.append(args[10])
        return native(*args, **kwargs)

    monkeypatch.setattr(provider, "layer_norm_fwd_1pass_opt", tracked)

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", raising=False)

    device = torch.device("cuda")
    torch.manual_seed(7)
    with set_current_vllm_config(VllmConfig()):
        layer = RMSNormGated(
            128, eps=1e-6, norm_before_gate=True, activation="silu",
            device=device, dtype=torch.bfloat16,
        )
        assert isinstance(layer, HcuRMSNormGated)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(128, dtype=torch.bfloat16, device=device) * 0.5 + 1.0)

        # 1. Verified rows (LightOp) & unverified rows (Triton fallback) numerics
        for rows in (1, 16, 64, 128, 37):
            x = torch.randn((rows, 128), dtype=torch.bfloat16, device=device)
            z = torch.randn((rows, 128), dtype=torch.bfloat16, device=device)
            ref = _reference_rms_norm_gated(x, z, layer.weight, layer.eps)
            before = len(calls)
            out = _hcu_lightop_qwen_rmsnorm_gated_impl(x, z, layer.weight, layer.eps)
            assert len(calls) == before + (rows != 37)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        # 2. CUDA Graph capture & changed-input replay on verified shape (64, 128)
        g_x = torch.randn((64, 128), dtype=torch.bfloat16, device=device)
        g_z = torch.randn((64, 128), dtype=torch.bfloat16, device=device)
        _ = torch.ops.vllm.hcu_lightop_qwen_rmsnorm_gated(g_x, g_z, layer.weight, layer.eps)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = torch.ops.vllm.hcu_lightop_qwen_rmsnorm_gated(
                g_x, g_z, layer.weight, layer.eps
            )
        new_x = torch.randn_like(g_x) * 1.5
        new_z = torch.randn_like(g_z) * 1.5
        g_x.copy_(new_x)
        g_z.copy_(new_z)
        graph.replay()
        torch.cuda.synchronize()
        ref2 = _reference_rms_norm_gated(new_x, new_z, layer.weight, layer.eps)
        torch.testing.assert_close(g_out, ref2, atol=2e-2, rtol=2e-2)
    assert calls
    record_property("lightop_native_calls", len(calls))
