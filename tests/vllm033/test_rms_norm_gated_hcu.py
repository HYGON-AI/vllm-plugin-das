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
            out = layer(x, z)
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


def test_hcu_gated_norm_full_layer_dynamic_tokens(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from hcu_vllm_das.rms_norm_gated import HcuRMSNormGated
    from hcu_vllm_das.extension import get_lightop_gated_norm

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "1")
    provider = get_lightop_gated_norm()
    native = provider.layer_norm_fwd_1pass_opt
    calls, graphs = [], []

    @wraps(native)
    def tracked(*args, **kwargs):
        calls.append(args[10])
        return native(*args, **kwargs)

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    monkeypatch.setattr(provider, "layer_norm_fwd_1pass_opt", tracked)
    config = VllmConfig()
    config.compilation_config.custom_ops = ["all"]
    with set_current_vllm_config(config), torch.no_grad():
        layer = RMSNormGated(128, norm_before_gate=True, activation="silu",
                             device="cuda", dtype=torch.bfloat16)
        assert isinstance(layer, HcuRMSNormGated)
        compiled = torch.compile(layer, backend=backend, fullgraph=True)
        for tokens in (2, 3, 16384):
            inputs = torch.randn(tokens, 16, 128, device="cuda", dtype=torch.bfloat16)
            gate = torch.randn_like(inputs)
            for value in (inputs, gate):
                torch._dynamo.mark_dynamic(value, 0)
            actual = compiled(inputs, gate)
            expected = _reference_rms_norm_gated(inputs, gate, layer.weight, layer.eps)
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    assert len(graphs) == 1
    assert calls == [32, 48]


@pytest.mark.parametrize("width", [128, 256])
def test_hcu_gated_norm_opcheck_transposed_input(monkeypatch, record_property, width):
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.plugins import load_general_plugins

    load_general_plugins()
    import hcu_vllm_das.rms_norm_gated  # Register the actual vLLM custom op.
    from hcu_vllm_das.extension import get_lightop_gated_norm

    provider = get_lightop_gated_norm()
    native = provider.layer_norm_fwd_1pass_opt
    calls = []

    @wraps(native)
    def tracked(*args, **kwargs):
        calls.append(tuple(args[0].shape))
        return native(*args, **kwargs)

    monkeypatch.setattr(provider, "layer_norm_fwd_1pass_opt", tracked)
    x = torch.randn(4, 16, width, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    z = torch.randn(16, 4, width * 2, device="cuda", dtype=x.dtype)[..., ::2]
    weight = torch.randn(width, device="cuda", dtype=x.dtype)
    op = torch.ops.vllm.hcu_lightop_qwen_rmsnorm_gated.default
    output = op(x, z, weight, 1e-6)
    assert x.stride() == (width, 16 * width, 1)
    assert output.stride() == (4 * width, width, 1)
    torch.testing.assert_close(output, _reference_rms_norm_gated(x, z, weight, 1e-6),
                               rtol=2e-2, atol=2e-2)
    result = torch.library.opcheck(op, (x, z, weight, 1e-6), rtol=2e-2, atol=2e-2)
    assert set(result.values()) == {"SUCCESS"}
    assert calls and set(calls) == {(64, width)}
    record_property("lightop_native_calls", len(calls))


@pytest.mark.parametrize("width", [128, 256])
@pytest.mark.parametrize("layout", ["contiguous", "split-gate", "strided-last"])
def test_core_output_projection_hits_lightop_for_three_dimensional_inputs(
    monkeypatch, record_property, width, layout,
):
    from types import SimpleNamespace
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.plugins import load_general_plugins
    from hcu_vllm_das.extension import get_lightop_gated_norm

    load_general_plugins()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", raising=False)
    provider = get_lightop_gated_norm()
    native = provider.layer_norm_fwd_1pass_opt
    calls = []

    @wraps(native)
    def tracked(*args, **kwargs):
        assert args[0].ndim == args[4].ndim == 2
        assert args[0].is_contiguous() and args[4].is_contiguous()
        calls.append(tuple(args[0].shape))
        return native(*args, **kwargs)

    monkeypatch.setattr(provider, "layer_norm_fwd_1pass_opt", tracked)
    with set_current_vllm_config(VllmConfig()):
        norm = RMSNormGated(width, eps=1e-6, norm_before_gate=True, activation="silu",
                            device="cuda", dtype=torch.bfloat16)
        x = torch.randn(4, 16, width, device="cuda", dtype=torch.bfloat16)
        if layout == "split-gate":
            z = torch.randn(4, 48 * width, device="cuda", dtype=x.dtype)[:, -16 * width:].reshape_as(x)
        elif layout == "strided-last":
            z = torch.randn(4, 16, width * 2, device="cuda", dtype=x.dtype)[..., ::2]
        else:
            z = torch.randn_like(x)
        model = SimpleNamespace(norm=norm, out_proj=lambda value: (value, None))

        def forward():
            return QwenGatedDeltaNetAttention._output_projection(model, x, z)

        before_x, before_z = x.clone(), z.clone()
        out = forward()
        expected = _reference_rms_norm_gated(x, z, norm.weight, norm.eps).flatten(-2)
        torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(x, before_x, rtol=0, atol=0)
        torch.testing.assert_close(z, before_z, rtol=0, atol=0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = forward()
        x.copy_(torch.randn_like(x))
        z.copy_(torch.randn_like(z))
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference_rms_norm_gated(x, z, norm.weight, norm.eps).flatten(-2)
        torch.testing.assert_close(graph_out, expected, rtol=2e-2, atol=2e-2)
    assert calls == [(64, width), (64, width)]
    record_property("lightop_native_calls", len(calls))
