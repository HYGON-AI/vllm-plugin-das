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


def test_installed_lightop_gemma_rms_norm_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    record_property,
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
    from functools import wraps
    from hcu_vllm_das.extension import get_lightop_gemma_norm

    provider = get_lightop_gemma_norm()
    counts = {name: 0 for name in ("gemma_rmsnorm", "gemma_fused_add_rmsnorm")}
    def instrument(function, name):
        @wraps(function)
        def call(*args, **kwargs):
            counts[name] += 1
            return function(*args, **kwargs)
        return call
    for name in counts:
        monkeypatch.setattr(provider, name, instrument(getattr(provider, name), name))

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

            # Both functional and fused paths must survive changed-input replay
            # while preserving the caller's input/residual buffers.
            for fused in (False, True):
                graph_x = value.clone()
                graph_residual = torch.randn_like(value) if fused else None
                layer(graph_x, graph_residual)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_result = layer(graph_x, graph_residual)
                new_x = torch.randn_like(value) * 1.5
                graph_x.copy_(new_x)
                if fused:
                    new_residual = torch.randn_like(value) * 1.5
                    graph_residual.copy_(new_residual)
                graph.replay()
                torch.cuda.synchronize()
                summed = new_x.float() + new_residual.float() if fused else new_x
                expected = _reference(summed, layer.weight.data, layer.variance_epsilon)
                output = graph_result[0] if fused else graph_result
                torch.testing.assert_close(output.float(), expected, rtol=4e-2, atol=4e-2)
                torch.testing.assert_close(graph_x, new_x)
                if fused:
                    torch.testing.assert_close(graph_residual, new_residual)
                    torch.testing.assert_close(graph_result[1].float(), summed, rtol=4e-2, atol=4e-2)
    assert all(value > 0 for value in counts.values()), counts
    import json
    record_property("gemma_native_calls", json.dumps(counts, sort_keys=True))
