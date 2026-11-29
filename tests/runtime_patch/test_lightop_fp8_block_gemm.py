# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_lightop_fp8_block_gemm as patch
from vllm_hcu.platforms import envs


def test_lightop_block_fp8_switches(monkeypatch):
    names = (
        "VLLM_HCU_USE_LIGHTOP_FP8_BLOCK_GEMM",
        "VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM",
        "VLLM_HCU_USE_CUSTOM_OPS",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    assert envs.lightop_fp8_block_gemm_enabled()
    for name in names:
        monkeypatch.setenv(name, "0")
        assert not envs.lightop_fp8_block_gemm_enabled()
        monkeypatch.delenv(name)


def test_cpu_inputs_select_triton(monkeypatch):
    calls = []

    def original(*args):
        calls.append(args)
        return "original"

    monkeypatch.setattr(
        torch.ops.vllm, "w8a8_triton_block_scaled_mm_func", original, raising=False
    )
    A = torch.empty((1, 128), dtype=torch.float8_e4m3fn)
    B = torch.empty((128, 128), dtype=torch.float8_e4m3fn)
    As = Bs = torch.ones((1, 1), dtype=torch.float32)
    assert patch._dispatch(A, B, As, Bs, torch.bfloat16) == "original"
    assert calls == [(A, B, As, Bs, [128, 128], torch.bfloat16)]


@pytest.mark.parametrize(
    ("arch", "provider_available", "route"),
    [
        ("gfx946", True, "lightop"),
        ("gfx946", False, "triton"),
        ("gfx938", True, "lightop"),
        ("gfx936", True, "triton"),
    ],
)
def test_qwen_projection_routing(monkeypatch, arch, provider_available, route):
    calls = []
    m, n, k = 1, 5120, 6144

    def original(*args):
        calls.append("triton")
        return torch.empty((m, n), dtype=torch.bfloat16)

    def lightop(a, b, scale_a, scale_b, rows, columns, inner, layout, dtype, block):
        calls.append("lightop")
        assert (rows, columns, inner, layout, dtype, block) == (
            m, n, k, "NN", torch.bfloat16, 128
        )
        assert b.shape == (k, n) and b.is_contiguous()
        assert scale_b.shape == (k // 128, n // 128) and scale_b.is_contiguous()
        return True, torch.empty((1, m, n), dtype=dtype)

    def provider(device_arch):
        assert device_arch == arch
        return (lightop, 128) if provider_available else None

    monkeypatch.setattr(patch, "_device_architecture", lambda _: arch)
    monkeypatch.setattr(patch, "_backend", provider)
    monkeypatch.setattr(envs, "lightop_fp8_block_gemm_enabled", lambda: True)
    monkeypatch.setattr(
        torch.ops.vllm, "w8a8_triton_block_scaled_mm_func", original, raising=False
    )
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    b = torch.empty((k, n), dtype=torch.float8_e4m3fn).t()
    scale_a = torch.ones((m, k // 128))
    scale_b = torch.ones((k // 128, n // 128)).t()

    assert patch._dispatch(a, b, scale_a, scale_b, torch.bfloat16).shape == (m, n)
    assert calls == [route]
