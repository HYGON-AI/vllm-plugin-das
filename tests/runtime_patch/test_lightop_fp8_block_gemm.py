# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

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
