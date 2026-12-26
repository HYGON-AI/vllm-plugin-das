# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Explicit hardware checks for a gfx946 in-place build."""

import os
from importlib.metadata import version

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("VLLM_HCU_TEST_SHAOBO_QWEN35_NATIVE") != "1",
    reason="requires a gfx946 build with the private HIP libraries",
)


@pytest.fixture(scope="module")
def native():
    assert torch.version.hip == "7.2.26492" and "b95ba2" in version("vllm")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert props.gcnArchName.split(":")[0] == "gfx946"
    assert props.multi_processor_count == 96
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import runtime

    runtime.load_libraries()
    return runtime


@pytest.mark.parametrize("m", [4, 4096])
def test_fp8_column_scales_and_leading_dimension(native, m):
    n, k = 5120, 6144
    # Powers of two give exact BF16 reference values on both sides of the split.
    x = torch.ones((m, k), device="cuda").to(torch.float8_e4m3fn)
    w = torch.ones((n, k), device="cuda").to(torch.float8_e4m3fn)
    sa = torch.ones((m, 1), device="cuda", dtype=torch.float32)
    sb = torch.ones((n, 1), device="cuda", dtype=torch.float32)
    sa[::2] = 0.5
    sb[4608:] = 2
    sb[1::2] *= 0.25
    y = native.matmul(x, w.T, sa, sb)
    assert y is not None
    torch.testing.assert_close(y, (sa * sb.T * k).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("n", [1, 32])
def test_four_token_recurrence_both_libraries(native, n):
    rows = 4 * n
    x = torch.ones((rows, 16384), device="cuda", dtype=torch.bfloat16)
    q, k, v = (
        t.view(1, rows, -1, 128) for t in x[:, :10240].split([2048, 2048, 6144], dim=-1)
    )
    b, a = x.new_zeros((rows, 96)).chunk(2, dim=-1)
    alog = x.new_zeros(48, dtype=torch.float32)
    ix = torch.arange(1, rows + 1, device="cuda", dtype=torch.int32).view(n, 4)
    accepted = ix.new_ones(n)
    cu = torch.arange(0, rows + 1, 4, device="cuda", dtype=torch.int32)
    state = alog.new_zeros((rows + 1, 48, 128, 128))
    out = x.new_full((rows, 48, 128), float("nan"))
    assert native.update(
        n, q, k, v, a, b, alog, x.new_zeros(48), ix, accepted, cu, state, out
    )
    # Unit q/k vectors and zero logits give decay = beta = 1/2.
    amplitude = 0.0
    for i in range(4):
        amplitude = 0.5 + 0.25 * amplitude
        expected = amplitude / 128**0.5
        torch.testing.assert_close(out[i::4], torch.full_like(out[i::4], expected))
        stripe = state[1 + i :: 4, :, :, ::32]
        torch.testing.assert_close(stripe, torch.full_like(stripe, expected))
    assert not state[0].count_nonzero().item()
