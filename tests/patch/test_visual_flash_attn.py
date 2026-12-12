# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.platform.core_fix import patch_visual_flash_attn as patch


@pytest.mark.parametrize(
    ("arch", "dtype", "head_dim", "should_copy"),
    [
        ("gfx946:sramecc+", torch.bfloat16, 72, True),
        ("gfx950", torch.bfloat16, 72, False),
        ("gfx946", torch.float16, 72, False),
        ("gfx946", torch.bfloat16, 128, False),
    ],
)
def test_visual_flash_attention_enforces_gfx946_bf16_layout(
    monkeypatch, arch, dtype, head_dim, should_copy
):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(gcnArchName=arch)
    )
    packed = torch.arange(3 * 2 * 16 * head_dim, dtype=dtype).view(2, 3, 16, head_dim)
    tensors = packed.unbind(dim=1)
    assert all(not tensor.is_contiguous() for tensor in tensors)
    views = tuple(
        SimpleNamespace(
            ndim=tensor.ndim,
            shape=tensor.shape,
            dtype=tensor.dtype,
            device=torch.device("cuda:0"),
            is_cuda=True,
            is_contiguous=tensor.is_contiguous,
            contiguous=tensor.contiguous,
        )
        for tensor in tensors
    )
    module = ModuleType(patch.TARGET_MODULE)

    def downstream(q, k, v, *, causal):
        assert causal is False
        return q, k, v

    module.flash_attn_varlen_func = downstream
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    result = module.flash_attn_varlen_func(*views, causal=False)
    if should_copy:
        for actual, expected in zip(result, tensors, strict=True):
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, expected)
    else:
        assert all(actual is original for actual, original in zip(result, views, strict=True))
