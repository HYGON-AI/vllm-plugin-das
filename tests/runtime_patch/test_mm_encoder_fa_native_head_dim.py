# SPDX-License-Identifier: Apache-2.0
"""Keep vision FlashAttention's native head size and scale at the boundary."""

from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_mm_encoder_fa


class _CudaView(torch.Tensor):
    """Exercise the old gfx946 gate using CPU storage, without a device call."""

    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize(
    "dim,dtype,scale,is_aiter",
    [
        (72, torch.bfloat16, None, False),
        (72, torch.bfloat16, 0.07, False),
        (72, torch.float16, None, False),
        (64, torch.bfloat16, None, False),
        (128, torch.bfloat16, None, False),
        (72, torch.bfloat16, None, True),
    ],
)
def test_vision_fa_preserves_native_head_dim_and_scale(
    monkeypatch, dim, dtype, scale, is_aiter
):
    calls = []

    def original(
        q, k, v, batch_size, is_rocm_aiter, fa_version,
        scale=None, cu_seqlens=None, max_seqlen=None,
    ):
        calls.append((q, k, v, batch_size, is_rocm_aiter, fa_version,
                      scale, cu_seqlens, max_seqlen))
        return q

    module = ModuleType(patch_mm_encoder_fa.TARGET_MODULE)
    module.vit_flash_attn_wrapper = original
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName="gfx946:sramecc+:xnack-"),
    )
    assert patch_mm_encoder_fa.apply_to_module(module)
    assert not patch_mm_encoder_fa.apply_to_module(module)
    packed = torch.arange(1 * 5 * 3 * 2 * dim, dtype=torch.float32)
    packed = packed.to(dtype).reshape(1, 5, 3, 2, dim).as_subclass(_CudaView)
    q, k, v = packed.unbind(2)
    assert not q.is_contiguous()
    cu = torch.tensor([0, 5], dtype=torch.int32)
    max_len = torch.tensor(5, dtype=torch.int32)
    output = module.vit_flash_attn_wrapper(
        q, k, v, 1, is_aiter, 2, scale, cu, max_len,
    )
    assert len(calls) == 1
    received = calls[0]
    for actual, expected in zip(received[:3], (q, k, v)):
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if is_aiter:
            assert actual is expected
        else:
            assert actual.is_contiguous()
    assert received[3:7] == (1, is_aiter, 2, scale)
    assert received[7] is cu and received[8] is max_len
    assert output is received[0]
