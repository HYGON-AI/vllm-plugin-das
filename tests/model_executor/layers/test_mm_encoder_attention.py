# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch


@pytest.mark.parametrize(
    "gfx946,backend,layout",
    [
        (True, "FLASH_ATTN", "packed"),
        (True, "FLASH_ATTN", "flat"),
        (True, "FLASH_ATTN", "strided_v"),
        (True, "FLASH_ATTN", "contiguous"),
        (True, "ROCM_AITER_FA", "packed"),
        (False, "FLASH_ATTN", "packed"),
    ],
)
def test_vision_fa_qkv_layout(monkeypatch, gfx946, backend, layout):
    from vllm.model_executor.layers.attention import mm_encoder_attention as core
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_hcu.ops import mm_encoder_attention as hcu

    monkeypatch.setattr(hcu, "on_gfx946", lambda: gfx946)
    # Exercise vLLM's registered dispatch without requiring a model config.
    layer = core.MMEncoderAttention.__new__(core.MMEncoderAttention)
    assert isinstance(layer, hcu.HcuMMEncoderAttention)
    torch.nn.Module.__init__(layer)
    layer.num_heads = layer.num_kv_heads = 16
    layer.head_size = 72
    layer.scale = 72**-0.5
    layer.attn_backend = AttentionBackendEnum[backend]
    layer._fa_version = None

    q, k, v = torch.randn(1, 8, 3, 16, 72, dtype=torch.bfloat16).unbind(2)
    if layout in ("strided_v", "contiguous"):
        q, k = q.contiguous(), k.contiguous()
    if layout == "contiguous":
        v = v.contiguous()
    inputs = (q, k, v)
    if layout == "flat":
        inputs = tuple(t.flatten(2) for t in inputs)
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)
    maximum = torch.tensor(5, dtype=torch.int32)

    def check_wrapper(**kwargs):
        assert kwargs["cu_seqlens"] is cu
        assert kwargs["max_seqlen"] is maximum
        assert kwargs["scale"] == layer.scale
        for name, original in zip("qkv", (q, k, v)):
            actual = kwargs[name]
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
            if gfx946 and backend == "FLASH_ATTN":
                assert actual.is_contiguous()
            if original.is_contiguous() or not gfx946 or backend != "FLASH_ATTN":
                assert actual.data_ptr() == original.data_ptr()
                assert actual.stride() == original.stride()
        return kwargs["q"]

    monkeypatch.setattr(core, "vit_flash_attn_wrapper", check_wrapper)
    output = layer._forward_fa(*inputs, cu, maximum)
    torch.testing.assert_close(output, inputs[0])
