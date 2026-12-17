# SPDX-License-Identifier: Apache-2.0
"""Native BF16 parity for the gfx946 vision rotary kernel."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("length", [4, 17, 784, 3136])
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_vision_rope(length, table_dtype):
    from vllm.config import CompilationConfig, set_current_vllm_config

    from vllm_hcu.platforms.hcu import on_gfx946

    if not on_gfx946():
        pytest.skip("requires gfx946")

    from vllm_hcu.ops.vision_rope import HcuApplyRotaryEmb

    x = torch.randn(2, length, 16, 72, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(length, 36, device="cuda")
    cos, sin = angles.cos().to(table_dtype), angles.sin().to(table_dtype)
    expected = HcuApplyRotaryEmb.forward_static(x, cos, sin)
    # CustomOp dispatch only needs the compilation settings.
    config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        additional_config={"hcu": {"vision_rope": True}},
    )
    with set_current_vllm_config(config):
        op = HcuApplyRotaryEmb(enforce_enable=True)
    # Exercise CustomOp dispatch with and without FlashAttention rotary.
    op._apply_vision_rope = Mock(wraps=op._apply_vision_rope)
    flash = Mock(return_value=expected)
    op.apply_rotary_emb_flash_attn = flash
    out = op(x, cos, sin)
    flash.assert_not_called()
    op._apply_vision_rope.assert_called_once()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    op.apply_rotary_emb_flash_attn = None
    out = op(x, cos, sin)
    assert op._apply_vision_rope.call_count == 2
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    # Noncontiguous inputs must still work through the parent implementation.
    strided = x[:, ::2]
    fallback = op(strided, cos[::2], sin[::2])
    assert op._apply_vision_rope.call_count == 2
    torch.testing.assert_close(fallback, expected[:, ::2], rtol=0, atol=0)

    op.apply_rotary_emb_flash_attn = flash
    op.forward_hip(strided, cos[::2], sin[::2])
    flash.assert_called_once()
