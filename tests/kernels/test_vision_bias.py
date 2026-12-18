# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("width", [1152, 3456, 4304])
@pytest.mark.parametrize("length", [1, 17, 784])
@torch.inference_mode()
def test_vision_bias(width, length):
    from vllm_hcu.ops.vision_bias import add_vision_bias
    from vllm_hcu.platforms.hcu import on_gfx946

    if not on_gfx946():
        pytest.skip("requires gfx946")

    x = torch.randn(length, 1, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(width, device=x.device, dtype=x.dtype)
    for a, b in [
        (x, bias),
        (x[:0], bias),
        (x[::2], bias),
        (x, bias.float()),
        (x, bias.repeat_interleave(2)[::2]),
    ]:
        torch.testing.assert_close(add_vision_bias(a, b), a + b, rtol=0, atol=0)
