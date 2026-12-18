# SPDX-License-Identifier: Apache-2.0
"""Contiguous BF16 channel bias for the gfx946 vision projections."""

import torch
from vllm.triton_utils import tl, triton

from vllm_hcu.platforms.hcu import on_gfx946


@triton.jit
def _vision_bias(X, Bias, Out, count, N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < count
    x = tl.load(X + pos, valid, 0).to(tl.float32)
    bias = tl.load(Bias + pos % N).to(tl.float32)
    tl.store(Out + pos, x + bias, valid)


def add_vision_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # Preserve the BF16 rounding after GEMM and before adding bias.
    if not (
        on_gfx946()
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.device == bias.device
        and x.dtype == bias.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[1] == 1
        and x.shape[2] in (1152, 3456, 4304)
        and bias.shape == (x.shape[2],)
        and x.is_contiguous()
        and bias.is_contiguous()
        and 0 < x.numel() < 2**31
    ):
        return x + bias

    out = torch.empty_like(x)
    block = 4096
    grid = (triton.cdiv(x.numel(), block),)
    _vision_bias[grid](x, bias, out, x.numel(), x.shape[2], block, num_warps=4)
    return out
