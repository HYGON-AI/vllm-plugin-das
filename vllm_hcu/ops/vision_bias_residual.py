# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Retain both BF16 roundings while fusing vision bias and residual adds."""

import torch
import triton
import triton.language as tl


@triton.jit
def _bias_residual_kernel(X, BIAS, RESIDUAL, OUT, N, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < N
    x = tl.load(X + offset, mask, other=0).to(tl.float32)
    bias = tl.load(BIAS + offset % 1152, mask, other=0).to(tl.float32)
    residual = tl.load(RESIDUAL + offset, mask, other=0).to(tl.float32)
    intermediate = (x + bias).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + offset, (residual + intermediate).to(tl.bfloat16), mask)


def _bias_residual_impl(x, bias, residual, block=2048, warps=4):
    if not (
        x.ndim in (2, 3)
        and x.shape[-1] == 1152
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.device == x.device
        and residual.is_contiguous()
        and bias.shape == (1152,)
        and bias.dtype == x.dtype
        and bias.device == x.device
        and bias.is_contiguous()
    ):
        raise ValueError("vision bias/residual requires contiguous HCU BF16 width1152")
    out = torch.empty_like(x)
    if x.numel():
        _bias_residual_kernel[(triton.cdiv(x.numel(), block),)](
            x,
            bias,
            residual,
            out,
            x.numel(),
            block,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return out


@torch.library.custom_op("vllm_hcu::vision_bias_residual", mutates_args=())
def vision_bias_residual(
    x: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    return _bias_residual_impl(x, bias, residual)


@vision_bias_residual.register_fake
def _fake(x, bias, residual):
    return torch.empty_like(x)
