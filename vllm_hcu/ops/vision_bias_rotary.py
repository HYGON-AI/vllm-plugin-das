# SPDX-License-Identifier: BSD-3-Clause
# Rotary structure adapted from flash_attn.ops.triton.rotary, Copyright (c) 2023,
# Tri Dao. See vision_bias_rotary.LICENSE for the retained upstream license.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Prototype exact BF16 QKV bias with Q/K rotary and compact V output."""

import torch
import triton
import triton.language as tl


@triton.jit
def _bias_rotary_kernel(OUT, X, BIAS, COS, SIN, ROWS, BLOCK_M: tl.constexpr = 4):
    tile, which, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = (tile * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    col = tl.arange(0, 64)
    channel = which * 1152 + head * 72 + col
    index = row[:, None] * 3456 + channel[None, :]
    mask = (row[:, None] < ROWS) & (col[None, :] < 36)
    x0 = tl.load(X + index, mask, other=0).to(tl.float32)
    x1 = tl.load(X + index + 36, mask, other=0).to(tl.float32)
    b0 = tl.load(BIAS + channel, col < 36, other=0).to(tl.float32)
    b1 = tl.load(BIAS + channel + 36, col < 36, other=0).to(tl.float32)
    # The separate native BF16 bias add is rounded before rotary arithmetic.
    x0 = (x0 + b0[None, :]).to(tl.bfloat16).to(tl.float32)
    x1 = (x1 + b1[None, :]).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(COS + row[:, None] * 36 + col[None, :], mask, other=1).to(tl.float32)
    sin = tl.load(SIN + row[:, None] * 36 + col[None, :], mask, other=0).to(tl.float32)
    o0 = x0 * cos - x1 * sin
    o1 = x0 * sin + x1 * cos
    offset = (
        which.to(tl.int64) * ROWS * 1152
        + row[:, None] * 1152
        + head * 72
        + col[None, :]
    )
    tl.store(OUT + offset, o0, mask)
    tl.store(OUT + offset + 36, o1, mask)


@triton.jit
def _v_bias_kernel(OUT, X, BIAS, ELEMENTS, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // 1152, i % 1152
    x = tl.load(X + row * 3456 + 2304 + col, i < ELEMENTS, other=0).to(tl.float32)
    bias = tl.load(BIAS + 2304 + col, i < ELEMENTS, other=0).to(tl.float32)
    tl.store(OUT + i, (x + bias).to(tl.bfloat16), i < ELEMENTS)


def _bias_rotary_impl(qkv, bias, cos, sin, block_m=4):
    rows = qkv.shape[0]
    if not (
        qkv.ndim == 3
        and qkv.shape[1:] == (1, 3456)
        and qkv.dtype == torch.bfloat16
        and qkv.is_cuda
        and qkv.is_contiguous()
        and 0 < rows <= 524280
        and bias.shape == (3456,)
        and bias.dtype == qkv.dtype
        and bias.device == qkv.device
        and bias.is_contiguous()
        and cos.shape == sin.shape == (rows, 36)
        and cos.dtype == sin.dtype == qkv.dtype
        and cos.device == sin.device == qkv.device
        and cos.is_contiguous()
        and sin.is_contiguous()
    ):
        raise ValueError("unsupported qualified BF16 vision bias/rotary operands")
    rotated = torch.empty((2, rows, 16, 72), device=qkv.device, dtype=qkv.dtype)
    value = torch.empty((1, rows, 16, 72), device=qkv.device, dtype=qkv.dtype)
    _bias_rotary_kernel[(triton.cdiv(rows, block_m), 2, 16)](
        rotated,
        qkv,
        bias,
        cos,
        sin,
        rows,
        block_m,
        num_warps=4,
    )
    _v_bias_kernel[(triton.cdiv(rows * 1152, 4096),)](
        value,
        qkv,
        bias,
        rows * 1152,
        4096,
        num_warps=4,
    )
    return rotated, value


@torch.library.custom_op("vllm_hcu::vision_bias_rotary", mutates_args=())
def vision_bias_rotary(
    qkv: torch.Tensor, bias: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from .vision_strided_rotary import _rotary_block_m

    return _bias_rotary_impl(qkv, bias, cos, sin, _rotary_block_m(qkv.shape[0]))


@vision_bias_rotary.register_fake
def _fake(qkv, bias, cos, sin):
    rows = qkv.shape[0]
    return (
        torch.empty((2, rows, 16, 72), device=qkv.device, dtype=qkv.dtype),
        torch.empty((1, rows, 16, 72), device=qkv.device, dtype=qkv.dtype),
    )
