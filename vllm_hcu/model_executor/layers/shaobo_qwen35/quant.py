# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import triton
import triton.language as tl


@triton.jit
def _two_widths(x, y, s, big: tl.constexpr, tail: tl.constexpr):
    r = tl.program_id(0)
    i = r * (big + tail) + tl.arange(0, big)
    j = r * (big + tail) + big + tl.arange(0, tail)
    u = tl.load(x + i).to(tl.float32)
    v = tl.load(x + j).to(tl.float32)
    a = tl.maximum(tl.max(tl.abs(u), 0), tl.max(tl.abs(v), 0))
    scale = tl.maximum(a / 448.0, 1.0 / (448.0 * 512.0))
    tl.store(s + r, scale)
    tl.store(
        y + i,
        tl.minimum(448.0, tl.maximum(-448.0, tl.div_rn(u, scale))).to(tl.float8e4nv),
    )
    tl.store(
        y + j,
        tl.minimum(448.0, tl.maximum(-448.0, tl.div_rn(v, scale))).to(tl.float8e4nv),
    )


def quant_pair(x, warps=8):
    if not (
        x.is_cuda
        and torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx946")
        and x.ndim == 2
        and x.shape[0] in (1, 2, 4, 8, 16, 32, 64, 128, 256)
        and x.shape[1] in (5120, 6144, 17408)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and warps in (4, 8, 16)
    ):
        return None
    m, k = x.shape
    n = 16384 if k == 17408 else 4096
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    _two_widths[(m,)](x, q, s, n, k - n, num_warps=warps, enable_fp_fusion=False)
    return q, s


@triton.jit
def _gate(x, qkv, y, s, block: tl.constexpr, with_quant: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    mask = col < 6144
    off = row * 6144 + col
    # [Q0, gate0, ..., Q23, gate23, K, V]
    g = tl.load(qkv + row * 14336 + (col // 256) * 512 + 256 + col % 256, mask, 0.0).to(
        tl.float32
    )
    v = tl.load(x + off, mask, 0.0).to(tl.float32)
    gate = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    result = (gate * v).to(tl.bfloat16)
    if with_quant:
        f = result.to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(f), 0) / 448.0, 1.0 / (448.0 * 512.0))
        tl.store(s + row, scale)
        z = tl.minimum(448.0, tl.maximum(-448.0, tl.div_rn(f, scale)))
        tl.store(y + off, z.to(tl.float8e4nv), mask)
    else:
        tl.store(y + off, result, mask)


def gate(x, packed, fuse=False):
    if not (
        x.is_cuda
        and x.device == packed.device
        and torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx946")
        and x.ndim == 2
        and x.shape[1] == 6144
        and x.shape[0] in (1, 2, 4, 8, 16, 32, 64, 128, 256)
        and packed.shape == (x.shape[0], 14336)
        and x.is_contiguous()
        and packed.is_contiguous()
        and x.dtype == packed.dtype == torch.bfloat16
    ):
        return None
    m = x.shape[0]
    block = 8192 if fuse else 1024
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn if fuse else x.dtype)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32) if fuse else None
    _gate[(m, triton.cdiv(6144, block))](
        x, packed, y, s, block, fuse, num_warps=8 if fuse else 4, enable_fp_fusion=False
    )
    return (y, s) if fuse else y
