# SPDX-License-Identifier: Apache-2.0
"""Short IndexPool MRoPE. Keep Torch trig and the original FP32 rounding."""

import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _angles(P, INV, OUT, A: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, 32)
    axis = tl.where(c < 30, c % 3, 0)
    pos = tl.load(P + axis * A + row * B).to(tl.float32)
    inv = tl.load(INV + c)
    tl.store(OUT + row * 32 + c, pos * inv)


@triton.jit
def _apply(X, C, S, Y, HEADS: tl.constexpr):
    i = tl.program_id(0)
    row = i // HEADS
    col = tl.arange(0, 128)
    base = i * 128
    j = col % 32
    a = tl.load(X + base + 64 + j * 2).to(tl.float32)
    b = tl.load(X + base + 65 + j * 2).to(tl.float32)
    c = tl.load(C + row * 32 + j)
    s = tl.load(S + row * 32 + j)
    original = tl.load(X + base + col).to(tl.float32)
    rot = tl.where(col < 96, a * c + (-b) * s, b * c + a * s)
    tl.store(Y + base + col, tl.where(col < 64, original, rot))


def inverse(device, theta):
    return theta ** (-torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64)


def rotate(x, positions, inv):
    rows = x.shape[0]
    if (
        inv is None
        or not x.is_cuda
        or not 1 <= rows <= 128
        or x.shape[1:] not in ((128,), (16, 128))
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or positions.shape != (3, rows)
        or positions.dtype not in (torch.int64, torch.int32)
        or inv.device != x.device
        or positions.device != x.device
        or inv.shape != (32,)
        or inv.dtype != torch.float32
        or not inv.is_contiguous()
    ):
        return None
    angles = torch.empty((rows, 32), dtype=torch.float32, device=x.device)
    _angles[(rows,)](positions, inv, angles, *positions.stride(), num_warps=1)
    out = torch.empty_like(x)
    heads = x.numel() // (rows * 128)
    _apply[(rows * heads,)](
        x, angles.cos(), angles.sin(), out, heads, num_warps=1, enable_fp_fusion=False
    )
    return out


_frequencies = {}
_seen = set()


def rotate_short(x, positions, rope_dim, parameters):
    if (
        rope_dim != 64
        or not x.is_cuda
        or x.shape[0] > 128
        or x.shape[0] < 1
        or parameters.get("rope_type", "default") != "default"
        or not parameters.get("mrope_interleaved", True)
        or tuple(parameters.get("mrope_section") or ()) != (12, 10, 10)
        or positions.ndim != 2
    ):
        return None
    theta = parameters.get("rope_theta", 10000.0)
    if theta not in (10000.0, 10000000.0):
        return None
    key = (x.device, theta)
    inv = _frequencies.get(key)
    if inv is None:
        inv = inverse(x.device, theta)
        # Don't retain graph-private tensors. Each worker warms on its own stream.
        if not torch.cuda.is_current_stream_capturing():
            _frequencies[key] = inv
    y = rotate(x, positions, inv)
    if y is not None:
        capture = torch.cuda.is_current_stream_capturing()
        stamp = (x.ndim, capture)
        if stamp not in _seen:
            _seen.add(stamp)
            logging.getLogger("vllm").info(
                "HY4 IndexPool fused MRoPE x=%s theta=%s capture=%s",
                tuple(x.shape),
                theta,
                capture,
            )
    return y
