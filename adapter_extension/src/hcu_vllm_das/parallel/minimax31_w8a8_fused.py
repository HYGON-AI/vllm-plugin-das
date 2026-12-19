# SPDX-License-Identifier: Apache-2.0
"""MiniMax VERIFY W8A8 activation producers for symmetric per-token scales."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .minimax31_verify_int8 import VerifyTransposeInt8Kernel, supports_w8a8_fusion

# Row tile heights for exact coverage of each shared projection without padding.
_DOWN_TILE_ROWS = {64: 64, 80: 16, 96: 32, 128: 64, 144: 16}


@triton.jit
def _dequantize(acc, token_scale, channel_scale):
    # Match scaled_mm's two FP32 roundings before the BF16 projection boundary.
    # Pre-multiplying the scales can move a tie by one BF16 ULP.
    return ((acc.to(tl.float32) * token_scale) * channel_scale).to(tl.bfloat16)


@triton.jit
def _rescale_down(
    acc,
    token_scales,
    channel_scales,
    output,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = _dequantize(
        tl.load(acc + rows[:, None] + cols[None, :] * M),
        tl.load(token_scales + rows)[:, None],
        tl.load(channel_scales + cols)[None, :],
    )
    tl.store(output + rows[:, None] * N + cols[None, :], value)


def _rescale_down_output(acc, token_scales, channel_scales):
    # Transpose the [6144, M] BLAS result on store.
    n, m = acc.shape
    output = torch.empty((m, n), device=acc.device, dtype=torch.bfloat16)
    block = 64
    bm = _DOWN_TILE_ROWS[m]
    _rescale_down[(m // bm, n // block)](
        acc,
        token_scales,
        channel_scales,
        output,
        m,
        n,
        block,
        bm,
        num_warps=4,
    )
    return output


@triton.jit
def _swiglu_tile_amax(
    gate_up,
    token_scales,
    channel_scales,
    activation,
    amax,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    alpha,
    beta,
    limit,
    HAS_LIMIT: tl.constexpr,
):
    tile = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = columns[None, :] < N
    offsets = rows[:, None] + columns[None, :] * M
    scale = tl.load(token_scales + rows)[:, None]
    gate = _dequantize(
        tl.load(gate_up + offsets, mask, 0),
        scale,
        tl.load(channel_scales + columns, columns < N, 0.0)[None, :],
    ).to(tl.float32)
    up = _dequantize(
        tl.load(gate_up + offsets + N * M, mask, 0),
        scale,
        tl.load(channel_scales + N + columns, columns < N, 0.0)[None, :],
    ).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    value = (gate * tl.sigmoid(alpha * gate) * (up + beta)).to(tl.bfloat16)
    tl.store(activation + rows[:, None] * N + columns[None, :], value, mask)
    tl.store(amax + tile * M + rows, tl.max(tl.abs(value.to(tl.float32)), axis=1))


@triton.jit
def _quantize_with_tile_amax(
    activation,
    partials,
    output,
    scales,
    M: tl.constexpr,
    N: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK_TILES)
    amax = tl.max(tl.load(partials + tile * M + row, tile < TILES, 0.0), axis=0)
    inv = tl.div_rn(127.0, tl.where(amax == 0.0, 1.0, amax))
    i = tl.arange(0, BLOCK)
    value = tl.load(activation + row * N + i, i < N, 0.0).to(tl.float32)
    tl.store(output + row * N + i, libdevice.rint(value * inv).to(tl.int8), i < N)
    tl.store(scales + row, amax / 127.0)


def _swiglu_oai_int8_tiled(
    gate_up,
    token_scales,
    channel_scales,
    alpha,
    beta,
    limit,
):
    m = gate_up.shape[0]
    block_m = min(32, _DOWN_TILE_ROWS[m])
    block_n = 64
    n = gate_up.shape[1] // 2
    tiles = triton.cdiv(n, block_n)
    activation = torch.empty((m, n), device=gate_up.device, dtype=torch.bfloat16)
    amax = torch.empty((tiles, m), device=gate_up.device, dtype=torch.float32)
    q = torch.empty_like(activation, dtype=torch.int8)
    scales = torch.empty((m, 1), device=gate_up.device, dtype=torch.float32)
    _swiglu_tile_amax[(m // block_m, tiles)](
        gate_up,
        token_scales,
        channel_scales,
        activation,
        amax,
        m,
        n,
        block_m,
        block_n,
        float(alpha),
        float(beta),
        0.0 if limit is None else float(limit),
        limit is not None,
        num_warps=4,
    )
    _quantize_with_tile_amax[(m,)](
        activation,
        amax,
        q,
        scales,
        m,
        n,
        tiles,
        triton.next_power_of_2(n),
        triton.next_power_of_2(tiles),
        num_warps=4,
    )
    return q, scales


def _verify_kernel(proj):
    kernel = getattr(getattr(proj, "scheme", None), "kernel", None)
    return kernel if type(kernel) is VerifyTransposeInt8Kernel else None


def shared_w8a8_kernels(mlp, x):
    """Check both projection contracts before bypassing the two linear forwards."""
    if x.ndim != 2 or x.shape[0] not in _DOWN_TILE_ROWS or x.shape[1] != 6144:
        return None
    rows = x.shape[0]
    up, down = mlp.gate_up_proj, mlp.down_proj
    up_kernel, down_kernel = _verify_kernel(up), _verify_kernel(down)
    if (
        up_kernel is None
        or down_kernel is None
        # The fused INT32 path bypasses both projection kernels.
        or (rows == 128 and up_kernel._verify_solution is not None)
        or up.tp_size != 1
        or up.gather_output
        or up.bias is not None
        or down.tp_size != 1
        or not down.input_is_parallel
        or down.bias is not None
        or not up_kernel.supports_shape(up, x.shape, x.dtype, x.device, rows=rows)
        or not supports_w8a8_fusion(x.device)
        or not down_kernel.supports_shape(down, (rows, up.weight.shape[1] // 2), x.dtype, x.device, rows=rows)
    ):
        return None
    return up_kernel, down_kernel


def project_shared_gate_up(mlp, x, kernel):
    # Keep the transposed BLAS product in INT32. Fold its ordered rescale
    # into the existing SwiGLU tile to avoid another launch and BF16 buffer.
    q, scales = kernel._quantize(x)
    if (
        q.shape != x.shape
        or q.dtype != torch.int8
        or not q.is_contiguous()
        or scales.shape != (x.shape[0], 1)
        or scales.dtype != torch.float32
        or not scales.is_contiguous()
        or scales.device != x.device
        or q.device != x.device
    ):
        raise RuntimeError("unexpected shared VERIFY quantizer ABI")
    acc = torch._int_mm(mlp.gate_up_proj.weight.t(), q.t())
    return acc.t(), scales


def project_shared_down(mlp, gate_up, kernel):
    acc, token_scales = gate_up
    q, scales = _swiglu_oai_int8_tiled(
        acc,
        token_scales,
        mlp.gate_up_proj.weight_scale,
        mlp.swiglu_alpha,
        mlp.swiglu_beta,
        mlp.swiglu_limit,
    )
    weight, channel_scales, _, _, _ = kernel._get_layer_params(mlp.down_proj)
    down = torch._int_mm(weight.t(), q.t())
    return _rescale_down_output(down, scales, channel_scales)
