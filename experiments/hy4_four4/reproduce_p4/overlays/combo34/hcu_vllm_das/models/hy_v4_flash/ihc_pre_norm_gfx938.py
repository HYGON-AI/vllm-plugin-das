# SPDX-License-Identifier: Apache-2.0
"""GEMM-based iHC pre gates fused with the following input RMSNorm.

The Core/Triton iHC pre stage1 computes one fp32 dot product per token and
split, loading the full fp32 ``[8, 12288]`` weight matrix from cache for every
token.  For prefill batches (thousands of rows) that is both cache-bandwidth
bound and register heavy.  Here the weight is decomposed once into a bf16
high/low pair (``w ~= w_hi + w_lo``), packed into a ``[12288, 32]`` matrix,
and multiplied with tensor cores over ``BLOCK_M`` token tiles.  Stage2 then
loads the reduced channels once, rounds them to bf16 exactly like the Core
stage2 output buffer, and folds the following RMSNorm into the same pass.
"""
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .ihc_pre_gfx938 import tuned_pre

HIDDEN_SIZE = 3072
HC_MULT = 4
K_TOTAL = HIDDEN_SIZE * HC_MULT
MIX_COLS = 16
# Below this many rows the per-token Triton stage1 is faster than a 16-row
# GEMM tile; decode batches keep the tuned Core path.
MIN_FUSED_ROWS = 1024
_HY4_IHC_STAGE29 = os.getenv("HCU_HY4_FLASH_IHC_STAGE29") == "1"


@triton.jit
def _pre_stage1_gemm_mix(
    x_ptr,
    w_ptr,
    mix_ptr,
    ss_ptr,
    N,
    K_TOTAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # w [K, 32]: cols 0..3 pre_hi, 4..7 post_hi,
    #            8..11 pre_lo, 12..15 post_lo, 16..31 zero padding.
    pid_m = tl.program_id(0)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offsets < N
    n_offsets = tl.arange(0, 32)
    k_offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K_TOTAL, BLOCK_K):
        k = k0 + k_offsets
        k_mask = k < K_TOTAL
        x = tl.load(
            x_ptr + m_offsets[:, None].to(tl.int64) * K_TOTAL + k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + k[:, None].to(tl.int64) * 32 + n_offsets[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(x, w)
        xf = x.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=1)
    tl.store(
        mix_ptr + m_offsets[:, None].to(tl.int64) * 16 + n_offsets[None, :],
        acc,
        mask=m_mask[:, None] & (n_offsets[None, :] < 16),
    )
    tl.store(ss_ptr + m_offsets.to(tl.int64), sum_sq, mask=m_mask)


@triton.jit
def _post_pre_stage1_gemm_mix(
    x_ptr,
    residual_ptr,
    post_ptr,
    w_ptr,
    out_residual_ptr,
    mix_ptr,
    ss_ptr,
    N,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Apply iHC post and immediately project the updated residual.

    ``new_residual = bf16(post * x + residual)`` is stored once and also fed
    directly into the tensor-core projection and sum-of-squares, removing a
    full read of ``new_residual`` between the post and pre kernels.
    """
    pid_m = tl.program_id(0)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offsets < N
    m64 = m_offsets[:, None].to(tl.int64)
    n_offsets = tl.arange(0, 32)
    k_offsets = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K_TOTAL, BLOCK_K):
        channel = k0 // HIDDEN_SIZE
        d_offsets = (k0 % HIDDEN_SIZE) + k_offsets
        k = k0 + k_offsets
        k_mask = k < K_TOTAL
        mask = m_mask[:, None] & k_mask[None, :]
        residual = tl.load(
            residual_ptr + m64 * K_TOTAL + k[None, :],
            mask=mask,
            other=0.0,
        )
        x = tl.load(
            x_ptr + m64 * HIDDEN_SIZE + d_offsets[None, :],
            mask=mask,
            other=0.0,
        )
        gate = tl.load(
            post_ptr + m_offsets.to(tl.int64) * HC_MULT + channel,
            mask=m_mask,
            other=0.0,
        )
        value = (
            gate[:, None].to(tl.float32) * x.to(tl.float32)
            + residual.to(tl.float32)
        ).to(tl.bfloat16)
        tl.store(
            out_residual_ptr + m64 * K_TOTAL + k[None, :],
            value,
            mask=mask,
        )
        w = tl.load(
            w_ptr + k[:, None].to(tl.int64) * 32 + n_offsets[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(value, w)
        vf = value.to(tl.float32)
        sum_sq += tl.sum(vf * vf, axis=1)
    tl.store(
        mix_ptr + m_offsets[:, None].to(tl.int64) * 16 + n_offsets[None, :],
        acc,
        mask=m_mask[:, None] & (n_offsets[None, :] < 16),
    )
    tl.store(ss_ptr + m_offsets.to(tl.int64), sum_sq, mask=m_mask)


@triton.jit
def _ihc29_post_pre(
    x_ptr, residual_ptr, post_ptr, w_ptr, out_residual_ptr, mix_ptr, ss_ptr,
    N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Rows are guarded at dispatch. The largest offset at 10240 rows is
    # 125829119 BF16 elements, even when a final CTA is partly masked.
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    keep = row < N
    col = tl.arange(0, BLOCK_N)
    lane = tl.arange(0, 128)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Move the gate load out of the K loop. Each channel is exactly 24 tiles.
    # Do not interchange channel and tile loops; the dot/ss order is observable.
    for channel in tl.static_range(4):
        gate = tl.load(post_ptr + row * 4 + channel, mask=keep, other=0.).to(tl.float32)
        for d0 in range(0, 3072, 128):
            d = d0 + lane
            k = channel * 3072 + d
            residual = tl.load(residual_ptr + row[:, None] * 12288 + k[None, :],
                               mask=keep[:, None], other=0.)
            x = tl.load(x_ptr + row[:, None] * 3072 + d[None, :],
                        mask=keep[:, None], other=0.)
            y = (gate[:, None] * x.to(tl.float32) + residual.to(tl.float32)).to(tl.bfloat16)
            tl.store(out_residual_ptr + row[:, None] * 12288 + k[None, :],
                     y, mask=keep[:, None])
            # The packed weight stride stays 32, with columns 16:32 unused.
            w = tl.load(w_ptr + k[:, None] * 32 + col[None, :])
            acc += tl.dot(y, w)
            yf = y.to(tl.float32)
            sum_sq += tl.sum(yf * yf, axis=1)
    tl.store(mix_ptr + row[:, None] * 16 + col[None, :],
             acc, mask=keep[:, None] & (col[None, :] < 16))
    tl.store(ss_ptr + row, sum_sq, mask=keep)


@triton.jit
def _fused_pre_norm_stage2(
    y_ptr,
    mix_ptr,
    ss_ptr,
    scale_ptr,
    base_ptr,
    norm_weight_ptr,
    output_ptr,
    post_ptr,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    PRE_NORM_EPS: tl.constexpr,
    POST_NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    sum_squares = tl.load(ss_ptr + token_idx)
    mix_row = mix_ptr + token_idx * 16
    pre_mix = (
        tl.load(mix_row + hc_idx, mask=hc_mask, other=0.0)
        + tl.load(mix_row + 8 + hc_idx, mask=hc_mask, other=0.0)
    )
    post_mix = (
        tl.load(mix_row + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
        + tl.load(mix_row + 8 + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
    )
    reciprocal_rms = tl.rsqrt(sum_squares / K_TOTAL + PRE_NORM_EPS)
    pre_scale = tl.load(scale_ptr)
    post_scale = tl.load(scale_ptr + 1)
    pre_base = tl.load(base_ptr + hc_idx, mask=hc_mask, other=0.0)
    post_base = tl.load(base_ptr + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
    pre = tl.sigmoid(pre_mix * reciprocal_rms * pre_scale + pre_base) + HC_EPS
    post = (
        MAGNITUDE * tl.sigmoid(post_mix * reciprocal_rms * post_scale + post_base)
        + HC_EPS
    )
    tl.store(post_ptr + token_idx * HC_MULT + hc_idx, post, mask=hc_mask)

    y_row = y_ptr + token_idx * K_TOTAL
    offsets = tl.arange(0, BLOCK_D)
    hidden_mask = offsets < HIDDEN_SIZE
    output = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for channel_idx in tl.static_range(HC_MULT):
        channel = tl.load(
            y_row + channel_idx * HIDDEN_SIZE + offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        gate = tl.sum(tl.where(hc_idx == channel_idx, pre, 0.0), axis=0)
        output += gate * channel
    output_bf = output.to(output_ptr.dtype.element_ty)
    output_f = output_bf.to(tl.float32)
    output_sum_squares = tl.sum(
        tl.where(hidden_mask, output_f * output_f, 0.0), axis=0
    )
    reciprocal_rms = tl.rsqrt(output_sum_squares / HIDDEN_SIZE + POST_NORM_EPS)
    norm_weight = tl.load(
        norm_weight_ptr + offsets, mask=hidden_mask, other=0.0
    ).to(tl.float32)
    tl.store(
        output_ptr + token_idx * HIDDEN_SIZE + offsets,
        (output_f * reciprocal_rms * norm_weight).to(output_ptr.dtype.element_ty),
        mask=hidden_mask,
    )


def build_gemm_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack fp32 ``[8, 12288]`` hc_fn weight into bf16 hi/lo ``[12288, 32]``."""
    if (weight.ndim != 2 or weight.shape != (8, K_TOTAL)
            or weight.dtype != torch.float32):
        raise ValueError(f"Expected fp32 iHC weight (8, {K_TOTAL}), got "
                         f"{tuple(weight.shape)} {weight.dtype}")
    with torch.no_grad():
        wt = weight.detach().t().contiguous()
        hi = wt.to(torch.bfloat16)
        lo = (wt - hi.float()).to(torch.bfloat16)
        packed = torch.zeros((K_TOTAL, 32), dtype=torch.bfloat16,
                             device=weight.device)
        packed[:, 0:4] = hi[:, 0:4]
        packed[:, 4:8] = hi[:, 4:8]
        packed[:, 8:12] = lo[:, 0:4]
        packed[:, 12:16] = lo[:, 4:8]
    return packed


def _supported(x, weight, scale, base, norm_weight, packed, magnitude, hc_eps,
               pre_norm_eps, post_norm_eps):
    if not (x.is_cuda and x.ndim == 3 and x.shape[1:] == (HC_MULT, HIDDEN_SIZE)
            and x.dtype == torch.bfloat16 and x.is_contiguous()):
        return False
    device = x.device
    if not (weight.shape == (8, K_TOTAL) and weight.dtype == torch.float32
            and weight.is_contiguous() and weight.device == device
            and scale.shape == (2,) and scale.dtype == torch.float32
            and scale.is_contiguous() and scale.device == device
            and base.shape == (8,) and base.dtype == torch.float32
            and base.is_contiguous() and base.device == device):
        return False
    if not (norm_weight.shape == (HIDDEN_SIZE,)
            and norm_weight.dtype in (torch.bfloat16, torch.float32)
            and norm_weight.is_contiguous() and norm_weight.device == device):
        return False
    if not (packed.shape == (K_TOTAL, 32) and packed.dtype == torch.bfloat16
            and packed.is_contiguous() and packed.device == device):
        return False
    return True


def pre_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    packed: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    pre_norm_eps: float,
    post_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(rmsnorm(pre(x)), post_gates)`` with the Core fallback path."""
    n = x.shape[0]
    if n == 0:
        return (
            x.new_empty((0, HIDDEN_SIZE), dtype=x.dtype),
            x.new_empty((0, HC_MULT), dtype=torch.float32),
        )
    if (n < MIN_FUSED_ROWS
            or not _supported(x, weight, scale, base, norm_weight, packed,
                              magnitude, hc_eps, pre_norm_eps, post_norm_eps)):
        reduced, post = tuned_pre(
            x, weight, scale, base, magnitude, hc_eps, pre_norm_eps
        )
        normed = F.rms_norm(reduced, (HIDDEN_SIZE,), norm_weight, post_norm_eps)
        return normed, post
    mix = torch.empty((n, MIX_COLS), dtype=torch.float32, device=x.device)
    ss = torch.empty((n,), dtype=torch.float32, device=x.device)
    output = torch.empty((n, HIDDEN_SIZE), dtype=x.dtype, device=x.device)
    post = torch.empty((n, HC_MULT), dtype=torch.float32, device=x.device)
    if n >= 4096:
        block_m, block_k = 64, 64
    elif n >= 2048:
        block_m, block_k = 64, 128
    else:
        block_m, block_k = 16, 128
    _pre_stage1_gemm_mix[(triton.cdiv(n, block_m),)](
        x, packed, mix, ss, n,
        K_TOTAL=K_TOTAL, BLOCK_M=block_m, BLOCK_K=block_k,
        num_warps=4, num_stages=2, enable_fp_fusion=False,
    )
    _fused_pre_norm_stage2[(n,)](
        x, mix, ss, scale, base, norm_weight, output, post,
        HIDDEN_SIZE=HIDDEN_SIZE, K_TOTAL=K_TOTAL,
        HC_MULT=HC_MULT, HC_POW2=HC_MULT, BLOCK_D=4096,
        MAGNITUDE=magnitude, PRE_NORM_EPS=pre_norm_eps,
        POST_NORM_EPS=post_norm_eps, HC_EPS=hc_eps,
        num_warps=2, enable_fp_fusion=False,
    )
    return output, post


def _supported_post_pre(x, residual, post, weight, scale, base, norm_weight,
                        packed):
    if not (x.is_cuda and x.ndim == 2 and x.shape[1] == HIDDEN_SIZE
            and x.dtype == torch.bfloat16 and x.is_contiguous()):
        return False
    n = x.shape[0]
    if not (residual.is_cuda and residual.ndim == 3
            and residual.shape == (n, HC_MULT, HIDDEN_SIZE)
            and residual.dtype == x.dtype and residual.is_contiguous()
            and residual.device == x.device):
        return False
    if not (post.is_cuda and post.shape == (n, HC_MULT)
            and post.dtype == torch.float32 and post.is_contiguous()
            and post.device == x.device):
        return False
    return _supported(residual, weight, scale, base, norm_weight, packed,
                      0.0, 0.0, 0.0, 0.0)


def post_pre_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    packed: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    pre_norm_eps: float,
    post_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(new_residual, rmsnorm(pre(new_residual)), new_post_gates)``.

    Combines the iHC post update with the next boundary's GEMM pre+RMSNorm.
    Small batches and unsupported inputs fall back to the separate
    ``triton_ihc_post`` + ``pre_norm`` chain.
    """
    n = x.shape[0]
    if n == 0:
        return (
            torch.empty_like(residual),
            x.new_empty((0, HIDDEN_SIZE), dtype=x.dtype),
            x.new_empty((0, HC_MULT), dtype=torch.float32),
        )
    if (n < MIN_FUSED_ROWS
            or not _supported_post_pre(
                x, residual, post, weight, scale, base, norm_weight, packed)):
        from vllm.models.hy_v4.amd.triton_ihc import triton_ihc_post

        new_residual = triton_ihc_post(x, residual, post)
        normed, new_post = pre_norm(
            new_residual, weight, scale, base, norm_weight, packed,
            magnitude, hc_eps, pre_norm_eps, post_norm_eps,
        )
        return new_residual, normed, new_post
    new_residual = torch.empty_like(residual)
    mix = torch.empty((n, MIX_COLS), dtype=torch.float32, device=x.device)
    ss = torch.empty((n,), dtype=torch.float32, device=x.device)
    output = torch.empty((n, HIDDEN_SIZE), dtype=x.dtype, device=x.device)
    new_post = torch.empty((n, HC_MULT), dtype=torch.float32, device=x.device)
    if n >= 4096:
        block_m, block_k = 32, 128
    else:
        block_m, block_k = 16, 128
    # PCP4 padded rows for B40832 and the B40800 async candidate.
    if (_HY4_IHC_STAGE29 and n in (9348, 9349, 9352, 9358, 9361, 9365, 9366, 9368, 9369, 9370, 9390, 9406, 10158, 10164, 10176, 9362, 9363, 9364, 9367, 9392, 9408, 10204, 10206, 10208, 10210, 10212, 10214, 10216, 10218, 10220, 10222)
            and getattr(torch.cuda.get_device_properties(x.device),
                        "gcnArchName", "").split(":")[0] == "gfx938"
            and torch.cuda.get_device_properties(x.device).multi_processor_count == 64):
        _ihc29_post_pre[(triton.cdiv(n, 32),)](
            x, residual, post, packed, new_residual, mix, ss, n,
            BLOCK_M=32, BLOCK_N=16, num_warps=4, num_stages=2, enable_fp_fusion=False,
        )
    else:
        _post_pre_stage1_gemm_mix[(triton.cdiv(n, block_m),)](
            x, residual, post, packed, new_residual, mix, ss, n,
            HIDDEN_SIZE=HIDDEN_SIZE, K_TOTAL=K_TOTAL, HC_MULT=HC_MULT,
            BLOCK_M=block_m, BLOCK_K=block_k,
            num_warps=4, num_stages=2, enable_fp_fusion=False,
        )
    _fused_pre_norm_stage2[(n,)](
        new_residual, mix, ss, scale, base, norm_weight, output, new_post,
        HIDDEN_SIZE=HIDDEN_SIZE, K_TOTAL=K_TOTAL,
        HC_MULT=HC_MULT, HC_POW2=HC_MULT, BLOCK_D=4096,
        MAGNITUDE=magnitude, PRE_NORM_EPS=pre_norm_eps,
        POST_NORM_EPS=post_norm_eps, HC_EPS=hc_eps,
        num_warps=2, enable_fp_fusion=False,
    )
    return new_residual, output, new_post
