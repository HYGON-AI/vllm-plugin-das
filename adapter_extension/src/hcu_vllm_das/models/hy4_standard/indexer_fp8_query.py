# SPDX-License-Identifier: Apache-2.0
"""Pack HY4 rope/nope views directly into the Indexer's FP8 query."""

import torch
from vllm.model_executor.layers.quantization.utils.fp8_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_query(
    Q_NOPE, Q_PE, WEIGHT, OUT, SCALED_WEIGHT,
    NOPE_ROW: tl.constexpr, NOPE_HEAD: tl.constexpr,
    PE_ROW: tl.constexpr, PE_HEAD: tl.constexpr, WEIGHT_ROW: tl.constexpr,
    FP8_MIN: tl.constexpr, FP8_MAX: tl.constexpr, SOFTMAX_SCALE: tl.constexpr,
    HEAD_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.arange(0, 32)
    col = tl.arange(0, 128)
    nope = tl.load(
        Q_NOPE + row * NOPE_ROW + head[:, None] * NOPE_HEAD + col[None, :],
        col[None, :] < 64, other=0,
    ).to(tl.float32)
    rope = tl.load(
        Q_PE + row * PE_ROW + head[:, None] * PE_HEAD + col[None, :] - 64,
        col[None, :] >= 64, other=0,
    ).to(tl.float32)
    query = tl.where(col[None, :] < 64, nope, rope)
    peak = tl.max(tl.abs(query), axis=1)
    scales = tl.exp2(tl.ceil(tl.log2(tl.maximum(peak / FP8_MAX, 1e-10))))
    normalized = tl.clamp(query / scales[:, None], FP8_MIN, FP8_MAX)
    tl.store(OUT + (row * 32 + head[:, None]) * 128 + col[None, :], normalized)
    weights = tl.load(WEIGHT + row * WEIGHT_ROW + head).to(tl.float32)
    tl.store(SCALED_WEIGHT + row * 32 + head, weights * scales * SOFTMAX_SCALE * HEAD_SCALE)


def pack_query(q_nope, q_pe, weights, softmax_scale):
    rows = q_nope.shape[0]
    fp8 = torch.empty((rows, 32, 128), device=q_nope.device, dtype=current_platform.fp8_dtype())
    scaled = torch.empty((rows, 32), device=q_nope.device, dtype=torch.float32)
    _pack_query[(rows,)](
        q_nope, q_pe, weights, fp8, scaled, q_nope.stride(0), q_nope.stride(1),
        q_pe.stride(0), q_pe.stride(1), weights.stride(0),
        *get_fp8_min_max(), softmax_scale, 32**-0.5, num_warps=4,
        enable_fp_fusion=False,
    )
    return fp8, scaled
