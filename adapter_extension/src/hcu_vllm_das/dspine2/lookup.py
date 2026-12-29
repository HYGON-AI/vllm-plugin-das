# SPDX-License-Identifier: Apache-2.0
"""Avoid materializing BF16 and FP32 copies of the shortlisted weight rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score(w, idx, x, dst, stride: tl.constexpr, count: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 2048)
    token = tl.load(idx + row)
    a = tl.load(w + token * stride + cols).to(tl.float32)
    b = tl.load(x + (row // count) * 2048 + cols).to(tl.float32)
    tl.store(dst + row, tl.sum(a * b, axis=0))


@triton.jit
def _reduce(w, idx, prob, dst, stride: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.zeros((32, 64), tl.float32)
    for i in range(16):
        offsets = row * 512 + i * 32 + tl.arange(0, 32)
        tokens = tl.load(idx + offsets)
        weights = tl.load(prob + offsets).to(tl.float32)
        emb = tl.load(w + tokens[:, None] * stride + cols[None, :])
        acc += emb.to(tl.float32) * weights[:, None]
    tl.store(dst + row * 2048 + cols, tl.sum(acc, axis=0))


def score(weight, ids, query):
    if (
        weight.ndim != 2
        or weight.size(1) != 2048
        or weight.stride(1) != 1
        or query.shape != (*ids.shape[:-1], 2048)
        or query.device != ids.device
        or weight.device != ids.device
        or ids.dtype != torch.long
    ):
        raise ValueError(
            "DSpine2 score requires row-contiguous width-2048 vocabulary and matching queries"
        )
    result = torch.empty(ids.shape, device=ids.device, dtype=torch.float32)
    _score[(ids.numel(),)](
        weight,
        ids.contiguous(),
        query.contiguous(),
        result,
        weight.stride(0),
        ids.shape[-1],
        num_warps=4,
    )
    return result


def reduce_embedding(weight, ids, prob):
    if (
        weight.ndim != 2
        or weight.size(1) != 2048
        or weight.stride(1) != 1
        or ids.size(-1) != 512
        or prob.shape != ids.shape
        or prob.device != ids.device
        or weight.device != ids.device
        or ids.dtype != torch.long
    ):
        raise ValueError(
            "DSpine2 embedding requires 512 candidates and row-contiguous width-2048 weights"
        )
    result = torch.empty(
        (*ids.shape[:-1], 2048), device=ids.device, dtype=torch.float32
    )
    _reduce[(ids.numel() // 512, 32)](
        weight,
        ids.contiguous(),
        prob.contiguous(),
        result,
        weight.stride(0),
        num_warps=4,
    )
    return result
