# SPDX-License-Identifier: Apache-2.0
"""Graph-safe decode for the GLM pooled index's 16x16 SHUFFLE cache."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _score(q, cache, scales, weights, lengths, tables, result,
           q_batch, q_step, q_head, cache_stride, scale_stride,
           weight_stride, table_stride, result_stride, max_len, columns,
           PAGE: tl.constexpr, STEPS: tl.constexpr, PER_ROW: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    batch = row // STEPS
    step = row % STEPS
    if PER_ROW:
        length = tl.load(lengths + row)
    else:
        length = tl.load(lengths + batch) - STEPS + step + 1
    pos = tl.arange(0, PAGE)
    col = block * PAGE + pos
    valid = (col < length) & (col < max_len) & (block < columns)
    scores = tl.full((PAGE,), -float("inf"), tl.float32)
    if (block * PAGE < length) & (block < columns):
        page = tl.load(tables + batch * table_stride + block).to(tl.int64)
        heads = tl.arange(0, 32)
        d = tl.arange(0, 128)
        query = tl.load(q + batch * q_batch + step * q_step +
                        heads[:, None] * q_head + d[None, :])
        # Physical byte indices are [token//16, dim//16, token%16, dim%16].
        row_offset = (pos // 16) * 2048 + (pos % 16) * 16
        dim_offset = (d // 16) * 256 + d % 16
        keys = tl.load(cache + page * cache_stride + row_offset[:, None] +
                       dim_offset[None, :], mask=valid[:, None], other=0.)
        scale = tl.load(scales + page * scale_stride + PAGE * 32 + pos,
                        mask=valid, other=0.)
        weight = tl.load(weights + row * weight_stride + heads).to(tl.float32)
        # FP8 values are exactly representable as BF16 on both HCU families.
        dot = tl.dot(keys.to(tl.bfloat16), tl.trans(query.to(tl.bfloat16)))
        sums = tl.sum(tl.maximum(dot, 0.) * weight[None, :], axis=1)
        scores = tl.where(valid, sums * scale, -float("inf"))
    tl.store(result + row * result_stride + col, scores, mask=col < max_len)


def shuffled_logits(q, cache, weights, lengths, tables, schedule, max_model_len):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import FP8_DTYPE

    batch, steps, heads, dim = q.shape
    page = cache.shape[1]
    rows = batch * steps
    if (page not in (32, 64) or heads != 32 or dim != 128 or cache.dtype != torch.uint8
            or q.stride(-1) != 1 or weights.stride(-1) != 1 or tables.stride(-1) != 1
            or lengths.numel() not in (batch, rows) or tables.shape[0] < batch
            or weights.shape != (rows, heads)):
        raise ValueError("Unexpected GLM5Next SHUFFLE decode geometry")
    flat = cache.view(cache.shape[0], page * (dim + 4))
    keys = flat.view(FP8_DTYPE)
    scales = flat.view(torch.float32)
    out = torch.empty((rows, max_model_len), dtype=torch.float32, device=q.device)
    if rows and max_model_len:
        _score[(rows, triton.cdiv(max_model_len, page))](
            q, keys, scales, weights, lengths.reshape(-1).contiguous(), tables, out,
            *q.stride()[:3], keys.stride(0), scales.stride(0), weights.stride(0),
            tables.stride(0), out.stride(0), max_model_len, tables.shape[1],
            PAGE=page, STEPS=steps, PER_ROW=lengths.numel() == rows,
        )
    return out
