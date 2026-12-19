# SPDX-License-Identifier: Apache-2.0
"""Exact valid-prefix tail skipping for large Qwen4 QSA prefill on gfx938.

The independent kernel preserves the supported decode kernel definition and
its compiled artifacts. The owner selects this only for deterministic index
lists whose valid tokens precede their -1 padding.
"""
import os
import torch
from vllm.triton_utils import tl, triton
from .compat033_qsa_kernels import _qsa_fp8_expand_via_f32

@triton.jit
def _qsa_prefill_tail_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    USE_FP8_F32_BARRIER: tl.constexpr = False,
    SKIP_EMPTY_TAIL: tl.constexpr = False,
    ROW_GROUP: tl.constexpr = 0,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    if ROW_GROUP:
        flat = tl.program_id(0)
        row = (flat // (2 * ROW_GROUP)) * ROW_GROUP + flat % ROW_GROUP
        kv_head = (flat // ROW_GROUP) % 2
        if row >= num_rows:
            return
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if SKIP_EMPTY_TAIL:
        # The Qwen4 deterministic indexer emits valid tokens as a prefix.
        # Keep every occupied tile and the original within-tile arithmetic.
        starts = tl.arange(0, triton.next_power_of_2(NUM_TILES))
        first_tokens = tl.load(
            indices_ptr + row * stride_indices_row + starts * BLOCK_N,
            mask=starts * BLOCK_N < TOPK, other=-1,
        )
        useful_tiles = tl.max(tl.where(first_tokens >= 0, starts + 1, 0), 0)
        split_tile_end = tl.minimum(split_tile_end, useful_tiles)
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if IS_FP8:
            if USE_FP8_F32_BARRIER:
                keys = _qsa_fp8_expand_via_f32(keys)
                values = _qsa_fp8_expand_via_f32(values)
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (an fp8
            # QK dot measured slower and less accurate on the NVIDIA port).
            keys = keys.to(query.dtype)
            # Dequant V to fp16 for the PV dot: P <= 1 (online softmax) so
            # fp16 has the range, its wider mantissa is more accurate, and
            # the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


def prefill_attention(q, k, v, indices, table, requests, out, use_fp8_f32_barrier):
    if os.getenv('HCU_QWEN4_QSA_PREFILL_UNION', '0') == '1':
        from .low_latency_qsa_prefill_union import launch as union_launch
        result = union_launch(q, k, v, indices, table, requests, out, use_fp8_f32_barrier)
        if result is not None:
            return result
    rows, heads, dim = q.shape
    if (os.getenv('HCU_QWEN4_QSA_PREFILL_ROW_LOAD', '0') == '1'
            and 1024 <= rows <= 8192 and (heads, dim) == (16, 256)
            and q.dtype == torch.bfloat16 and q.stride(-1) == 1
            and k.dtype == v.dtype == torch.float8_e4m3fn
            and k.shape == v.shape and k.shape[2:] == (2, 256)
            and k.stride(-1) == v.stride(-1) == 1
            and os.getenv('HCU_QWEN4_QSA_PREFILL_PREFIX_PAIRS', '0') == '0'
            and os.getenv('HCU_QWEN4_QSA_PREFILL_ROW_ORDER', '0') == '0'):
        from .low_latency_qsa_prefill_rowload import launch
        return launch(q, k, v, indices, table, requests, out, use_fp8_f32_barrier)
    if (1024 <= rows <= 8192 and (heads, dim) == (16, 256)
            and q.dtype == torch.bfloat16
            and os.getenv('HCU_QWEN4_QSA_PREFILL_PREFIX_PAIRS', '0') == '1'):
        from .low_latency_qsa_prefill_prefix_pairs import launch
        result = launch(q, k, v, indices, table, requests, out,
                        barrier=use_fp8_f32_barrier)
        _prefix_pair_calls[rows] = _prefix_pair_calls.get(rows, 0) + 1
        return result
    row_group = (16 if (1024 <= rows <= 8192 and (heads, dim) == (16, 256)
                        and q.dtype == torch.bfloat16 and k.shape[2] == 2
                        and os.getenv('HCU_QWEN4_QSA_PREFILL_ROW_ORDER', '0') == '1') else 0)
    grid = ((triton.cdiv(rows, row_group) * row_group * 2, 1, 1)
            if row_group else (rows, k.shape[2], 1))
    _qsa_prefill_tail_kernel[grid](
        q, k, v, indices, table, requests, out, out, out,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), indices.stride(0),
        table.stride(0), out.stride(0), out.stride(1), rows,
        k.shape[0], table.shape[0], TOPK=indices.shape[1],
        PAGE_SIZE=k.shape[1], PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=heads // k.shape[2], HEAD_DIM=dim,
        NUM_QUERY_HEADS=heads, NUM_SPLITS=1,
        NUM_TILES=triton.cdiv(indices.shape[1], 64),
        BLOCK_M=16, BLOCK_N=64, IS_FP8=True,
        USE_FP8_F32_BARRIER=use_fp8_f32_barrier,
        SKIP_EMPTY_TAIL=True, ROW_GROUP=row_group, num_warps=4, num_stages=1,
    )
    if row_group:
        _row_order_calls[rows] = _row_order_calls.get(rows, 0) + 1
    return out


_row_order_calls = {}
_prefix_pair_calls = {}


def prefix_pair_audit():
    return dict(enabled=os.getenv('HCU_QWEN4_QSA_PREFILL_PREFIX_PAIRS', '0') == '1',
                calls=dict(_prefix_pair_calls), decode_unchanged=True,
                extra_persistent_gpu_bytes=0, scratch_bytes_per_query_row=8, query_rows_per_group=4,
                selection='Validated compatible same-request selection groups; four query rows aligned with compressed-token boundaries; native sparse fallback')


def row_order_audit():
    return dict(enabled=os.getenv('HCU_QWEN4_QSA_PREFILL_ROW_ORDER', '0') == '1',
                calls=dict(_row_order_calls), row_group=16, supported_rows=[1024, 8192],
                decode_unchanged=True, extra_persistent_gpu_bytes=0, scratch_bytes=0,
                arithmetic='Native QK, PV, softmax, scale and reduction order unchanged',
                selection='Sixteen query rows, then the other KV head; padded CTAs return before metadata loads')
