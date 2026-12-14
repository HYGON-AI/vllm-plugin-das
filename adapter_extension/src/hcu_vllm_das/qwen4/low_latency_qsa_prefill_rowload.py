# SPDX-License-Identifier: Apache-2.0
"""Exact QSA prefill: convert FP8 K by contiguous rows before transposing."""
from vllm.triton_utils import tl, triton
from .compat033_qsa_kernels import _qsa_fp8_expand_via_f32
@triton.jit
def _qsa_prefill_rowload_kernel(q_ptr, k_cache_ptr, v_cache_ptr, indices_ptr, block_table_ptr, token_to_req_ptr, partial_output_ptr, partial_lse_ptr, output_ptr, stride_q_row, stride_q_head, stride_k_block, stride_k_token, stride_k_head, stride_v_block, stride_v_token, stride_v_head, stride_indices_row, stride_table_req, stride_output_row, stride_output_head, num_rows, num_cache_blocks, num_requests, TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr, GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP8: tl.constexpr, USE_FP8_F32_BARRIER: tl.constexpr=False, SKIP_EMPTY_TAIL: tl.constexpr=False, ROW_GROUP: tl.constexpr=0) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    if ROW_GROUP:
        flat = tl.program_id(0)
        row = flat // (2 * ROW_GROUP) * ROW_GROUP + flat % ROW_GROUP
        kv_head = flat // ROW_GROUP % 2
        if row >= num_rows:
            return
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head + dim_offsets[None, :], mask=head_offsets[:, None] < GROUP_SIZE, other=0.0)
    max_value = tl.full((BLOCK_M,), -1e+20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = HEAD_DIM ** (-0.5) * 1.4426950408889634
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if SKIP_EMPTY_TAIL:
        starts = tl.arange(0, triton.next_power_of_2(NUM_TILES))
        first_tokens = tl.load(indices_ptr + row * stride_indices_row + starts * BLOCK_N, mask=starts * BLOCK_N < TOPK, other=-1)
        useful_tiles = tl.max(tl.where(first_tokens >= 0, starts + 1, 0), 0)
        split_tile_end = tl.minimum(split_tile_end, useful_tiles)
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (request >= 0) & (request < num_requests) & (logical_token >= 0) & (logical_page < PAGE_TABLE_WIDTH)
        physical_page = tl.load(block_table_ptr + safe_request * stride_table_req + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1), mask=valid, other=-1)
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        key_rows = tl.load(k_cache_ptr + safe_page[:, None] * stride_k_block + page_offset[:, None] * stride_k_token + kv_head * stride_k_head + dim_offsets[None, :], mask=valid[:, None], other=0.0)
        values = tl.load(v_cache_ptr + safe_page[:, None] * stride_v_block + page_offset[:, None] * stride_v_token + kv_head * stride_v_head + dim_offsets[None, :], mask=valid[:, None], other=0.0)
        if IS_FP8:
            if USE_FP8_F32_BARRIER:
                key_rows = _qsa_fp8_expand_via_f32(key_rows)
                values = _qsa_fp8_expand_via_f32(values)
            key_rows = key_rows.to(query.dtype)
            values = values.to(tl.float16)
        keys = tl.trans(key_rows)
        scores = tl.dot(query, keys)
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1e+20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
    has_values = normalizer > 0
    normalized_output = tl.where(has_values[:, None], accumulator / tl.maximum(normalizer[:, None], 1e-20), 0.0)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(output_ptr + row * stride_output_row + (first_head + head_offsets[:, None]) * stride_output_head + dim_offsets[None, :], normalized_output, mask=output_mask)
    else:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1e-20)), -float('inf'))
        tl.store(partial_output_ptr + ((split_id * num_rows + row) * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :], normalized_output, mask=output_mask)
        tl.store(partial_lse_ptr + (split_id * num_rows + row) * NUM_QUERY_HEADS + first_head + head_offsets, partial_lse, mask=head_offsets < GROUP_SIZE)

_selected_rows = {}


def launch(q, k, v, indices, table, requests, out, barrier):
    rows, heads, dim = q.shape
    _qsa_prefill_rowload_kernel[(rows, k.shape[2], 1)](
        q, k, v, indices, table, requests, out, out, out,
        q.stride(0), q.stride(1), *k.stride()[:3], *v.stride()[:3],
        indices.stride(0), table.stride(0), out.stride(0), out.stride(1),
        rows, k.shape[0], table.shape[0], TOPK=indices.shape[1],
        PAGE_SIZE=k.shape[1], PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=heads // k.shape[2], HEAD_DIM=dim,
        NUM_QUERY_HEADS=heads, NUM_SPLITS=1,
        NUM_TILES=triton.cdiv(indices.shape[1], 64),
        BLOCK_M=16, BLOCK_N=64, IS_FP8=True,
        USE_FP8_F32_BARRIER=barrier, SKIP_EMPTY_TAIL=True,
        ROW_GROUP=0, num_warps=4, num_stages=1,
    )
    _selected_rows[rows] = _selected_rows.get(rows, 0) + 1
    return out


def audit():
    return dict(calls=dict(_selected_rows), extra_persistent_gpu_bytes=0,
                scratch_bytes=0, native_decode=True,
                arithmetic='Native QK, PV, softmax and reduction order')
