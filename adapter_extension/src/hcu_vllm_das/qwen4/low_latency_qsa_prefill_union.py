# SPDX-License-Identifier: Apache-2.0
"""QSA prefill query pairing with GPU-validated selection unions and native fallback."""
from collections import Counter
import torch
from vllm.triton_utils import tl, triton
from .compat033_qsa_kernels import _qsa_fp8_expand_via_f32

@triton.jit
def _qsa_prepare_pair_union(idx, requests, groups, masks, counts, eligible,
                            num_rows, num_requests, stride_idx,
                            pitch: tl.constexpr, TOPK: tl.constexpr):
    pair = tl.program_id(0)
    lane = tl.arange(0, 2048)
    which = lane // 1024
    slot = lane % 1024
    row = pair * 2 + which
    col = slot * 4
    base = row * stride_idx
    a = tl.load(idx + base + col, (row < num_rows) & (col < TOPK), -1)
    b = tl.load(idx + base + col + 1, (row < num_rows) & (col + 1 < TOPK), -1)
    c = tl.load(idx + base + col + 2, (row < num_rows) & (col + 2 < TOPK), -1)
    e = tl.load(idx + base + col + 3, (row < num_rows) & (col + 3 < TOPK), -1)
    prev = tl.load(idx + base + col - 4, (row < num_rows) & (slot > 0) & (col - 4 < TOPK), -1)
    after = tl.load(idx + base + col + 4, (row < num_rows) & (col + 4 < TOPK), -1)
    bits = (a >= 0).to(tl.int32) + (b >= 0).to(tl.int32) * 2 + (c >= 0).to(tl.int32) * 4 + (e >= 0).to(tl.int32) * 8
    good = ((bits == 0) | (bits == 1) | (bits == 3) | (bits == 7) | (bits == 15))
    good &= (a < 0) | ((a % 4 == 0) & (a < 8388608))
    good &= (b < 0) | (b == a + 1)
    good &= (c < 0) | (c == a + 2)
    good &= (e < 0) | (e == a + 3)
    good &= (a < 0) | (slot == 0) | ((prev >= 0) & (a > prev))
    good &= (bits == 15) | (after < 0)
    req0 = tl.load(requests + pair * 2)
    req1 = tl.load(requests + pair * 2 + 1, pair * 2 + 1 < num_rows, -1)
    ok = (pair * 2 + 1 < num_rows) & (req0 == req1) & (req0 >= 0) & (req0 < num_requests) & (tl.sum((~good).to(tl.int32)) == 0)
    encoded = tl.where((a >= 0) & ok, ((a // 4) << 8) | (bits << (which * 4)), 2147483647)
    ordered = tl.sort(encoded, descending=False)
    gid = ordered >> 8
    previous = tl.gather(ordered, tl.maximum(lane - 1, 0), axis=0) >> 8
    following = tl.gather(ordered, tl.minimum(lane + 1, 2047), axis=0)
    unique = (ordered != 2147483647) & ((lane == 0) | (gid != previous))
    member = (ordered & 255) | tl.where((following >> 8) == gid, following & 255, 0)
    dest = tl.cumsum(unique.to(tl.int32)) - 1
    tl.store(groups + pair * pitch + dest, gid, unique)
    tl.store(masks + pair * pitch + dest, member, unique)
    tl.store(counts + pair, tl.sum(unique.to(tl.int32)))
    tl.store(eligible + pair, ok.to(tl.int32))


@triton.jit
def _qsa_pair_union_attention(q_ptr, k_cache_ptr, v_cache_ptr, indices_ptr, block_table_ptr, token_to_req_ptr, partial_output_ptr, partial_lse_ptr, output_ptr, membership_ptr, count_ptr, eligible_ptr, stride_q_row, stride_q_head, stride_k_block, stride_k_token, stride_k_head, stride_v_block, stride_v_token, stride_v_head, stride_indices_row, stride_table_req, stride_output_row, stride_output_head, num_rows, num_cache_blocks, num_requests, TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr, GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP8: tl.constexpr, USE_FP8_F32_BARRIER: tl.constexpr=False, SKIP_EMPTY_TAIL: tl.constexpr=False, ROW_GROUP: tl.constexpr=0) -> None:
    if tl.load(eligible_ptr + tl.program_id(0)) == 0:
        return
    row = tl.program_id(0) * 2
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(q_ptr + (row + head_offsets[:, None] // GROUP_SIZE) * stride_q_row + (first_head + head_offsets[:, None] % GROUP_SIZE) * stride_q_head + dim_offsets[None, :], mask=head_offsets[:, None] < GROUP_SIZE * 2, other=0.0)
    max_value = tl.full((BLOCK_M,), -1e+20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = HEAD_DIM ** (-0.5) * 1.4426950408889634
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    split_tile_end = tl.cdiv(tl.load(count_ptr + row // 2) * 4, BLOCK_N)
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        group_id = tl.load(indices_ptr + row // 2 * stride_indices_row + columns // 4, mask=columns < tl.load(count_ptr + row // 2) * 4, other=-1)
        membership = tl.load(membership_ptr + row // 2 * stride_indices_row + columns // 4, mask=columns < tl.load(count_ptr + row // 2) * 4, other=0)
        logical_token = tl.where(group_id >= 0, group_id * 4 + columns % 4, -1)
        allowed = membership[None, :] >> head_offsets[:, None] // GROUP_SIZE * 4 + columns[None, :] % 4 & 1 != 0
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (request >= 0) & (request < num_requests) & (logical_token >= 0) & (logical_page < PAGE_TABLE_WIDTH)
        physical_page = tl.load(block_table_ptr + safe_request * stride_table_req + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1), mask=valid, other=-1)
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(k_cache_ptr + safe_page[None, :] * stride_k_block + page_offset[None, :] * stride_k_token + kv_head * stride_k_head + dim_offsets[:, None], mask=valid[None, :], other=0.0)
        values = tl.load(v_cache_ptr + safe_page[:, None] * stride_v_block + page_offset[:, None] * stride_v_token + kv_head * stride_v_head + dim_offsets[None, :], mask=valid[:, None], other=0.0)
        if IS_FP8:
            if USE_FP8_F32_BARRIER:
                keys = _qsa_fp8_expand_via_f32(keys)
                values = _qsa_fp8_expand_via_f32(values)
            keys = keys.to(query.dtype)
            values = values.to(tl.float16)
        scores = tl.dot(query, keys)
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :] & allowed, scores, -1e+20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :] & allowed, tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
    has_values = normalizer > 0
    normalized_output = tl.where(has_values[:, None], accumulator / tl.maximum(normalizer[:, None], 1e-20), 0.0)
    output_mask = head_offsets[:, None] < GROUP_SIZE * 2
    if NUM_SPLITS == 1:
        tl.store(output_ptr + (row + head_offsets[:, None] // GROUP_SIZE) * stride_output_row + (first_head + head_offsets[:, None] % GROUP_SIZE) * stride_output_head + dim_offsets[None, :], normalized_output, mask=output_mask)
    else:
        partial_lse = tl.where(has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1e-20)), -float('inf'))
        tl.store(partial_output_ptr + ((split_id * num_rows + row) * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM + dim_offsets[None, :], normalized_output, mask=output_mask)
        tl.store(partial_lse_ptr + (split_id * num_rows + row) * NUM_QUERY_HEADS + first_head + head_offsets, partial_lse, mask=head_offsets < GROUP_SIZE)

@triton.jit
def _qsa_pair_union_fallback(q_ptr, k_cache_ptr, v_cache_ptr, indices_ptr, block_table_ptr, token_to_req_ptr, partial_output_ptr, partial_lse_ptr, output_ptr, eligible_ptr, stride_q_row, stride_q_head, stride_k_block, stride_k_token, stride_k_head, stride_v_block, stride_v_token, stride_v_head, stride_indices_row, stride_table_req, stride_output_row, stride_output_head, num_rows, num_cache_blocks, num_requests, TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr, GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP8: tl.constexpr, USE_FP8_F32_BARRIER: tl.constexpr=False, SKIP_EMPTY_TAIL: tl.constexpr=False, ROW_GROUP: tl.constexpr=0) -> None:
    if tl.load(eligible_ptr + tl.program_id(0) // 2) != 0:
        return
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
        keys = tl.load(k_cache_ptr + safe_page[None, :] * stride_k_block + page_offset[None, :] * stride_k_token + kv_head * stride_k_head + dim_offsets[:, None], mask=valid[None, :], other=0.0)
        values = tl.load(v_cache_ptr + safe_page[:, None] * stride_v_block + page_offset[:, None] * stride_v_token + kv_head * stride_v_head + dim_offsets[None, :], mask=valid[:, None], other=0.0)
        if IS_FP8:
            if USE_FP8_F32_BARRIER:
                keys = _qsa_fp8_expand_via_f32(keys)
                values = _qsa_fp8_expand_via_f32(values)
            keys = keys.to(query.dtype)
            values = values.to(tl.float16)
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

_calls = Counter()

def launch(q, k, v, indices, table, requests, out, barrier):
    rows, heads, dim = q.shape
    if not (1024 <= rows <= 16384 and (heads, dim) == (16, 256)
            and q.dtype == out.dtype == torch.bfloat16
            and k.dtype == v.dtype == torch.float8_e4m3fn
            and k.shape == v.shape and k.shape[2:] == (2, 256)
            and indices.shape == (rows, 2051)
            and indices.dtype == table.dtype == requests.dtype == torch.int32
            and requests.shape == (rows,) and requests.is_contiguous()
            and all(t.stride(-1) == 1 for t in (q, k, v, indices, table, out))
            and all(t.device == q.device for t in (k, v, indices, table, requests, out))
            and q.is_cuda and out.shape == q.shape and table.shape[0] > 0):
        return None
    pairs = triton.cdiv(rows, 2)
    pitch = 1040
    groups = torch.empty((pairs, pitch), dtype=torch.int32, device=q.device)
    masks = torch.empty_like(groups)
    counts = torch.empty((pairs,), dtype=torch.int32, device=q.device)
    eligible = torch.empty_like(counts)
    _qsa_prepare_pair_union[(pairs,)](
        indices, requests, groups, masks, counts, eligible, rows,
        table.shape[0], indices.stride(0), pitch, indices.shape[1], num_warps=4,
    )
    common = dict(TOPK=indices.shape[1], PAGE_SIZE=k.shape[1],
                  PAGE_TABLE_WIDTH=table.shape[1], GROUP_SIZE=8,
                  HEAD_DIM=256, NUM_QUERY_HEADS=16, NUM_SPLITS=1,
                  NUM_TILES=triton.cdiv(indices.shape[1],64), BLOCK_M=16,
                  BLOCK_N=64, IS_FP8=True, USE_FP8_F32_BARRIER=barrier,
                  SKIP_EMPTY_TAIL=True, ROW_GROUP=0, num_warps=4, num_stages=1)
    strides = (q.stride(0),q.stride(1),*k.stride()[:3],*v.stride()[:3])
    suffix = (table.stride(0),out.stride(0),out.stride(1),rows,k.shape[0],table.shape[0])
    _qsa_pair_union_attention[(pairs,2,1)](
        q,k,v,groups,table,requests,out,out,out,masks,counts,eligible,
        *strides,pitch,*suffix,**common,
    )
    _qsa_pair_union_fallback[(rows,2,1)](
        q,k,v,indices,table,requests,out,out,out,eligible,
        *strides,indices.stride(0),*suffix,**common,
    )
    _calls[str(rows)] += 1
    return out

def audit():
    return dict(calls=dict(_calls), extra_persistent_kv_bytes=0,
                scratch_bytes_per_pair=8328, decode_min_rows=1024,
                fallback='GPU-validated four-token group contract, same request, complete row pair; other pairs use unchanged native arithmetic',
                arithmetic='BF16 QK, FP16 PV, FP32 accumulation; changed tile grouping')
