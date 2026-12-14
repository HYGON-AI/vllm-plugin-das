# SPDX-License-Identifier: Apache-2.0
"""Exact valid-prefix tail skipping for large Qwen4 QSA prefill on gfx938.

The independent kernel preserves the qualified decode kernel definition and
its compiled artifacts. The owner selects this only for deterministic index
lists whose valid tokens precede their -1 padding.
"""
import torch
from vllm.triton_utils import tl, triton
from hcu_vllm_das.qwen4.compat033_qsa_kernels import _qsa_fp8_expand_via_f32

@triton.jit
def _qsa_prefix_fallback(
    q_ptr,
    pair_flags_ptr,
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
) -> None:
    row = tl.program_id(0)
    if tl.load(pair_flags_ptr + row) == 0:
        kv_head = tl.program_id(1)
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



"""Qwen4 prefill: four compatible query rows reuse sparse K/V reads; native fallback."""

@triton.jit
def _classify_selection_quads(IDX, REQ, FLAGS, COUNTS, ROWS, REQUESTS, SI: tl.constexpr,
                           WIDTH: tl.constexpr):
    pair = tl.program_id(0)
    rows = pair * 4 - 1 + tl.arange(0, 4)
    columns = tl.arange(0, 4096)
    indices = tl.load(IDX + rows[:, None] * SI + columns[None, :],
                      (rows[:, None] >= 0) & (rows[:, None] < ROWS) & (columns[None, :] < WIDTH), other=-1)
    counts = tl.sum((indices >= 0).to(tl.int32), 1)
    matches = tl.sum(((indices >= 0) == (columns[None, :] < counts[:, None])).to(tl.int32), 1) == 4096
    minimum = tl.min(tl.where(indices >= 0, indices, 2147483647), 0)
    maximum = tl.max(indices, 0)
    compatible = tl.sum(((minimum == maximum) | (maximum < 0)).to(tl.int32), 0) == 4096
    requests = tl.load(REQ + rows, (rows >= 0) & (rows < ROWS), other=-1)
    request0 = tl.sum(tl.where(tl.arange(0, 4) == 0, requests, 0), 0)
    enabled = (tl.sum((matches & (counts > 0) & (counts <= WIDTH) &
                       (requests == request0) & (requests >= 0) &
                       (requests < REQUESTS) & (rows >= 0) & (rows < ROWS)).to(tl.int32), 0) == 4)
    tl.store(FLAGS + rows, enabled & compatible, (rows >= 0) & (rows < ROWS))
    tl.store(COUNTS + rows, counts, (rows >= 0) & (rows < ROWS))


@triton.jit
def _selection_quad_attention(
    Q, K, V, IDX, TABLE, REQ, FLAGS, COUNTS, OUT, ROWS, BLOCKS, REQUESTS,
    SQR: tl.constexpr, SQH: tl.constexpr,
    KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
    ST: tl.constexpr, SOR: tl.constexpr, SOH: tl.constexpr,
    PAGE: tl.constexpr, TWIDTH: tl.constexpr, SI: tl.constexpr, WIDTH: tl.constexpr, BARRIER: tl.constexpr,
):
    pair = tl.program_id(0)
    head = tl.program_id(1)
    first = pair * 4 - 1
    if tl.load(FLAGS + first, (first >= 0) & (first < ROWS), other=0):
        mm = tl.arange(0, 32)
        dims = tl.arange(0, 256)
        nn = tl.arange(0, 64)
        rows = first + mm // 8
        counts = tl.load(COUNTS + rows)
        end = tl.max(counts, 0)
        request = tl.load(REQ + first)
        query = tl.load(Q + rows[:, None] * SQR +
                        (head * 8 + mm[:, None] % 8) * SQH + dims[None, :])
        maximum = tl.full((32,), -1.0e20, tl.float32)
        normalizer = tl.zeros((32,), tl.float32)
        acc = tl.zeros((32, 256), tl.float32)
        for tile in range(tl.cdiv(end, 64)):
            column = tile * 64 + nn
            ids0 = tl.load(IDX + first * SI + column, column < WIDTH, other=-1)
            ids1 = tl.load(IDX + (first + 1) * SI + column, column < WIDTH, other=-1)
            ids2 = tl.load(IDX + (first + 2) * SI + column, column < WIDTH, other=-1)
            ids3 = tl.load(IDX + (first + 3) * SI + column, column < WIDTH, other=-1)
            token = tl.maximum(tl.maximum(ids0, ids1), tl.maximum(ids2, ids3))
            safe_token = tl.maximum(token, 0)
            logical = safe_token // PAGE
            physical = tl.load(TABLE + request * ST + tl.minimum(logical, TWIDTH - 1),
                               logical < TWIDTH, other=-1)
            valid = (token >= 0) & (physical >= 0) & (physical < BLOCKS) & (logical < TWIDTH)
            physical = tl.maximum(physical, 0).to(tl.int64)
            offset = safe_token % PAGE
            keys = tl.load(K + physical[None, :] * KB + offset[None, :] * KT +
                           head * KH + dims[:, None], valid[None, :], other=0.)
            values = tl.load(V + physical[:, None] * VB + offset[:, None] * VT +
                             head * VH + dims[None, :], valid[:, None], other=0.)
            if BARRIER:
                keys = _qsa_fp8_expand_via_f32(keys)
                values = _qsa_fp8_expand_via_f32(values)
            keys = keys.to(query.dtype)
            values = values.to(tl.float16)
            own_ids = tl.where(mm[:, None] < 8, ids0[None, :],
                       tl.where(mm[:, None] < 16, ids1[None, :],
                       tl.where(mm[:, None] < 24, ids2[None, :], ids3[None, :])))
            keep = valid[None, :] & (own_ids >= 0)
            scores = tl.dot(query, keys)
            scores *= (256 ** -0.5) * 1.4426950408889634
            scores = tl.where(keep, scores, -1.0e20)
            next_max = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.math.exp2(maximum - next_max)
            probs = tl.where(keep, tl.math.exp2(scores - next_max[:, None]), 0.)
            acc = tl.dot(probs.to(values.dtype), values, acc=acc * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(probs, 1)
            maximum = next_max
        output = tl.where(normalizer[:, None] > 0,
                          acc / tl.maximum(normalizer[:, None], 1.0e-20), 0.)
        tl.store(OUT + rows[:, None] * SOR +
                 (head * 8 + mm[:, None] % 8) * SOH + dims[None, :], output)


def launch(q, k, v, indices, table, requests, out, barrier=False):
    rows, heads, dim = q.shape
    flags = torch.empty((rows,), dtype=torch.int32, device=q.device)
    counts = torch.empty((rows,), dtype=torch.int32, device=q.device)
    _classify_selection_quads[(triton.cdiv(rows + 1, 4),)](
        indices, requests, flags, counts, rows, table.shape[0], indices.stride(0), indices.shape[1],
        num_warps=4, num_stages=1)
    _selection_quad_attention[(triton.cdiv(rows + 1, 4), 2)](
        q, k, v, indices, table, requests, flags, counts, out, rows, k.shape[0], table.shape[0],
        q.stride(0), q.stride(1), *k.stride()[:3], *v.stride()[:3], table.stride(0),
        out.stride(0), out.stride(1), k.shape[1], table.shape[1], indices.stride(0), indices.shape[1], barrier,
        num_warps=8, num_stages=1)
    _qsa_prefix_fallback[(rows, k.shape[2], 1)](
        q, flags, k, v, indices, table, requests, out, out, out,
        q.stride(0), q.stride(1), *k.stride()[:3], *v.stride()[:3], indices.stride(0),
        table.stride(0), out.stride(0), out.stride(1), rows, k.shape[0], table.shape[0],
        TOPK=indices.shape[1], PAGE_SIZE=k.shape[1], PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=heads // k.shape[2], HEAD_DIM=dim, NUM_QUERY_HEADS=heads,
        NUM_SPLITS=1, NUM_TILES=triton.cdiv(indices.shape[1], 64), BLOCK_M=16,
        BLOCK_N=64, IS_FP8=True, USE_FP8_F32_BARRIER=barrier, SKIP_EMPTY_TAIL=True,
        num_warps=4, num_stages=1)
    return out
