# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Evaluate the target vLLM Triton variants for short D256/KV4 queries."""

from functools import lru_cache
import os

import torch
from vllm.logger import init_logger


def short_paged_attention(query, key, value, output, offsets, lengths, block_table,
                          key_scale, value_scale, scale, max_query, *,
                          tile_size, block_m, warps, segments):
    from vllm.v1.attention.ops.triton_unified_attention import (
        kernel_unified_attention,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    from .d256_reduce_active import reduce_active_segments

    sequences = lengths.numel()
    tokens, heads, dim = query.shape
    page_size, kv_heads = key.shape[1:3]
    group = heads // kv_heads
    block_q = block_m // group
    if block_q < max_query and block_m % group:
        raise ValueError("a partial GQA row would overlap the next block")
    split_kv = segments > 1
    if split_kv:
        partial = torch.empty((tokens, heads, segments, dim), dtype=torch.float32,
                              device=query.device)
        maxima = torch.empty((tokens, heads, segments), dtype=torch.float32,
                             device=query.device)
        totals = torch.empty_like(maxima)
        grid = (sequences, kv_heads, segments)
    else:
        partial = maxima = totals = None
        grid = (sequences, kv_heads)

    # Every sequence fits into a single query block. Core maps the grid's
    # first index using offsets[q] // BLOCK_Q + q. That mapping can leave
    # holes for ragged offsets, so retain its upper bound.
    grid = (tokens // block_q + grid[0], *grid[1:])
    kernel_unified_attention[grid](
        output_ptr=output,
        query_ptr=query,
        key_cache_ptr=key,
        value_cache_ptr=value,
        sink_ptr=None,
        block_tables_ptr=block_table,
        seq_lens_ptr=lengths,
        alibi_slopes_ptr=None,
        qq_bias_ptr=None,
        scale=scale,
        q_scale=None,
        k_scale=key_scale,
        v_scale=value_scale,
        out_scale=1.0,
        softcap=0.0,
        num_query_heads=heads,
        num_queries_per_kv=heads // kv_heads,
        block_table_stride=block_table.stride(0),
        query_stride_0=query.stride(0),
        query_stride_1=query.stride(1),
        output_stride_0=output.stride(0),
        output_stride_1=output.stride(1),
        qq_bias_stride_0=0,
        BLOCK_SIZE=page_size,
        TILE_SIZE=tile_size,
        HEAD_SIZE=dim,
        HEAD_SIZE_PADDED=dim,
        USE_ALIBI_SLOPES=False,
        USE_ALIBI_SQRT=False,
        USE_QQ_BIAS=False,
        USE_SOFTCAP=False,
        USE_SINKS=False,
        SLIDING_WINDOW=0,
        USE_CAUSAL=True,
        USE_PER_SEQ_CAUSAL=False,
        per_seq_causal_ptr=None,
        USE_MM_PREFIX=False,
        MAX_MM_RANGES=0,
        mm_prefix_range_ptr=None,
        rswa_prefix_lens_ptr=lengths,
        R_SWA_WINDOW=0,
        USE_R_SWA=False,
        stride_k_cache_0=key.stride(0),
        stride_k_cache_1=key.stride(1),
        stride_k_cache_2=key.stride(2),
        stride_k_cache_3=key.stride(3),
        stride_v_cache_0=value.stride(0),
        stride_v_cache_1=value.stride(1),
        stride_v_cache_2=value.stride(2),
        stride_v_cache_3=value.stride(3),
        query_start_len_ptr=offsets,
        BLOCK_Q=block_q,
        num_seqs=sequences,
        BLOCK_M=block_m,
        NUM_SEGMENTS_PER_SEQ=segments,
        USE_FP8=False,
        IS_3D=split_kv,
        segm_output_ptr=partial,
        segm_max_ptr=maxima,
        segm_expsum_ptr=totals,
        KV_QUANT_MODE=KVQuantMode.FP8_PER_TENSOR,
        num_warps=warps,
    )
    if split_kv:
        reduce_active_segments[(tokens, heads)](
            output_ptr=output,
            segm_output_ptr=partial,
            segm_max_ptr=maxima,
            segm_expsum_ptr=totals,
            seq_lens_ptr=lengths,
            num_seqs=sequences,
            num_query_heads=heads,
            out_scale_inv=1.0,
            output_stride_0=output.stride(0),
            output_stride_1=output.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=tile_size,
            HEAD_SIZE=dim,
            HEAD_SIZE_PADDED=dim,
            query_start_len_ptr=offsets,
            BLOCK_Q=block_q,
            NUM_SEGMENTS_PER_SEQ=segments,
            USE_FP8=False,
        )
    return output


def prefill_padded_gqa(query, key, value, output, offsets, lengths, block_table,
                       key_scale, value_scale, scale, max_query, *,
                       tile_size, block_m, warps):
    from torch.nn.functional import pad

    tokens, heads, dim = query.shape
    groups = key.shape[2]
    heads_per_group = heads // groups
    # The six real query heads in each KV group are independent. Padding to
    # eight aligns complete query rows with the Triton matrix tile.
    packed = pad(query.reshape(tokens, groups, heads_per_group, dim), (0, 0, 0, 2))
    packed = packed.flatten(1, 2)
    intermediate = torch.empty_like(packed)
    short_paged_attention(
        packed, key, value, intermediate, offsets, lengths, block_table,
        key_scale, value_scale, scale, max_query,
        tile_size=tile_size, block_m=block_m, warps=warps, segments=1,
    )
    output.view(tokens, groups, heads_per_group, dim).copy_(
        intermediate.view(tokens, groups, heads_per_group + 2, dim)[:, :, :heads_per_group]
    )
    return output


logger = init_logger(f"vllm.{__name__}")


@lru_cache(maxsize=8)
def _is_gfx946(device):
    target = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return target.split(":", 1)[0] == "gfx946"


def try_gfx946_d256(query, key, value, output, arguments, scales, window):
    enabled = os.getenv("VLLM_HCU_GFX946_D256_PA", "0")
    if enabled not in ("1", "2d"):
        return False
    logger.info_once(
        "gfx946 D256 dispatch contract: q=%s (%s), key=%s (%s), "
        "layout=%s, KV stride=%s, window=%s, causal=%s, softcap=%s",
        tuple(query.shape[1:]), query.dtype, tuple(key.shape[1:]), key.dtype,
        arguments.get("layout"), key.stride(), tuple(window), arguments.get("causal"),
        arguments.get("softcap", 0.0),
    )
    if (
        not query.is_cuda
        or not _is_gfx946(query.device)
        or query.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or query.shape[1:] != (24, 256)
        or query.stride(-1) != 1
        or not output.is_contiguous()
        or key.shape != value.shape
        or key.shape[1:] != (128, 4, 256)
        or key.dtype != torch.float8_e4m3fn
        or value.dtype != key.dtype
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or arguments.get("causal") is not True
        or window[0] != -1
        or window[1] not in (-1, 0)
        or arguments.get("softcap", 0.0) > 0
        or arguments.get("alibi_slopes") is not None
        or arguments.get("s_aux") is not None
    ):
        return False

    offsets = arguments["cu_seqlens_q"].contiguous()
    lengths = arguments["seqused_k"].contiguous()
    table = arguments["block_table"].contiguous()
    max_query = arguments["max_seqlen_q"]
    if (
        offsets.dtype != torch.int32
        or lengths.dtype != torch.int32
        or table.dtype != torch.int32
        or not 1 <= lengths.numel() <= 64
        or query.shape[0] == 0
    ):
        return False

    scale = arguments.get("softmax_scale")
    if scale is None:
        scale = query.shape[-1] ** -0.5
    args = (query, key, value, output, offsets, lengths, table,
            scales["k_descale"], scales["v_descale"], scale, max_query)
    if 1 <= max_query <= 4 and query.shape[0] <= 4 * lengths.numel():
        segments = 4 if enabled == "1" and lengths.numel() >= 16 else 1
        logger.info_once("gfx946 D256 direct paged attention short-query route: %s segments", segments)
        short_paged_attention(
            *args, tile_size=32 if segments > 1 else 64, block_m=32,
            warps=4, segments=segments,
        )
        return True
    if max_query >= 256 and query.shape[0] <= 16384:
        logger.info_once("gfx946 D256 direct paged attention padded-GQA prefill route")
        prefill_padded_gqa(*args, tile_size=64, block_m=64, warps=4)
        return True
    return False
