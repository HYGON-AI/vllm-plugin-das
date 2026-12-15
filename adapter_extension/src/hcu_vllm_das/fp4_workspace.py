# SPDX-License-Identifier: Apache-2.0
"""Tensor-lifetime budget for the LightOp reader (not an allocator limit).

The vendor's private scratch is not measurable here. Device peak validation
is required before treating this estimate as a complete memory guarantee.
"""


# Bound per-row selection scratch even when the gathered K window is short.
# This is the row capacity of the widest dense LightOp Top512 input.
_PREFILL_CHUNK_WIDTH_FLOOR = 32768
_PREFILL_KV_RECORDS_96G = 3 * 1024**2
_SHORT_PREFILL_MAX_WIDTH = 2048
_SHORT_PREFILL_MAX_ROWS = 2048


def uses_bounded_workspace(device):
    import torch
    from hcu_adapter.kernels.fp4_staging_triton import supports_staging_device

    return (supports_staging_device(device)
            and torch.cuda.get_device_properties(device).total_memory <= 96 * 1024**3)


def bounded_prefill_rows(max_rows, max_context_len):
    # The core chunker must still be able to include one full-length request.
    return min(max_rows, max(max_context_len, _PREFILL_KV_RECORDS_96G))


def query_chunk_rows(max_model_len: int, max_logits_bytes: int) -> int:
    if max_model_len <= 0 or max_logits_bytes <= 0:
        raise ValueError('FP4 score width and logits budget must be positive')
    width = (max_model_len + 3) // 4 * 4
    return max(1, max_logits_bytes // (4 * width))


def prefill_chunk_rows(max_model_len: int, live_width: int, max_logits_bytes: int,
                       *, widen_short_prefill: bool = False) -> int:
    width_floor = min(max_model_len, _PREFILL_CHUNK_WIDTH_FLOOR)
    rows = query_chunk_rows(max(live_width, width_floor), max_logits_bytes)
    if widen_short_prefill and 0 < live_width <= _SHORT_PREFILL_MAX_WIDTH:
        short_rows = min(_SHORT_PREFILL_MAX_ROWS, query_chunk_rows(live_width, max_logits_bytes))
        return max(rows, short_rows)
    return rows


def workspace_bytes(*, query_rows: int, decode_rows: int, max_model_len: int,
                    total_seq_lens: int, topk_tokens: int, num_query_heads: int,
                    max_logits_bytes: int, physical_page_size: int,
                    persistent_staging: bool = False,
                    fused_staging: bool = False,
                    decode_group_rows: int | None = None,
                    widen_short_prefill: bool = False) -> int:
    """Bound the explicit gather, selection and optional decode-staging peaks.

    Prefill and decode execute sequentially and release temporaries between
    phases. The caller freezes decode capacity from the scheduler at model
    construction, independently of the dummy prefill token count.
    This covers reader scratch; execute() separately exercises the full lazy
    BF16 query rotation during profiling, including its actual intermediates.
    """
    rows = min(query_rows, prefill_chunk_rows(max_model_len, 0, max_logits_bytes))
    if min(query_rows, decode_rows, total_seq_lens, topk_tokens) < 0:
        raise ValueError('FP4 workspace extents cannot be negative')
    if physical_page_size not in (32, 64, 128):
        raise ValueError('FP4 workspace requires allocator page geometry')
    if query_rows == 0:
        return 0
    decode_rows = min(query_rows, decode_rows)
    width = (max_model_len + 3) // 4 * 4
    decode_width = (max_model_len + 255) // 256 * 256
    staging_width = (max_model_len + 63) // 64 * 64

    # Slot building is released before gather; slots are released before
    # scoring. 76 B/record covers gathered payload/scales plus slot indices.
    # Runtime can trade a narrower matrix for more query rows. Bound the
    # matrix by the logits budget, allowing one row even if it exceeds it.
    prefill_elements = min(rows * width, max(width, max_logits_bytes // 4))
    prefill = total_seq_lens * 76 + prefill_elements * 10 + width * 8
    prefill_row_bytes = topk_tokens * 96 + num_query_heads * 128 * 2
    prefill += rows * prefill_row_bytes
    if widen_short_prefill:
        short_width = min(width, _SHORT_PREFILL_MAX_WIDTH)
        short_rows = min(query_rows, _SHORT_PREFILL_MAX_ROWS)
        short_elements = min(short_rows * short_width, max(short_width, max_logits_bytes // 4))
        short_prefill = total_seq_lens * 76 + short_elements * 10 + short_width * 8
        prefill = max(prefill, short_prefill + short_rows * prefill_row_bytes)
    staging = pool = 0
    # The fused staging kernel writes directly into its reserved pool.
    # reserve_staging_plan accounts for its separate block table.
    if physical_page_size != 64 and decode_rows and not fused_staging:
        staging = decode_rows * staging_width * (2 * 68 + 3 * 8 + 1)
        staging += staging_width * 40 + decode_rows * (staging_width // 64) * 4
        pool = decode_rows * staging_width * 68
    if persistent_staging:
        staging -= pool
        pool = 0
    decode_elements = decode_rows * decode_width
    if decode_group_rows is not None:
        # At most one extra-wide request group is needed to preserve native
        # dSpark row grouping. Per-row scratch still uses the original bound.
        decode_elements = min(decode_elements, max(max_logits_bytes // 4,
                                                   decode_group_rows * decode_width))
    decode = pool + decode_elements * 10 + decode_rows * topk_tokens * 96
    decode += decode_width * 8
    decode += decode_rows * num_query_heads * 68
    if fused_staging:
        # The scorer can hold both the per-request table and its expanded rows.
        decode += 2 * decode_rows * (staging_width // 64) * 4
    return max(prefill, staging, decode)
