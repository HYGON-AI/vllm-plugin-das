# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 QSA indexer score-width buckets, with exact visibility masks.

Only the allocation/stride bound is rounded. The original scoring kernel still
reads each row's positions and sequence length; native top-k still receives its
actual visible count. Stable expansion is required to keep cutoff ties fixed.
"""
import os
from collections import Counter
from functools import wraps

_calls = Counter()
_widths = Counter()


def wrap_select(original, bucket_tokens=512):
    if bucket_tokens != 512:
        raise ValueError("gfx936 QSA indexer supports only the supported 512-token bucket")

    @wraps(original)
    def selected(q, k_cache, page_table, token_to_req, query_positions,
                 sequence_lengths, token_topk, compress_ratio, out=None,
                 single_row_decode=False, max_seq_len=None):
        admitted = (token_topk == 2048 and compress_ratio == 4
                    and type(max_seq_len) is int and max_seq_len > 0)
        bound = max_seq_len
        if admitted:
            bound = -(-max_seq_len // bucket_tokens) * bucket_tokens
            capacity = page_table.shape[1] * k_cache.shape[1]
            before = min(capacity, -(-max_seq_len // compress_ratio))
            after = min(capacity, -(-bound // compress_ratio))
            _widths[(before, after)] += 1
            _calls["admitted"] += 1
            _calls["rounded"] += int(before != after)
        else:
            _calls["fallback"] += 1
        return original(q, k_cache, page_table, token_to_req, query_positions,
                        sequence_lengths, token_topk, compress_ratio, out,
                        single_row_decode=single_row_decode, max_seq_len=bound)

    selected._hcu_gfx936_indexer_bucket = bucket_tokens
    return selected


def audit():
    return {"bucket_tokens": 512, "calls": dict(_calls),
            "width_pairs": [{"original_columns": a, "bucketed_columns": b,
                             "calls": n} for (a, b), n in sorted(_widths.items())],
            "scope": "Eager/graph-capture calls only; graph replay does not execute Python counters"}


def enable_indexer_buckets(upstream):
    value = os.getenv("HCU_QWEN4_GFX936_QSA_INDEXER_BUCKET", "0")
    if value == "0":
        return
    if value != "512":
        raise ValueError("gfx936 QSA indexer bucket must be 0 or 512")
    if os.getenv("HCU_QWEN4_QSA_DETERMINISTIC", "0") != "1":
        raise ValueError("gfx936 QSA indexer buckets require deterministic expansion")
    original = upstream.qsa_select_paged_tokens
    if getattr(original, "_hcu_gfx936_indexer_bucket", None):
        return
    # The caller already admits gfx936 and rejects batch-invariant mode.
    upstream.qsa_select_paged_tokens = wrap_select(original)
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled opt-in gfx936 QSA indexer score-width buckets: 512 tokens")
