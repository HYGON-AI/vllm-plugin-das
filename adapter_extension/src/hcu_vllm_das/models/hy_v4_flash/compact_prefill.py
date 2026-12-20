# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Capacity bounds for the gfx936 sparse prefill workspace."""

from itertools import accumulate


def compact_prefill_offsets(
    seq_lens: list[int], num_prefill_tokens: int, *, max_batched_tokens: int = 16384
) -> list[int] | None:
    if num_prefill_tokens < 1024 or not seq_lens or min(seq_lens) <= 0:
        return None
    offsets = list(accumulate(seq_lens, initial=0))
    # Full-context dequantization is bounded even when chunked prefill admits
    # long sequences. Short extends over a long prefix use mixed FP8 instead.
    row_limit = min(24576, max(16384, max_batched_tokens))
    if offsets[-1] > min(row_limit, 2 * num_prefill_tokens):
        return None
    return offsets


def window_prefill_layout(seq_lens, query_starts, first_token, end_token, budget):
    """Pack the current chunk and the 511 keys before its first query."""
    if (len(query_starts) != len(seq_lens) + 1
            or query_starts[0] != first_token or query_starts[-1] != end_token):
        return None
    lengths, omitted = [], []
    for length, start, end in zip(seq_lens, query_starts, query_starts[1:]):
        query = end - start
        if not 0 < query <= length:
            return None
        skip = max(0, length - query - 511)
        lengths.append(length - skip)
        omitted.append(skip)
    offsets = compact_prefill_offsets(lengths, end_token - first_token, max_batched_tokens=budget)
    if offsets is None:
        return None
    # Core adds the original logical key to the signed workspace base.
    # The first live key is at least skip, even if the base is negative.
    return offsets, [start - skip for start, skip in zip(offsets, omitted)]
