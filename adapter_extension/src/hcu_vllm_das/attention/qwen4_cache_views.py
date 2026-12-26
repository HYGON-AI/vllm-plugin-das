# SPDX-License-Identifier: Apache-2.0
"""QSA storage shared by the indexer and FlashAttention readers."""


def cache_views(kv_cache, head_size):
    """Expose K and V in token-major order without copying the packed pages."""
    if kv_cache.ndim != 4 or kv_cache.shape[-1] != 2 * head_size or head_size <= 0:
        raise ValueError("expected packed QSA pages [blocks, heads, tokens, 2*head_size]")
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)
