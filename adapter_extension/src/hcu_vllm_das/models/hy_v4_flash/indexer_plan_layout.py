"""Small host metadata for Core033's PCP indexer gather permutation."""

import numpy as np


def chunk_layout(row_req_idx, row_shard_rows, world_size):
    rows = np.ascontiguousarray(row_shard_rows, dtype=np.int64)
    ids = np.asarray(row_req_idx)
    if ids.ndim != 1 or ids.shape != rows.shape or world_size < 1:
        raise ValueError("Invalid PCP indexer request rows")
    n = len(rows)
    if not n:
        raise ValueError("PCP indexer plan requires at least one request row")
    first = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1] if n else np.empty(0, dtype=np.int64)
    padded = rows[first]
    if len(first) != len(np.unique(ids)):
        raise ValueError("PCP rows of one request must be adjacent")
    if np.any(padded <= 0):
        raise ValueError("PCP indexer context must have positive shard rows")
    local_total = int(padded.sum())
    total = local_total * world_size
    if total >= 2**31:
        raise ValueError("PCP indexer row offsets exceed Core's int32 layout")
    cu = np.zeros((3, n + 1), dtype=np.int32)
    row_padded = np.zeros(n, dtype=np.int64)
    row_padded[first] = padded
    np.cumsum(row_padded * world_size, out=cu[1, 1:])
    np.cumsum(row_padded, out=cu[2, 1:])
    if n:
        region = np.repeat(np.arange(len(first)), np.diff(np.r_[first, n]))
        cu[0, :n] = cu[1, first][region]
    cu[0, n] = total
    regions = np.ascontiguousarray(np.stack((cu[1, first], cu[2, first], padded)), dtype=np.int32)
    return cu, regions, local_total, total
