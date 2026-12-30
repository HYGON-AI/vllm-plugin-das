# SPDX-License-Identifier: Apache-2.0
"""Pass original H16 rows to the native scoring kernel with explicit row owners."""


def chunks(m):
    if type(m) is not int or m < 6 or m > 384 or m % 6:
        return ()
    return tuple(slice(i, min(i + 96, m)) for i in range(0, m, 96))


def try_score(q, cache, weights, upper, table, owner, width, logical, live, out):
    import torch

    from ._h16_finish import choose
    from ._h16_scores import score, supports

    m = q.shape[0]
    rows = chunks(m)
    if not rows or q.shape != (m, 16, 128) or width < 512 or width % 64:
        return False
    if (
        logical.dtype not in (torch.int32, torch.int64)
        or live.dtype != torch.bool
        or out.dtype != torch.int32
        or logical.shape != (m,)
        or live.shape != (m,)
        or out.shape != (m, 2048)
        or any(
            t.device != q.device or not t.is_contiguous() for t in (logical, live, out)
        )
    ):
        return False
    groups = [
        (q[b], cache, weights[b], upper[b], table, owner[b], width, 3) for b in rows
    ]
    # Before any write, verify that all chunks use a supported dtype, layout,
    # alignment and byte stride. Owner IDs index the original, unsliced table.
    if not all(supports(*args) for args in groups):
        return False
    for b, args in zip(rows, groups, strict=True):
        choose(score(*args), upper[b], logical[b], live[b], out[b])
    return True
