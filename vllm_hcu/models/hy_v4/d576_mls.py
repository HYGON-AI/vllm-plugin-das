# SPDX-License-Identifier: Apache-2.0
"""Adapt native D576 MLS sink output to HY4's valid-length and LSE contract."""

import torch


def resident_d576_with_sink(q, kv, indices, scale, sink, lengths):
    from flash_mla import flash_mla_sparse_fwd

    if lengths is not None:
        columns = torch.arange(indices.shape[-1], device=q.device, dtype=torch.int32)
        indices = indices.masked_fill(columns >= lengths.view(-1, 1, 1), -1)
    # Native FlashMLA applies sink scaling to `output`. Do not multiply
    # sigmoid(lse - sink) again in Python. Returned max/LSE still exclude sink.
    output, maximum, lse = flash_mla_sparse_fwd(
        q, kv, indices, scale, 512, attn_sink=sink
    )
    # MLS marks an empty row with max=-inf and lse=+inf. Convert to -inf before
    # folding the virtual sink into the framework LSE.
    empty = torch.isneginf(maximum)
    lse = lse.masked_fill(empty, -torch.inf)
    if sink is not None:
        lse = torch.logaddexp(lse, sink)
    return output, lse
