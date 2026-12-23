# SPDX-License-Identifier: Apache-2.0
"""Read the verified prefix from vLLM V2 QSA and GDN metadata."""

import torch


def selected_positions(indices, lengths):
    """Short contexts are dense. Longer contexts keep 1536 sparse + 512 local."""
    lengths = lengths.long()[:, None]
    col = torch.arange(indices.size(1), device=indices.device)
    duplicate_sink = (indices[:, :, None] == indices[:, None, :3]).any(-1)
    sparse = (indices >= 0) & (indices < lengths - 512)
    sparse &= (col < 3) | ~duplicate_sink
    # Preserve the order selected by the target indexer. Pad unused rows.
    order = torch.where(sparse, col, col + indices.size(1)).sort().values
    order = order[:, :1536]
    valid = order < indices.size(1)
    old = indices.gather(1, order.masked_fill(~valid, 0)).masked_fill(~valid, -1)
    tail = lengths - 512 + torch.arange(512, device=indices.device)
    long = torch.cat((old, tail), 1)
    dense = torch.arange(2048, device=indices.device)
    return torch.where(lengths <= 2048, torch.where(dense < lengths, dense, -1), long)


def gather_qsa(cache, block_table, logical, scales=None, v_scale=None):
    # [page, kv_head, offset, key+value], with potentially non-contiguous pages.
    if cache.ndim != 4 or cache.shape[1::2] != (2, 512):
        raise ValueError("DSpine2 expects Qwen4 TP1 QSA pages")
    block_size = cache.size(2)
    pos = logical.clamp_min(0).long()
    pages = block_table.gather(1, pos // block_size).long()
    valid = (logical >= 0) & (pages >= 0)
    fp8 = cache.dtype in (torch.uint8, torch.float8_e5m2)
    if fp8:
        if v_scale is not None:
            scales = (scales, v_scale)
        if (
            not isinstance(scales, (tuple, list))
            or len(scales) != 2
            or any(
                not isinstance(s, torch.Tensor) or s.numel() not in (1, 2)
                for s in scales
            )
        ):
            raise ValueError("E5M2 pages require scalar or per-head K/V scales")
        cache = cache.view(torch.uint8)
    elif cache.dtype != torch.bfloat16:
        raise ValueError("DSpine2 requires BF16 or E5M2 QSA")
    data = cache.transpose(1, 2)[pages.clamp_min(0), pos % block_size]
    if fp8:
        k, v = data.view(torch.float8_e5m2).float().chunk(2, -1)
        data = torch.cat(
            (k * scales[0].reshape(-1, 1), v * scales[1].reshape(-1, 1)), -1
        ).bfloat16()
    return data.masked_fill_(~valid[..., None, None], 0), valid


def ssm_slots(metadata, accepted):
    """vLLM packs verifying and non-verifying rows into separate tables."""
    spec = metadata.spec_state_indices_tensor
    plain = metadata.non_spec_state_indices_tensor
    n = accepted.numel()
    if spec is None:
        return plain[:n].long()
    offsets = accepted.long() - 1
    if plain is None:
        return spec[:n].gather(1, offsets[:, None]).flatten().long()
    mask = metadata.spec_sequence_masks[:n]
    ranks = mask.long().cumsum(0)
    other = (~mask).long().cumsum(0)
    slot = spec[(ranks - 1).clamp_min(0), torch.where(mask, offsets, 0)]
    return torch.where(mask, slot, plain[(other - 1).clamp_min(0)]).long()


def advance_boundary(pool, reqs, starts, ends, positions, hidden):
    """Append verified rows only. Reset history on prompt restart or slot reuse."""
    rows = ends.long()[:, None] + torch.arange(-3, 0, device=ends.device)
    relative = rows - starts[:, None]
    old = pool[reqs]
    old = old.gather(
        1, (relative + 3).clamp(0, 2)[..., None].expand(-1, -1, hidden.size(1))
    )
    old = old.masked_fill(positions[starts.long()][:, None, None] == 0, 0)
    updated = torch.where((relative >= 0)[..., None], hidden[rows.clamp_min(0)], old)
    pool[reqs] = updated
    return updated
