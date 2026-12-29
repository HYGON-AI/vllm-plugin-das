# SPDX-License-Identifier: Apache-2.0
"""Eight-rank Engram exchange; no vLLM or device-specific imports.

The production caller supplies the same row lookup used by EP16. Keeping
the collective geometry separate permits a real CPU Gloo correctness test.
"""

import torch
import torch.distributed as dist


WIDTH = 96
HEADS = 16
EP = 8
HEADS_PER_RANK = HEADS // EP
LAYERS = 4


def exchange_rows(hashes, tables, starts, slots, output, group, lookup_rows,
                  *, pcp_extent=None):
    """Map [layer, token, head] IDs to BF16 rows in original head order."""
    n = hashes.shape[1]
    extent = slots if pcp_extent is None else pcp_extent
    if (tuple(hashes.shape) != (LAYERS, n, HEADS) or n > extent or slots <= 0
            or hashes.dtype != torch.int32 or len(tables) != LAYERS
            or len(starts) != LAYERS or dist.get_world_size(group) not in (4, EP)
            or output.shape != (*hashes.shape, WIDTH)
            or output.device != hashes.device or output.dtype != torch.bfloat16):
        raise ValueError("Invalid EP8 Engram hash, group, slot or output geometry")
    for table in tables:
        if (table.device != hashes.device or table.dtype != torch.bfloat16
                or table.ndim != 2 or table.shape[1] != WIDTH or not table.is_contiguous()):
            raise ValueError("EP8 Engram requires local contiguous BF16 shards")
    if extent <= slots:
        _exchange_tile(hashes, tables, starts, slots, output, group, lookup_rows)
        return
    for start in range(0, extent, slots):
        tile = slice(start, start + slots)
        _exchange_tile(hashes[:, tile], tables, starts, slots, output[:, tile],
                       group, lookup_rows)


def _exchange_tile(hashes, tables, starts, slots, output, group, lookup_rows):
    n = hashes.shape[1]
    ep = dist.get_world_size(group)
    per_rank = HEADS // ep
    # Equal-sized messages and the same number of calls on every rank, even
    # when this rank owns no live query rows in the current tile.
    send_ids = hashes.new_full((ep, LAYERS, per_rank, slots), -1)
    packed = hashes.permute(2, 0, 1).reshape(
        ep, per_rank, LAYERS, n).permute(0, 2, 1, 3)
    send_ids[:, :, :, :n].copy_(packed)
    recv_ids = torch.empty_like(send_ids)
    dist.all_to_all_single(recv_ids, send_ids, group=group)

    ids = recv_ids.permute(1, 2, 0, 3).contiguous()
    owned = output.new_empty((LAYERS, per_rank, ep, slots, WIDTH))
    for layer, (table, start) in enumerate(zip(tables, starts)):
        lookup_rows(table, ids[layer], owned[layer], start, start + table.shape[0])
    send_rows = owned.permute(2, 0, 1, 3, 4).contiguous()
    recv_rows = torch.empty_like(send_rows)
    dist.all_to_all_single(recv_rows, send_rows, group=group)
    rows = recv_rows.permute(1, 3, 0, 2, 4).reshape(
        LAYERS, slots, HEADS, WIDTH)
    output.copy_(rows[:, :n])
