# SPDX-License-Identifier: Apache-2.0
"""Optional HY4 Flash BF16 Engram sharding across one 16-device EP group.

Keep hash generation, norms, gates and projections TP-local. Each EP worker
owns exactly one hash column of each table. Two equal-size exchanges per
tile cover all four layers, including on ranks with no live rows.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group, get_pcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.torch_utils import direct_register_custom_op

from .engram_ops import lookup_rows

WIDTH = 96
HEADS = 16
LAYERS = 4
KEY = "hyv4_flash_engram_ep16"


def ep16_options(config):
    """Validate static settings before touching the distributed group."""
    opts = config.additional_config or {}
    enabled = opts.get(KEY, False)
    if type(enabled) is not bool:
        raise ValueError(f"{KEY} must be boolean")
    if not enabled:
        return 0
    if (not opts.get("hy4_flash_supernode16")
            or opts.get("hyv4_flash_engram_cpu_offload")
            or opts.get("hyv4_flash_engram_shared") is not None
            or getattr(getattr(config, "engram_config", None), "cpu_offload", False)):
        raise ValueError("EP16 Engram requires device storage without a shared host table")
    p = config.parallel_config
    if (not p.enable_expert_parallel or p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1 or p.decode_context_parallel_size != 1
            or (p.prefill_context_parallel_size, p.data_parallel_size) not in
            ((16, 1), (1, 16))):
        raise ValueError("EP16 Engram requires TP1 with PCP16 or DP16 on one node")
    if config.load_config.load_format not in ("auto", "safetensors"):
        raise ValueError("EP16 Engram requires real safetensors weights")
    schedule = config.scheduler_config
    slots = schedule.max_num_batched_tokens
    if p.prefill_context_parallel_size == HEADS:
        from ...dsv41.profile_worker import local_token_bound
        slots = local_token_bound(slots, schedule.max_num_seqs, HEADS)
    # Graph capture may pad a step beyond its actual number of tokens.
    sizes = config.compilation_config.cudagraph_capture_sizes or ()
    return max(slots, max(sizes, default=0))


def exchange_rows(
    hashes, tables, starts, slots, output, group, *, pcp_extent=None, ep_size=HEADS
):
    """Map [layer, token, head] global IDs to BF16 rows in original order."""
    n = hashes.shape[1]
    extent = slots if pcp_extent is None else pcp_extent
    if (
        tuple(hashes.shape) != (LAYERS, n, HEADS)
        or n > extent
        or slots <= 0
        or hashes.dtype != torch.int32
        or len(tables) != LAYERS
        or len(starts) != LAYERS
        or ep_size not in (8, HEADS)
        or dist.get_world_size(group) != ep_size
        or output.shape != (*hashes.shape, WIDTH)
        or output.device != hashes.device
        or output.dtype != torch.bfloat16
    ):
        raise ValueError("Invalid sharded Engram hash, group, slot or output geometry")
    for table in tables:
        if (table.device != hashes.device or table.dtype != torch.bfloat16
                or table.ndim != 2 or table.shape[1] != WIDTH or not table.is_contiguous()):
            raise ValueError("Sharded Engram requires local contiguous BF16 shards")
    # MRV2 profiles PCP with the global token budget, e.g. 40960 instead of
    # 4608 rank-local rows. Use the same padded descriptor as MegaMoE for
    # the collective count, even if this rank has no rows in a tile. DP
    # descriptors may differ across workers, so DP always uses one tile.
    if extent <= slots:
        _exchange_tile(hashes, tables, starts, slots, output, group)
        return
    for start in range(0, extent, slots):
        tile = slice(start, start + slots)
        _exchange_tile(hashes[:, tile], tables, starts, slots, output[:, tile], group)


def _exchange_tile(hashes, tables, starts, slots, output, group):
    n = hashes.shape[1]
    # EP8 splits the 16 heads into eight adjacent pairs. The inverse exchange
    # restores both heads from each worker in order.
    # Only the leading axis is split. No variable splits, host reads of device
    # counts, or locally skipped collectives (even for zero tokens).
    send_ids = hashes.new_full((HEADS, LAYERS, slots), -1)
    send_ids[:, :, :n].copy_(hashes.permute(2, 0, 1))
    recv_ids = torch.empty_like(send_ids)
    dist.all_to_all_single(recv_ids, send_ids, group=group)
    ids = recv_ids.transpose(0, 1).contiguous()
    owned = output.new_empty((LAYERS, HEADS, slots, WIDTH))
    for layer, (table, start) in enumerate(zip(tables, starts)):
        lookup_rows(table, ids[layer], owned[layer], start, start + table.shape[0])
    # Return rows to the requesting rank. The sender index is now the head.
    send_rows = owned.transpose(0, 1).contiguous()
    recv_rows = torch.empty_like(send_rows)
    dist.all_to_all_single(recv_rows, send_rows, group=group)
    output.copy_(recv_rows[:, :, :n].permute(1, 2, 0, 3))


def _exchange(hashes: torch.Tensor, tables: list[torch.Tensor], starts: list[int],
              slots: int, output: torch.Tensor) -> None:
    extent = None
    if is_forward_context_available() and get_pcp_group().world_size == HEADS:
        desc = get_forward_context().batch_descriptor
        if desc is not None:
            extent = desc.num_tokens
    exchange_rows(hashes, tables, starts, slots, output, get_ep_group().device_group,
                  pcp_extent=extent)


def _fake(hashes: torch.Tensor, tables: list[torch.Tensor], starts: list[int],
          slots: int, output: torch.Tensor) -> None:
    return None


# Keep distributed side effects and the large tables opaque to Inductor.
direct_register_custom_op(
    op_name="hcu_hyv4_flash_engram_ep16",
    op_func=_exchange,
    mutates_args=["output"],
    dispatch_key="CUDA",  # HCU and NVIDIA both dispatch here, never on CPU.
    fake_impl=_fake,
)


def prepare_rows(hashes, embeddings, slots):
    output = hashes.new_empty((*hashes.shape, WIDTH), dtype=torch.bfloat16)
    torch.ops.vllm.hcu_hyv4_flash_engram_ep16(
        hashes, [e.embedding.weight for e in embeddings],
        [e.vocab_start for e in embeddings], slots, output,
    )
    return output
