# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 Engram sharding across one eight-device PCP/EP group.

Each EP rank stores two adjacent hash columns per Engram layer. The
requesting rank sends IDs to their owner, and the owner returns looked-up
rows. The fixed tile size keeps collective counts equal across PCP ranks.
"""
from __future__ import annotations

import os
import torch

from vllm.distributed import get_ep_group, get_pcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.torch_utils import direct_register_custom_op

from .engram_ops import lookup_rows
from .engram_ep8_collective import exchange_rows as _exchange_rows

WIDTH = 96
HEADS = 16
EP = 8
LAYERS = 4
KEY = "hyv4_flash_engram_ep8"


def ep4_host_enabled(config, ep):
    """Separate opt-in. Never override the generic offload or shared-table mode."""
    opt = os.environ.get("HCU_HY4_FLASH_EP4_PINNED_ENGRAM", "0")
    if opt == "0":
        return False
    if opt != "1" or ep != 4:
        raise ValueError("EP4 pinned storage can only be used on a PCP4 EP4 producer")
    from .indexpool_dynamic_gate import ep4_producer
    if not ep4_producer(config):
        raise ValueError("EP4 pinned tables require an admitted P-only deployment")
    return True


def ep8_options(config, *, ep=EP):
    """Validate the eight-rank producer before allocating GPU table shards."""
    opts = config.additional_config or {}
    if ep not in (4, 8):
        raise ValueError("Unsupported EP size")
    enabled = opts.get(f"hyv4_flash_engram_ep{ep}", False)
    if type(enabled) is not bool:
        raise ValueError(f"{KEY} must be boolean")
    if not enabled:
        return 0
    if (opts.get("hy4_flash_supernode16")
            or opts.get("hyv4_flash_engram_ep16")
            or opts.get("hyv4_flash_engram_cpu_offload")
            or opts.get("hyv4_flash_engram_shared") is not None
            or getattr(getattr(config, "engram_config", None), "cpu_offload", False)):
        raise ValueError("EP8 Engram requires device storage and no shared host table")
    p = config.parallel_config
    if (not p.enable_expert_parallel or p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1 or p.decode_context_parallel_size != 1
            or (p.prefill_context_parallel_size, p.data_parallel_size) != (ep, 1)):
        raise ValueError("EP8 Engram requires TP1/PCP8/EP8 on one node")
    if config.load_config.load_format not in ("auto", "safetensors"):
        raise ValueError("EP8 Engram requires real safetensors weights")
    ep4_host_enabled(config, ep)
    schedule = config.scheduler_config
    from ...dsv41.profile_worker import local_token_bound

    slots = local_token_bound(
        schedule.max_num_batched_tokens, schedule.max_num_seqs, ep)
    sizes = config.compilation_config.cudagraph_capture_sizes or ()
    return max(slots, max(sizes, default=0))


def exchange_rows(hashes, tables, starts, slots, output, group, *, pcp_extent=None):
    return _exchange_rows(hashes, tables, starts, slots, output, group,
                          lookup_rows, pcp_extent=pcp_extent)


def _exchange(hashes: torch.Tensor, tables: list[torch.Tensor], starts: list[int],
              slots: int, output: torch.Tensor) -> None:
    extent = None
    if is_forward_context_available() and get_pcp_group().world_size in (4, EP):
        desc = get_forward_context().batch_descriptor
        if desc is not None:
            extent = desc.num_tokens
    exchange_rows(hashes, tables, starts, slots, output, get_ep_group().device_group,
                  pcp_extent=extent)


def _fake(hashes: torch.Tensor, tables: list[torch.Tensor], starts: list[int],
          slots: int, output: torch.Tensor) -> None:
    return None


direct_register_custom_op(
    op_name="hcu_hyv4_flash_engram_ep8",
    op_func=_exchange,
    mutates_args=["output"],
    dispatch_key="CUDA",
    fake_impl=_fake,
)


def prepare_rows(hashes, embeddings, slots):
    output = hashes.new_empty((*hashes.shape, WIDTH), dtype=torch.bfloat16)
    torch.ops.vllm.hcu_hyv4_flash_engram_ep8(
        hashes, [e._uva_weight if e.cpu_offload else e.embedding.weight for e in embeddings],
        [e.vocab_start for e in embeddings], slots, output,
    )
    return output
