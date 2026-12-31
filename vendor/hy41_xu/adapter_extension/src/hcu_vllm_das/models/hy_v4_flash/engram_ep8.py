# SPDX-License-Identifier: Apache-2.0
"""Optional HY4 Flash BF16 Engram sharding across one 8-device EP group.

Keep hash generation, norms, gates and projections TP-local. Each EP worker
owns exactly two adjacent hash columns of each table. Two equal-size exchanges per
tile cover all four layers, including on ranks with no live rows.
"""

from __future__ import annotations

import torch

from vllm.distributed import get_ep_group
from vllm.utils.torch_utils import direct_register_custom_op

from .engram_ep16 import WIDTH, exchange_rows

KEY = "hyv4_flash_engram_ep8"


def ep8_options(config):
    """Validate static settings before touching the distributed group."""
    opts = config.additional_config or {}
    enabled = opts.get(KEY, False)
    if type(enabled) is not bool:
        raise ValueError(f"{KEY} must be boolean")
    if not enabled:
        return 0
    if (
        opts.get("hyv4_flash_engram_ep16")
        or opts.get("hy4_flash_supernode16")
        or opts.get("hyv4_flash_engram_cpu_offload")
        or opts.get("hyv4_flash_engram_shared") is not None
        or getattr(getattr(config, "engram_config", None), "cpu_offload", False)
    ):
        raise ValueError("EP8 Engram requires device storage without a shared host table")
    p = config.parallel_config
    if (
        p.data_parallel_size_local != 8
        or not p.enable_expert_parallel
        or p.tensor_parallel_size != 1
        or p.pipeline_parallel_size != 1
        or p.decode_context_parallel_size != 1
        or (p.prefill_context_parallel_size, p.data_parallel_size) not in ((1, 8),)
    ):
        raise ValueError("EP8 Engram requires TP1 with DP8 on one node")
    if config.load_config.load_format not in ("auto", "safetensors"):
        raise ValueError("EP8 Engram requires real safetensors weights")
    schedule = config.scheduler_config
    slots = schedule.max_num_batched_tokens
    sizes = config.compilation_config.cudagraph_capture_sizes or ()
    return max(slots, max(sizes, default=0))


def _exchange(
    hashes: torch.Tensor,
    tables: list[torch.Tensor],
    starts: list[int],
    slots: int,
    output: torch.Tensor,
) -> None:
    exchange_rows(hashes, tables, starts, slots, output, get_ep_group().device_group, ep_size=8)


def _fake(
    hashes: torch.Tensor,
    tables: list[torch.Tensor],
    starts: list[int],
    slots: int,
    output: torch.Tensor,
) -> None:
    return None


# Keep distributed side effects and the large tables opaque to Inductor.
direct_register_custom_op(
    op_name="hcu_hyv4_flash_engram_ep8",
    op_func=_exchange,
    mutates_args=["output"],
    dispatch_key="CUDA",  # HCU and NVIDIA both dispatch here, never on CPU.
    fake_impl=_fake,
)


def prepare_rows(hashes, embeddings, slots):
    output = hashes.new_empty((*hashes.shape, WIDTH), dtype=torch.bfloat16)
    torch.ops.vllm.hcu_hyv4_flash_engram_ep8(
        hashes,
        [e.embedding.weight for e in embeddings],
        [e.vocab_start for e in embeddings],
        slots,
        output,
    )
    return output
