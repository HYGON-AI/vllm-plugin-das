# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio

import vllm_hcu.platforms.envs as henvs
from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    TransferTopology,
    get_current_attn_backends,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import (
    MooncakeKVConnectorStats,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_path, make_zmq_socket
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm_hcu.v1.attention.kv_cache_layout import get_kv_cache_layout
from vllm_hcu.v1.glm53_kda_cp_config import glm53_kda_cp_head_shard_enabled
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KpoolTailSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import RequestStatus
from vllm.v1.worker.block_table import BlockTable
from vllm.v1.worker.utils import select_common_block_size
from .glm53_kda_transfer import plan_tp_to_tp1, state_layout

logger = init_logger(__name__)

_CMPL_UUID_RE = re.compile(
    r"cmpl-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
)


def _is_mamba_group_spec(spec: KVCacheSpec) -> bool:
    # Hybrid/MTP groups may wrap per-layer specs in UniformTypeKVCacheSpecs,
    # so classify a group by its layers, matching worker registration.
    if not isinstance(spec, UniformTypeKVCacheSpecs):
        return isinstance(spec, MambaSpec)
    kinds = {isinstance(s, MambaSpec) for s in spec.kv_cache_specs.values()}
    if len(kinds) != 1:
        raise ValueError(
            "Mooncake KV cache group mixes Mamba/GDN and non-Mamba layers: "
            f"{sorted(spec.kv_cache_specs)}."
        )
    return kinds.pop()


def _uses_kernel_block_ids(spec: KVCacheSpec) -> bool:
    """Attention expands logical pages; recurrent and K-pool state does not."""
    if isinstance(spec, UniformTypeKVCacheSpecs):
        kinds = {_uses_kernel_block_ids(s) for s in spec.kv_cache_specs.values()}
        if len(kinds) != 1:
            raise ValueError(
                "Mooncake KV cache group mixes kernel-block and state-page IDs: "
                f"{sorted(spec.kv_cache_specs)}."
            )
        return kinds.pop()
    return isinstance(spec, AttentionSpec) and not isinstance(spec, KpoolTailSpec)


def _uses_qwen4_exp_qsa(model_config) -> bool:
    # Mirrors Qwen4Exp's own switch; VLLM_HCU_DISABLE_QSA=1 builds dense layers.
    if os.environ.get("VLLM_HCU_DISABLE_QSA", "0") == "1":
        return False
    hf_config = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    return getattr(hf_config, "indexer_n_heads", None) is not None


def ttft_trace_enabled() -> bool:
    return henvs.VLLM_HCU_MOONCAKE_TTFT_TRACE


def transfer_id_from_req(
    req_id: str | None,
    kv_params: dict[str, Any] | None = None,
) -> str | None:
    if kv_params and kv_params.get("transfer_id"):
        return str(kv_params["transfer_id"])
    if not req_id:
        return None
    match = _CMPL_UUID_RE.match(req_id)
    if match:
        return f"xfer-{match.group(1)}"
    return None


def log_ttft_event(
    event: str,
    *,
    transfer_id: str | None = None,
    req_id: str | None = None,
    kv_params: dict[str, Any] | None = None,
) -> None:
    if not ttft_trace_enabled():
        return
    tid = transfer_id if transfer_id and transfer_id != "-" else None
    if tid is None:
        tid = transfer_id_from_req(req_id, kv_params)
    logger.debug(
        "Mooncake TTFT_EVENT event=%s ts=%.6f transfer_id=%s req_id=%s",
        event,
        time.time(),
        tid or "-",
        req_id or "-",
    )

try:
    from mooncake.engine import TransferEngine
except ImportError:
    logger.warning(
        "Please install mooncake by following the instructions at "
        "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "
        "to run VLLM with MooncakeTransferEngine."
    )
    TransferEngine = None

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

ReqId = str  # Internal scheduler request ID
TransferId = str  # KV transfer coordination ID (shared by P/D)


def _pull_timeout_seconds() -> float:
    # Give the producer's ready wait time to expire before the ZMQ receive.
    return envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60


class HCURegisterWorkerPayload(RegisterWorkerPayload):
    """Bootstrap registration extended with Prefill-CP topology."""

    pcp_size: int = 1
    enable_dsa_cache_layer_split: bool = False


@dataclass
class HCUEngineEntry:
    engine_id: EngineId
    # {virtual_tp_rank: {pp_rank: worker_addr}}
    worker_addr: dict[int, dict[int, str]]
    pcp_size: int = 1
    enable_dsa_cache_layer_split: bool = False


def _validate_bootstrap_worker_topology(
    worker_addr: dict[int, dict[int, str]],
    pcp_size: int,
    layer_split: bool = True,
) -> None:
    """Reject incomplete virtual-TP/PP topology before a decode fan-out.

    Layer-split registration flattens ``TP x PCP`` into virtual TP ranks so
    every PCP producer is addressable.  Ordinary PCP keeps only PCP rank 0
    registered because its cache is replicated; those registrations therefore
    use the sparse rank sequence ``0, pcp_size, 2 * pcp_size, ...`` instead.
    """
    if pcp_size <= 0:
        raise ValueError(
            "Mooncake bootstrap pcp_size must be positive, "
            f"got {pcp_size}"
        )
    virtual_ranks = sorted(int(rank) for rank in worker_addr)
    if not virtual_ranks:
        raise ValueError("Mooncake bootstrap registered no virtual TP workers")
    if layer_split:
        if virtual_ranks != list(range(len(virtual_ranks))):
            raise ValueError(
                "Mooncake bootstrap registered non-contiguous virtual TP ranks: "
                f"{virtual_ranks}"
            )
        if len(virtual_ranks) % pcp_size:
            raise ValueError(
                "Mooncake bootstrap registered an incomplete PCP topology: "
                f"workers={len(virtual_ranks)}, pcp_size={pcp_size}"
            )
    else:
        if any(rank < 0 or rank % pcp_size for rank in virtual_ranks):
            raise ValueError(
                "Mooncake bootstrap registered invalid replicated-PCP ranks: "
                f"{virtual_ranks} (pcp_size={pcp_size})"
            )
        expected = [index * pcp_size for index in range(len(virtual_ranks))]
        if virtual_ranks != expected:
            raise ValueError(
                "Mooncake bootstrap registered non-contiguous replicated-PCP "
                f"ranks: {virtual_ranks}"
            )
    pp_rank_sets = {
        tuple(sorted(int(pp_rank) for pp_rank in pp_workers))
        for pp_workers in worker_addr.values()
    }
    if len(pp_rank_sets) != 1:
        raise ValueError(
            "Mooncake bootstrap registered inconsistent PP rank sets: "
            f"{sorted(pp_rank_sets)}"
        )
    pp_ranks = next(iter(pp_rank_sets), ())
    if pp_ranks != tuple(range(len(pp_ranks))):
        raise ValueError(
            "Mooncake bootstrap registered non-contiguous PP ranks: "
            f"{pp_ranks}"
        )


class HCUMooncakeBootstrapServer(MooncakeBootstrapServer):
    """Bootstrap server that records PCP topology per engine."""

    def _register_routes(self):
        self.app.post("/register")(self.register_worker)
        self.app.get("/query", response_model=dict[int, HCUEngineEntry])(
            self.query
        )

    async def register_worker(self, payload: HCURegisterWorkerPayload):
        from fastapi import HTTPException

        if payload.pcp_size <= 0:
            raise HTTPException(
                status_code=400,
                detail=f"pcp_size must be positive, got {payload.pcp_size}",
            )
        if payload.tp_rank < 0 or payload.pp_rank < 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    "tp_rank and pp_rank must be non-negative, got "
                    f"tp_rank={payload.tp_rank}, pp_rank={payload.pp_rank}"
                ),
            )

        if payload.dp_rank not in self.workers:
            self.workers[payload.dp_rank] = HCUEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                pcp_size=payload.pcp_size,
                enable_dsa_cache_layer_split=(
                    payload.enable_dsa_cache_layer_split
                ),
            )

        dp_entry = self.workers[payload.dp_rank]
        if dp_entry.engine_id != payload.engine_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Engine ID mismatch for dp_rank={payload.dp_rank}: "
                    f"expected {dp_entry.engine_id}, got {payload.engine_id}"
                ),
            )
        if (
            dp_entry.pcp_size != payload.pcp_size
            or dp_entry.enable_dsa_cache_layer_split
            != payload.enable_dsa_cache_layer_split
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"PCP topology mismatch for dp_rank={payload.dp_rank}: "
                    f"registered pcp_size={dp_entry.pcp_size}/"
                    f"layer_split={dp_entry.enable_dsa_cache_layer_split}, "
                    f"got pcp_size={payload.pcp_size}/"
                    f"layer_split={payload.enable_dsa_cache_layer_split}"
                ),
            )
        if payload.tp_rank not in dp_entry.worker_addr:
            dp_entry.worker_addr[payload.tp_rank] = {}
        tp_entry = dp_entry.worker_addr[payload.tp_rank]
        if payload.pp_rank in tp_entry:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Worker with dp_rank={payload.dp_rank}, "
                    f"tp_rank={payload.tp_rank}, pp_rank={payload.pp_rank} "
                    f"is already registered at {tp_entry[payload.pp_rank]}, "
                    f"but still want to register at {payload.addr}"
                ),
            )
        tp_entry[payload.pp_rank] = payload.addr
        logger.debug(
            "Registered worker: engine_id=%s, dp_rank=%d, tp_rank=%d, "
            "pp_rank=%d, pcp_size=%d, layer_split=%s at %s",
            payload.engine_id,
            payload.dp_rank,
            payload.tp_rank,
            payload.pp_rank,
            payload.pcp_size,
            payload.enable_dsa_cache_layer_split,
            payload.addr,
        )
        return {"status": "ok"}

    async def query(self) -> dict[int, HCUEngineEntry]:
        return self.workers


@dataclass(frozen=True)
class TransferRegion:
    layer_name: str
    layer_index: int
    base_addr: int
    block_len: int
    kv_block_len: int
    group_index: int = 0
    num_blocks: int | None = None


def _normalize_pp_layer_partition(
    partition: str, num_layers: int, pp_size: int
) -> tuple[int, ...]:
    """Validate an explicit partition without mutating the process environment."""
    parts = partition.split(",")
    if any(re.fullmatch(r"[0-9]+", part.strip()) is None for part in parts):
        raise ValueError("Mooncake PP partition requires comma-separated layer counts.")
    counts = tuple(int(part.strip()) for part in parts)
    if len(counts) != pp_size or any(count <= 0 for count in counts):
        raise ValueError("Mooncake PP partition requires one positive count per stage.")
    if sum(counts) != num_layers:
        raise ValueError("Mooncake PP partition must sum to the model layer count.")
    return counts


def _get_pp_stage_layer_range(
    num_layers: int, pp_rank: int, pp_size: int
) -> tuple[int, int]:
    """Resolve a checked stage range using the current PP group rank."""
    if (
        any(type(value) is not int for value in (num_layers, pp_rank, pp_size))
        or pp_size <= 0
        or num_layers < pp_size
        or not 0 <= pp_rank < pp_size
    ):
        raise ValueError("Mooncake PP requires positive stage sizes and a valid rank.")
    partition = envs.VLLM_PP_LAYER_PARTITION
    if partition is not None:
        _normalize_pp_layer_partition(partition, num_layers, pp_size)
    return get_pp_indices(num_layers, pp_rank, pp_size)


def _valid_block_capacities(counts: list[int], region_count: int) -> bool:
    return len(counts) == region_count and all(
        type(count) is int and count > 0 for count in counts
    )


def _expand_transfer_regions(
    base_addrs: list[int],
    block_lens: list[int],
    kv_block_lens: list[int],
    layer_names: list[str],
    layer_indices: list[int],
    is_kv_layout_blocks_first: bool,
    group_indices: list[int] | None = None,
    split_kv_regions: list[bool] | None = None,
    num_blocks_per_layer: list[int] | None = None,
) -> list[TransferRegion]:
    """Expand registered KV tensors into the regions transferred by Mooncake."""
    assert (
        len(base_addrs)
        == len(block_lens)
        == len(kv_block_lens)
        == len(layer_names)
        == len(layer_indices)
    ), (
        "Mooncake transfer regions require matching metadata lengths, got "
        f"base_addrs={len(base_addrs)}, block_lens={len(block_lens)}, "
        f"kv_block_lens={len(kv_block_lens)}, "
        f"layer_names={len(layer_names)}, "
        f"layer_indices={len(layer_indices)}."
    )
    if group_indices is None:
        group_indices = [0] * len(layer_names)
    assert len(group_indices) == len(layer_names), (
        "Mooncake transfer regions require matching group metadata lengths, "
        f"got group_indices={len(group_indices)}, layer_names={len(layer_names)}."
    )
    if split_kv_regions is None:
        split_kv_regions = [is_kv_layout_blocks_first] * len(layer_names)
    assert len(split_kv_regions) == len(layer_names), (
        "Mooncake transfer regions require matching split metadata, "
        f"got split_kv_regions={len(split_kv_regions)}, "
        f"layer_names={len(layer_names)}."
    )
    if num_blocks_per_layer is not None and not _valid_block_capacities(
        num_blocks_per_layer, len(layer_names)
    ):
        raise ValueError("Mooncake requires one positive block capacity per region.")
    capacities = num_blocks_per_layer or [None] * len(layer_names)
    regions: list[TransferRegion] = []
    for (
        base_addr,
        block_len,
        kv_block_len,
        layer_name,
        layer_index,
        group_index,
        split_kv_region,
        num_blocks,
    ) in zip(
        base_addrs,
        block_lens,
        kv_block_lens,
        layer_names,
        layer_indices,
        group_indices,
        split_kv_regions,
        capacities,
    ):
        if base_addr <= 0:
            raise ValueError(
                "Mooncake cache base addresses must be positive; "
                f"layer={layer_name}, base_address={base_addr}."
            )
        if block_len <= 0 or kv_block_len <= 0:
            raise ValueError(
                "Mooncake block strides and payload lengths must be positive; "
                f"layer={layer_name}, block_stride={block_len}, "
                f"payload_length={kv_block_len}."
            )
        payload_span = kv_block_len * (2 if split_kv_region else 1)
        if payload_span > block_len:
            raise ValueError(
                "Mooncake KV payload exceeds its physical block stride; "
                f"layer={layer_name}, block_stride={block_len}, "
                f"payload_span={payload_span}."
            )
        regions.append(
            TransferRegion(
                layer_name=layer_name,
                layer_index=layer_index,
                base_addr=base_addr,
                block_len=block_len,
                kv_block_len=kv_block_len,
                group_index=group_index,
                num_blocks=num_blocks,
            )
        )
        if split_kv_region:
            regions.append(
                TransferRegion(
                    layer_name=layer_name,
                    layer_index=layer_index,
                    base_addr=base_addr + kv_block_len,
                    block_len=block_len,
                    kv_block_len=kv_block_len,
                    group_index=group_index,
                    num_blocks=num_blocks,
                )
            )
    return regions


def _compute_sender_transfer_plan(
    transfer_topo: TransferTopology,
    remote_tp_rank: int,
    remote_tp_size: int,
    local_kv_block_len: int,
    remote_kv_block_len: int,
    producer_cache_replicated: bool,
) -> tuple[bool, int, int, int]:
    """Plan one producer-rank to one consumer-rank copy for heterogeneous TP."""
    tp_ratio = transfer_topo.tp_ratio(remote_tp_size)

    if tp_ratio == 1:
        return True, 0, 0, local_kv_block_len

    if tp_ratio > 0:
        if producer_cache_replicated:
            return transfer_topo.tp_rank % tp_ratio == 0, 0, 0, local_kv_block_len
        return (
            True,
            0,
            (transfer_topo.tp_rank % tp_ratio) * local_kv_block_len,
            local_kv_block_len,
        )

    if producer_cache_replicated:
        return True, 0, 0, local_kv_block_len

    ratio_abs = -tp_ratio
    return (
        True,
        (remote_tp_rank % ratio_abs) * remote_kv_block_len,
        0,
        remote_kv_block_len,
    )


def _can_coalesce_block_transfers(
    local_region_block_len: int,
    remote_region_block_len: int,
    src_region_offset: int,
    dst_region_offset: int,
    transfer_len: int,
) -> bool:
    """Whether a contiguous block group can be emitted as one larger copy."""
    return (
        src_region_offset == 0
        and dst_region_offset == 0
        and transfer_len == local_region_block_len
        and transfer_len == remote_region_block_len
    )


def _validate_asymmetric_region_lengths(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
    transfer_topo: TransferTopology,
    remote_tp_size: int,
    producer_cache_replicated: bool,
) -> str | None:
    """Validate transfer-region metadata for a fixed producer/consumer pair.

    This checks registered KV regions, not per-request block counts. A region
    corresponds to one registered KV tensor, or one K/V half after expansion
    for layouts that store K and V together.
    """
    if len(local_regions) != len(remote_regions):
        return (
            "Mooncake asymmetric TP requires matching KV region counts between "
            "producer and consumer."
        )

    if producer_cache_replicated:
        for idx, (local_region, remote_region) in enumerate(
            zip(local_regions, remote_regions)
        ):
            if local_region.kv_block_len != remote_region.kv_block_len:
                return (
                    "Mooncake replicated KV region length mismatch at "
                    f"region {idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}."
                )
        return None

    tp_ratio = transfer_topo.tp_ratio(remote_tp_size)
    for idx, (local_region, remote_region) in enumerate(
        zip(local_regions, remote_regions)
    ):
        if tp_ratio == 1:
            if local_region.kv_block_len != remote_region.kv_block_len:
                return (
                    "Mooncake KV region length mismatch for homogeneous TP at "
                    f"region {idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}."
                )
        elif tp_ratio > 0:
            if remote_region.kv_block_len != local_region.kv_block_len * tp_ratio:
                return (
                    "Mooncake destination KV region length does not match the "
                    "producer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )
        else:
            ratio_abs = -tp_ratio
            if local_region.kv_block_len != remote_region.kv_block_len * ratio_abs:
                return (
                    "Mooncake source KV region length does not match the "
                    "consumer TP ratio at region "
                    f"{idx}: local={local_region.kv_block_len}, "
                    f"remote={remote_region.kv_block_len}, tp_ratio={tp_ratio}."
                )

    return None


def _validate_nonnegative_block_ids(
    local_block_ids: list[list[int]],
    remote_block_ids: list[list[int]],
) -> str | None:
    """Reject IDs that would construct addresses before a registered region."""
    for side, groups in (
        ("producer", local_block_ids),
        ("consumer", remote_block_ids),
    ):
        for group_index, block_ids in enumerate(groups):
            negative = next((block_id for block_id in block_ids if block_id < 0), None)
            if negative is not None:
                return (
                    f"Mooncake {side} block ID {negative} is negative in "
                    f"KV group {group_index}."
                )
    return None


def _align_transfer_regions(
    local_regions: list[TransferRegion],
    remote_regions: list[TransferRegion],
) -> tuple[list[TransferRegion], list[TransferRegion], str | None]:
    """Align KV transfer regions by registered layer-name occurrence.

    PP shards own different layer subsets. Positional matching is therefore
    wrong once producer and consumer have different PP layouts. Multiple
    registered transfer buffers for the same layer are represented by repeated
    layer names and matched by occurrence order.
    """

    def keyed_regions(
        regions: list[TransferRegion],
    ) -> list[tuple[tuple[str, int], TransferRegion]]:
        counts: dict[str, int] = defaultdict(int)
        keyed: list[tuple[tuple[str, int], TransferRegion]] = []
        for region in regions:
            occurrence = counts[region.layer_name]
            counts[region.layer_name] += 1
            keyed.append(((region.layer_name, occurrence), region))
        return keyed

    local_keyed = keyed_regions(local_regions)
    remote_keyed = keyed_regions(remote_regions)
    remote_by_key = dict(remote_keyed)
    aligned_local: list[TransferRegion] = []
    aligned_remote: list[TransferRegion] = []
    for key, local_region in local_keyed:
        remote_region = remote_by_key.get(key)
        if remote_region is None:
            return (
                [],
                [],
                (
                    "Mooncake producer registered layer has no matching "
                    f"consumer occurrence: {key[0]} occurrence {key[1]}."
                ),
            )
        if local_region.layer_index != remote_region.layer_index:
            return (
                [],
                [],
                (
                    "Mooncake registered layer index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.layer_index}, consumer="
                    f"{remote_region.layer_index}."
                ),
            )
        if local_region.group_index != remote_region.group_index:
            return (
                [],
                [],
                (
                    "Mooncake registered group index mismatch for "
                    f"{local_region.layer_name}: producer="
                    f"{local_region.group_index}, consumer="
                    f"{remote_region.group_index}."
                ),
            )
        aligned_local.append(local_region)
        aligned_remote.append(remote_region)

    return aligned_local, aligned_remote, None


def _validate_phase1_metadata(
    *,
    local_layer_names: list[str],
    local_layer_indices: list[int],
    local_group_indices: list[int],
    remote_base_addrs: list[int],
    remote_block_lens: list[int],
    remote_kv_block_lens: list[int],
    remote_layer_names: list[str],
    remote_layer_indices: list[int],
    remote_group_indices: list[int],
    remote_num_blocks_per_layer: list[int] | None = None,
) -> str | None:
    """Validate the structural Mooncake wire contract.

    Layer occurrences are aligned separately by ``_align_transfer_regions``.
    """
    if remote_num_blocks_per_layer is not None and not _valid_block_capacities(
        remote_num_blocks_per_layer, len(remote_layer_names)
    ):
        return "Mooncake remote metadata requires one positive block capacity per region."
    local_lengths = {
        len(local_layer_names),
        len(local_layer_indices),
        len(local_group_indices),
    }
    if len(local_lengths) != 1:
        return (
            "Mooncake local identity fields have inconsistent cache-entry "
            f"counts: names={len(local_layer_names)}, "
            f"indices={len(local_layer_indices)}, "
            f"groups={len(local_group_indices)}."
        )
    remote_lengths = {
        len(remote_base_addrs),
        len(remote_block_lens),
        len(remote_kv_block_lens),
        len(remote_layer_names),
        len(remote_layer_indices),
        len(remote_group_indices),
    }
    if len(remote_lengths) != 1:
        return (
            "Mooncake metadata fields have inconsistent cache-entry counts: "
            f"base={len(remote_base_addrs)}, stride={len(remote_block_lens)}, "
            f"payload={len(remote_kv_block_lens)}, "
            f"names={len(remote_layer_names)}, "
            f"indices={len(remote_layer_indices)}, "
            f"groups={len(remote_group_indices)}."
        )

    for name, layer_index, group_index in zip(
        local_layer_names,
        local_layer_indices,
        local_group_indices,
    ):
        if not name:
            return "Mooncake local metadata requires a non-empty layer name."
        if layer_index < 0:
            return "Mooncake local metadata requires non-negative layer indices."
        if group_index < 0:
            return "Mooncake local metadata requires non-negative group indices."

    for base_addr, block_len, kv_block_len, name, layer_index, group_index in zip(
        remote_base_addrs,
        remote_block_lens,
        remote_kv_block_lens,
        remote_layer_names,
        remote_layer_indices,
        remote_group_indices,
    ):
        if base_addr <= 0:
            return "Mooncake remote metadata requires positive base addresses."
        if block_len <= 0:
            return (
                "Mooncake remote metadata requires positive physical block "
                "strides."
            )
        if kv_block_len <= 0:
            return "Mooncake remote metadata requires positive KV payload sizes."
        if kv_block_len > block_len:
            return (
                "Mooncake remote KV payload exceeds its physical block stride: "
                f"payload={kv_block_len}, stride={block_len}."
            )
        if not name:
            return "Mooncake remote metadata requires a non-empty layer name."
        if layer_index < 0:
            return "Mooncake remote metadata requires non-negative layer indices."
        if group_index < 0:
            return "Mooncake remote metadata requires non-negative group indices."
    return None


def _validate_phase1_kv_cache_config(
    kv_cache_config: "KVCacheConfig",
    physical_blocks_per_logical_block: int,
) -> None:
    if physical_blocks_per_logical_block <= 0:
        raise ValueError(
            "HCU Mooncake requires a positive number of physical kernel "
            "blocks per logical KV block."
        )
    if not kv_cache_config.kv_cache_groups:
        raise ValueError(
            "HCU Mooncake requires at least one KV cache group."
        )


def _get_tensor_dense_flag(tensor: torch.Tensor) -> bool | None:
    is_dense = getattr(tensor, "is_non_overlapping_and_dense", None)
    if callable(is_dense):
        return bool(is_dense())
    return None


class MooncakeXferMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[ReqId, tuple[TransferId, list[list[int]]]]
    kv_caches_base_addr: list[int]
    block_lens: list[int]
    kv_block_lens: list[int]
    registered_layer_names: list[str] = msgspec.field(default_factory=list)
    registered_layer_indices: list[int] = msgspec.field(default_factory=list)
    registered_group_indices: list[int] = msgspec.field(default_factory=list)
    num_blocks_per_layer: list[int] = msgspec.field(default_factory=list)
    glm53_kda_tp2_to_tp1: bool = False
    glm53_kda_layouts: dict[str, dict[str, Any]] = msgspec.field(default_factory=dict)
    glm53_physical_blocks_per_logical: int = 0
    glm53_kernel_block_size: int = 0
    glm53_prefill_tokens: dict[ReqId, int] = msgspec.field(default_factory=dict)
    glm53_kda_tp4_to_tp1: bool = False
    # Indexed pulls withhold the old flags so an older P cannot silently
    # ignore the indexer encoding when decoding a newer request.
    glm53_indexer_producer_tp: int = 0
    glm53_indexer_kcache_layout: str = ""


class MooncakeXferResponseStatus(IntEnum):
    # Transfer finished
    FINISH = 0
    # Continue to receive
    CONTINUE = 1
    # Something wrong, see err_msg
    ERROR = 2


class MooncakeXferResponse(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
):
    status: MooncakeXferResponseStatus
    ok_reqs: list[ReqId] | None = None
    err_reqs: list[ReqId] | None = None
    err_msg: str | None = None


@dataclass
class PullReqMeta:
    d_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    remote_engine_id: EngineId
    remote_bootstrap_addr: str
    # Set expire time to avoid infinitely sending requests.
    expire_time: float = float("inf")
    # Designed for one D pairing to multiple P
    pull_tasks_count: int = 0
    prefill_tokens: int = 0
    # Snapshot alongside the endpoints. Bootstrap may refresh the same
    # engine through another address before the socket tasks start.
    producer_tp_size: int = 0


@dataclass
class SendBlockMeta:
    p_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    ready: asyncio.Event
    expire_time: float = float("inf")
    need_send: int = 0
    ttft_send_start_logged: bool = False
    prefill_tokens: int = 0
    # Multiple children can pull from the same rank in separate RPCs.
    # Hold the source once per write, but count each TP rank only once.
    active_pulls: dict[tuple[int, tuple[ReqId, ...]], MooncakeXferMetadata] = field(default_factory=dict)
    sent_ranks: set[int] = field(default_factory=set)
    waiters: int = 0

    @property
    def sending(self) -> int:
        return len(self.active_pulls)

    def overlaps_pull(self, meta: MooncakeXferMetadata, req_ids: list[ReqId]) -> bool:
        def pages(peer, ids):
            return {
                (index, block)
                for req_id in ids
                for index, group in enumerate(peer.req_blocks[req_id][1])
                for block in group if block != NULL_BLOCK_ID
            }

        for (rank, ids), peer in self.active_pulls.items():
            if rank != meta.remote_tp_rank:
                continue
            if not set(ids).isdisjoint(req_ids):
                return True
            if ((peer.remote_hostname, peer.remote_port) == (meta.remote_hostname, meta.remote_port)
                    and not pages(peer, ids).isdisjoint(pages(meta, req_ids))):
                return True
        return False

    @property
    def sent(self) -> int:
        return len(self.sent_ranks)


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Use (engine_id, dp_rank) to group reqs with same dp.
        # See comments in MooncakeBootstrapServer.
        self.reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]] = defaultdict(dict)
        self.reqs_to_send: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        self.reqs_not_processed: set[TransferId] = set()
        self.aborted_req_ids: set[ReqId] = set()
        self.prefill_tokens: dict[ReqId, int] = {}

    def add_new_req(
        self,
        request_id: ReqId,
        local_block_ids: list[list[int]],
        kv_transfer_params: dict[str, Any],
        load_remote_cache: bool = True,
        prefill_tokens: int = 0,
    ):
        transfer_id = kv_transfer_params["transfer_id"]
        self.prefill_tokens[request_id] = prefill_tokens
        if load_remote_cache:
            remote_engine_id = kv_transfer_params["remote_engine_id"]
            self.reqs_to_recv[remote_engine_id][request_id] = PullReqMeta(
                d_req_id=request_id,
                local_block_ids=local_block_ids,
                remote_engine_id=remote_engine_id,
                remote_bootstrap_addr=kv_transfer_params["remote_bootstrap_addr"],
                transfer_id=transfer_id,
                prefill_tokens=prefill_tokens,
            )
        else:
            self.reqs_to_send[request_id] = (transfer_id, local_block_ids)


class MooncakeConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id

        if role == KVConnectorRole.SCHEDULER:
            assert kv_cache_config is not None, (
                "kv_cache_config is required for SCHEDULER role"
            )
            self.connector_scheduler: MooncakeConnectorScheduler | None = (
                MooncakeConnectorScheduler(vllm_config, self.engine_id, kv_cache_config)
            )
            self.connector_worker: MooncakeConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = MooncakeConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if (
            vllm_config.model_config is None
            or vllm_config.model_config.use_mla
        ):
            return None
        # Both layouts keep whole heads contiguous in each per-layer page. QSA
        # packs its side pages beside the main KV inside each block and only
        # supports block-first layouts, so LBHNC would fall back to BLNHC.
        layout = "BLHNC" if _uses_qwen4_exp_qsa(vllm_config.model_config) else "LBHNC"
        logger.info_once(
            "HCU MooncakeConnector setting KV cache layout to %s for "
            "heterogeneous TP-safe KV transfer.",
            layout,
        )
        return layout

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not do layerwise saving."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        """MooncakeConnector does not save explicitly."""
        pass

    def wait_for_save(self):
        pass

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return worker-local transfer stats since the last call.

        Note the P/D asymmetry: because Mooncake is P-push (P calls
        batch_transfer_sync_write), P records successful transfer latency,
        bytes, and descriptor counts, while D only records failures
        (recv/ZMQ errors). Aggregated NIXL-style dashboards will find
        successful-transfer metrics on the P worker, not D.
        """
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return MooncakeKVConnectorStats(data=data or {})


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods"""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size

        assert vllm_config.kv_transfer_config
        self.is_kv_producer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.is_kv_consumer: bool = (
            vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        logger.info("Initializing Mooncake Transfer Engine Scheduler %s", engine_id)

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not isinstance(g.kv_cache_spec, FullAttentionSpec)
                for g in kv_cache_config.kv_cache_groups
            )
        )
        # GDN is represented as a MambaSpec in vLLM. This Mooncake MambaSpec
        # path is currently tested with GDN; Mamba2 is not validated yet.
        self._has_mamba = kv_cache_config.has_mamba_layers

        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        self._reqs_need_send: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed: set[TransferId] = set()
        self._aborted_req_ids: set[ReqId] = set()
        # A transfer can serve all children in one scheduler step. After
        # dispatch, P may already have released the source. Remember the key
        # for the pull timeout, including the consumer's ZMQ grace period.
        self._dispatched_pulls: OrderedDict[tuple[EngineId, TransferId], float] = OrderedDict()
        self._queued_pulls: dict[tuple[EngineId, TransferId], list[dict[str, Any]]] = {}

        # Compute sliding window block counts per KV cache group.
        sw_sizes_tokens: list[tuple[int, int]] = [
            (g.kv_cache_spec.sliding_window, g.kv_cache_spec.block_size)
            if isinstance(g.kv_cache_spec, SlidingWindowSpec)
            else (0, self.block_size)
            for g in kv_cache_config.kv_cache_groups
        ]
        # cdiv(n_tokens, block_size) gives blocks/window; add 1 to
        # conservatively account for boundary overlap.
        self.blocks_per_sw = [
            cdiv(n_tokens, block_size) + 1 if n_tokens else 0
            for n_tokens, block_size in sw_sizes_tokens
        ]

    def get_sw_clipped_blocks(
        self,
        block_ids: tuple[list[int], ...] | list[list[int]],
    ) -> list[list[int]]:
        """Clip per-group block IDs to sliding window size."""
        if len(block_ids) == 0 or not self._is_hma_required:
            return list(block_ids)
        return [
            blocks[-self.blocks_per_sw[i] :] if self.blocks_per_sw[i] > 0 else blocks
            for i, blocks in enumerate(block_ids)
        ]

    def _get_remote_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """D-side only. Returns N-1 for Mamba models since the decoder
        always recomputes the last token and must start from h(N-1)."""
        if self._has_mamba and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N). The decoder recomputes the last token to
        derive h(N) correctly.

        Guarded by ``_p_side_truncated`` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        params = request.kv_transfer_params
        if (
            params is not None
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            params["_p_side_truncated"] = True

    def on_new_request(self, request: "Request") -> None:
        # Truncate before the scheduler's local prefix-cache lookup: a later
        # truncation would leave a full-length cache hit against the shorter
        # prompt and nothing left to schedule.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode") and self._has_mamba:
            self._truncate_mamba_request_for_prefill(request)
        if params and params.get("do_remote_prefill"):
            # A sibling already in the waiting queue can outlive the RPC
            # timeout. Give each child a private flag before any allocation.
            request.kv_transfer_params = params.copy()
            if not self._valid_pull(params) or self._pull_dispatched(params):
                request.kv_transfer_params["do_remote_prefill"] = False
            else:
                key = (params["remote_engine_id"], params["transfer_id"])
                self._queued_pulls.setdefault(key, []).append(request.kv_transfer_params)

    @staticmethod
    def _valid_pull(params: dict[str, Any]) -> bool:
        # The scheduler cannot undo an async KV reservation at allocation
        # time. Only promise a pull if we can construct its metadata.
        return all(
            isinstance(params.get(key), str) and params[key].strip()
            for key in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
        )

    def _pull_dispatched(self, params: dict[str, Any]) -> bool:
        now = time.monotonic()
        while self._dispatched_pulls and next(iter(self._dispatched_pulls.values())) <= now:
            self._dispatched_pulls.popitem(last=False)
        return (params.get("remote_engine_id"), params.get("transfer_id")) in self._dispatched_pulls

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).
        """

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if not params:
            return 0, False

        if params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            assert not self.is_kv_producer
            if not self._valid_pull(params) or self._pull_dispatched(params):
                # Fall back before reserving external blocks. Sampling
                # children can share the original kv_transfer_params dict.
                request.kv_transfer_params = dict(params, do_remote_prefill=False)
                return 0, False
            token_ids = request.prompt_token_ids or []
            count = self._get_remote_prefill_token_count(len(token_ids)) - (
                num_computed_tokens
            )
            if count > 0:
                return count, True

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: "
            "req_id=%s num_external_tokens=%s, kv_transfer_params=%s",
            request.request_id,
            num_external_tokens,
            params,
        )

        if not params:
            return

        if params.get("do_remote_prefill"):
            assert not self.is_kv_producer
            if self._valid_pull(params):
                # If remote_blocks and num_external_tokens = 0, we have
                # a full prefix cache hit on the D worker. We need to call
                # send_notif in _read_blocks to free the memory on the P.
                unhashed_block_ids = (
                    blocks.get_unhashed_block_ids_all_groups()
                    if num_external_tokens > 0
                    else ()
                )
                local_block_ids = self.get_sw_clipped_blocks(unhashed_block_ids)
                # Get unhashed blocks to pull from remote.
                self._reqs_need_recv[request.request_id] = (request, local_block_ids)
            else:
                logger.warning(
                    "Got invalid KVTransferParams: %s. This "
                    "request will not utilize KVTransfer",
                    params,
                )
            # Only trigger 1 KV transfer per request.
            request.kv_transfer_params = dict(params, do_remote_prefill=False)

        elif params.get("do_remote_decode"):
            assert not self.is_kv_consumer
            if not params.get("transfer_id"):
                logger.warning("Missing transfer_id in kv_transfer_params from router!")
            else:
                # Add an empty list to worker to create event.
                self._reqs_need_send[request.request_id] = (request, [])

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, (req, block_ids) in self._reqs_need_recv.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    prefill_tokens=self._get_remote_prefill_token_count(req.num_prompt_tokens),
                )
                key = (req.kv_transfer_params["remote_engine_id"], req.kv_transfer_params["transfer_id"])
                for child_params in self._queued_pulls.pop(key, ()):
                    child_params["do_remote_prefill"] = False
                self._dispatched_pulls[key] = time.monotonic() + _pull_timeout_seconds()
                self._dispatched_pulls.move_to_end(key)
            self._reqs_need_recv.clear()

        if not self.is_kv_consumer:
            for req_id, (req, block_ids) in self._reqs_need_send.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    load_remote_cache=False,
                    prefill_tokens=req.num_computed_tokens,
                )
            self._reqs_need_send.clear()
            meta.reqs_not_processed = self._reqs_not_processed
            self._reqs_not_processed = set()
            meta.aborted_req_ids = self._aborted_req_ids
            self._aborted_req_ids = set()

        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector request_finished, req_id=%s, request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if not params or not params.get("transfer_id"):
            return False, None

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # we must add empty block_ids to _reqs_need_recv so that our
            # worker side will notify and free blocks in the prefill instance.
            assert not self.is_kv_producer
            if self._valid_pull(params) and not self._pull_dispatched(params):
                self._reqs_need_recv[request.request_id] = (request, [])
            request.kv_transfer_params = dict(params, do_remote_prefill=False)
            return False, None

        if not params.get("do_remote_decode"):
            return False, None

        assert not self.is_kv_consumer

        if request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            # Also include the case of a P/D Prefill request with immediate
            # block free (eg abort). Stop tracking this request.
            self._reqs_not_processed.add(params["transfer_id"])
            self._aborted_req_ids.add(request.request_id)
            return False, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)

        if delay_free_blocks:
            self._reqs_need_send[request.request_id] = (
                request,
                self.get_sw_clipped_blocks(block_ids),
            )

        return delay_free_blocks, None


class MooncakeConnectorWorker:
    """Implementation of Worker side methods"""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        if vllm_config.parallel_config.decode_context_parallel_size != 1:
            raise NotImplementedError(
                "HCU Mooncake P/D requires decode_context_parallel_size=1."
            )
        if TransferEngine is None:
            logger.error("Mooncake is not available")
            raise RuntimeError("Mooncake is not available")

        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.kv_cache_config = kv_cache_config
        self._has_mamba = kv_cache_config.has_mamba_layers
        self.use_mla = self.model_config.use_mla
        # Capture device BEFORE TransferEngine init — MNNVL's NVLink allocator
        # may change the current CUDA device during engine.initialize().
        self.device_id = torch.accelerator.current_device_index()
        current_platform.set_device(self.device_id)
        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()
        _validate_phase1_kv_cache_config(
            kv_cache_config,
            self._physical_blocks_per_logical_kv_block,
        )

        assert (kv_transfer_config := vllm_config.kv_transfer_config)
        self.is_kv_producer: bool = kv_transfer_config.kv_role == "kv_producer"
        self.is_kv_consumer: bool = kv_transfer_config.kv_role == "kv_consumer"
        self.num_sender_workers = kv_transfer_config.kv_connector_extra_config.get(
            "num_workers", 10
        )
        # Create more tasks than workers to keep the thread pool saturated.
        # Tasks can await async events, so a surplus (2x is a robust heuristic)
        # prevents workers from idling.
        self.num_sender_tasks = self.num_sender_workers * 2
        protocol = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "mooncake_protocol", "rdma"
        )
        device_name = kv_transfer_config.kv_connector_extra_config.get(  # type: ignore[union-attr]
            "device_name", ""
        )

        logger.info("Initializing Mooncake Transfer Engine worker %s", engine_id)
        self.engine = TransferEngine()
        self.hostname = get_ip()
        logger.info(
            "The Mooncake Transfer Engine is using %s as its protocol.", protocol
        )
        ret_value = self.engine.initialize(
            self.hostname, "P2PHANDSHAKE", protocol, device_name
        )
        if ret_value != 0:
            raise RuntimeError("Mooncake Transfer Engine initialization failed.")

        self.rpc_port = self.engine.get_rpc_port()

        logger.debug(
            "Mooncake Transfer Engine initialized at %s:%d",
            self.hostname,
            self.rpc_port,
        )

        self._remote_agents: dict[EngineId, dict[int, dict[int, str]]] = {}
        self._pending_bootstrap_queries: dict[str, asyncio.Event] = {}
        self.side_channel_port: int = 0  # we will bind it in register_kv_caches()
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.block_len_per_layer: list[int] = []
        self.kv_block_len_per_layer: list[int] = []
        self.registered_layer_names: list[str] = []
        self.registered_layer_indices: list[int] = []
        self.registered_group_indices: list[int] = []
        self.num_blocks_per_layer: list[int] = []
        self.seen_base_addresses: list[int] = []

        assert (parallel_config := vllm_config.parallel_config)
        dp_rank = parallel_config.data_parallel_index
        dp_local_rank = parallel_config.data_parallel_rank_local
        self.dp_rank = dp_local_rank if parallel_config.local_engines_only else dp_rank
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group
        self._pp_layer_range = (
            _get_pp_stage_layer_range(
                self.model_config.get_total_num_hidden_layers(),
                self.pp_rank,
                self.pp_size,
            )
            if self.pp_size > 1
            else None
        )

        # Flatten TP x PCP into virtual bootstrap ranks so every layer-split
        # producer rank is addressable by the decode-side fan-out.
        self.pcp_size = int(
            getattr(parallel_config, "prefill_context_parallel_size", 1) or 1
        )
        self.pcp_rank = 0
        if self.pcp_size > 1:
            self.pcp_rank = int(get_pcp_group().rank_in_group)
        self.bootstrap_tp_rank = self.tp_rank * self.pcp_size + self.pcp_rank

        self.dsa_layer_split_enabled = False
        self._dsa_total_layers = 0
        self._dsa_owned_layer_range: tuple[int, int] = (0, 0)
        if self.pcp_size > 1 and self.is_kv_producer:
            from vllm_hcu.v1.dsa_cache_layer_split import (
                get_layer_shard_range,
                is_dsa_cache_layer_split_requested,
            )

            if is_dsa_cache_layer_split_requested(vllm_config):
                self.dsa_layer_split_enabled = True
                self._dsa_total_layers = int(
                    self.model_config.get_total_num_hidden_layers()
                )
                self._dsa_owned_layer_range = get_layer_shard_range(
                    self.pcp_rank, self.pcp_size, self._dsa_total_layers
                )
                logger.info(
                    "Mooncake DSA layer-split producer: pcp_rank=%d/%d "
                    "owns layers [%d, %d) of %d",
                    self.pcp_rank,
                    self.pcp_size,
                    self._dsa_owned_layer_range[0],
                    self._dsa_owned_layer_range[1],
                    self._dsa_total_layers,
                )
        self._pcp_dummy_sender = (
            self.pcp_size > 1
            and self.is_kv_producer
            and not self.dsa_layer_split_enabled
            and self.pcp_rank != 0
        )

        self.kv_caches_base_addr: list[int] = []
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        self.reqs_need_send: dict[TransferId, SendBlockMeta] = {}

        # For kv_both, we will act both prefiller and decoder.
        if not self.is_kv_consumer:
            # Background threads for sending kvcaches to D.
            # Each pool thread must be bound to the correct CUDA device
            # because CUDA device selection is thread-local.
            self._sender_executor = ThreadPoolExecutor(
                max_workers=self.num_sender_workers,
                thread_name_prefix="vllm-mooncake-sender",
                initializer=self._bind_sender_thread_device,
            )
            logger.debug(
                "Mooncake Prefiller: use %d workers to send kvcaches",
                self.num_sender_workers,
            )
            # An asyncio queue to buffer incoming requests for the sender
            self.sender_worker_queue = asyncio.Queue[tuple[bytes, bytes]]()
            self.sender_loop = asyncio.new_event_loop()
            # Background thread for processing new sending requests.
            self._sender_listener_t = threading.Thread(
                target=_async_loop, args=(self.sender_loop,), daemon=True
            )
            self._sender_listener_t.start()

            # Start bootstrap server on global rank 0.
            if should_launch_bootstrap_server(vllm_config):
                _, port = get_mooncake_bootstrap_addr(vllm_config)
                self.bootstrap_server = HCUMooncakeBootstrapServer("0.0.0.0", port)
                self.bootstrap_server.start()

        if not self.is_kv_producer:
            self.receiver_loop = asyncio.new_event_loop()
            self._mooncake_receiver_t = threading.Thread(
                target=_async_loop, args=(self.receiver_loop,), daemon=True
            )
            self._mooncake_receiver_t.start()
            logger.debug("Mooncake Decoder: start receiver thread")

        self.finished_sending_reqs: set[ReqId] = set()
        self.finished_recving_reqs: set[ReqId] = set()
        self._kv_load_error: str | None = None

        self.xfer_stats = MooncakeKVConnectorStats()

        self.attn_backends = get_current_attn_backends(vllm_config)
        self.kv_cache_layout = get_kv_cache_layout()
        logger.debug(
            "Detected attention backends %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.debug("Detected kv cache layout %s", self.kv_cache_layout)

        self._tp_size: dict[EngineId, int] = {self.engine_id: self.tp_size}
        self._remote_pcp_info: dict[EngineId, tuple[int, bool]] = {}
        self._layer_specs: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.kv_cache_groups:
            group_spec = group.kv_cache_spec
            specs_by_layer = getattr(group_spec, "kv_cache_specs", {})
            for layer_name in group.layer_names:
                self._layer_specs[layer_name] = specs_by_layer.get(
                    layer_name, group_spec
                )
        self._layer_group_indices: dict[str, int] = {
            layer: group_index
            for group_index, group in enumerate(kv_cache_config.kv_cache_groups)
            for layer in group.layer_names
        }
        self.transfer_topo = TransferTopology(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            is_mamba=kv_cache_config.has_mamba_layers,
            total_num_kv_heads=self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
        )

        self.async_zmq_ctx = zmq.asyncio.Context()
        self._encoder = msgspec.msgpack.Encoder()
        self._xfer_meta_decoder = msgspec.msgpack.Decoder(MooncakeXferMetadata)
        self._xfer_resp_decoder = msgspec.msgpack.Decoder(MooncakeXferResponse)

    def _sync_block_size_with_kernel(self) -> None:
        # When speculative decoding (e.g. Eagle) is enabled, the main model
        # and draft model may use different attention backends with different
        # physical block sizes. Pick the common (smallest) block size so that
        # KV-cache registration and transfer work correctly for both models.
        backends = get_current_attn_backends(self.vllm_config)
        kernel_block_size = select_common_block_size(self.block_size, backends)
        logical_block_size = self.block_size
        if logical_block_size <= 0 or kernel_block_size <= 0:
            raise ValueError(
                "Mooncake logical and physical KV block sizes must be positive: "
                f"logical={logical_block_size}, physical={kernel_block_size}."
            )
        if logical_block_size % kernel_block_size != 0:
            raise ValueError(
                "Mooncake logical KV block size must be an integer multiple of "
                "the physical kernel block size: "
                f"logical={logical_block_size}, physical={kernel_block_size}."
            )
        self._physical_blocks_per_logical_kv_block = (
            logical_block_size // kernel_block_size
        )
        if logical_block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                logical_block_size,
                kernel_block_size,
            )
            self.block_size = kernel_block_size

    def __del__(self):
        if hasattr(self, "async_zmq_ctx"):
            self.shutdown()

    def shutdown(self):
        """Cleanup background threads on destruction."""
        self.async_zmq_ctx.term()
        if not self.is_kv_consumer:
            self._sender_executor.shutdown(wait=False)
            if self.sender_loop.is_running():
                self.sender_loop.call_soon_threadsafe(self.sender_loop.stop)
                self._sender_listener_t.join()
            if should_launch_bootstrap_server(self.vllm_config) and hasattr(
                self, "bootstrap_server"
            ):
                self.bootstrap_server.shutdown()
        if not self.is_kv_producer and self.receiver_loop.is_running():
            self.receiver_loop.call_soon_threadsafe(self.receiver_loop.stop)
            self._mooncake_receiver_t.join()

    async def register_worker_with_bootstrap(self):
        if self._pcp_dummy_sender:
            # Replicated PCP keeps only rank 0 in the bootstrap topology.
            # Nonzero ranks still run the sender loop so finished-sending
            # aggregation can complete locally.
            logger.debug(
                "Skipping Mooncake bootstrap registration for replicated "
                "PCP dummy rank %d",
                self.pcp_rank,
            )
            return
        host, port = get_mooncake_bootstrap_addr(self.vllm_config)
        url = make_zmq_path("http", host, port) + "/register"
        worker_addr = make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = HCURegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.bootstrap_tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
            pcp_size=self.pcp_size,
            enable_dsa_cache_layer_split=self.dsa_layer_split_enabled,
        )
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                logger.debug("Successfully registered with bootstrap server at %s", url)
                break
            except httpx.ConnectError:
                # Bootstrap server not ready, wait for a while and retry.
                await asyncio.sleep(1)
            except Exception as e:
                err_msg = (
                    e.response.text if isinstance(e, httpx.HTTPStatusError) else str(e)
                )
                logger.error(
                    "Error registering %s with bootstrap server: %s", payload, err_msg
                )
                raise e

    async def _mooncake_sender_listener(self, ready_event: threading.Event):
        """
        Background thread that listens for Mooncake requests, dispatches them
        to a thread pool, and sends acknowledgments upon completion.
        """

        sock = self.async_zmq_ctx.socket(zmq.ROUTER)
        self.side_channel_port = sock.bind_to_random_port(f"tcp://{self.hostname}")
        logger.debug(
            "Mooncake sender starting listening on path: tcp://%s:%d",
            self.hostname,
            self.side_channel_port,
        )

        await self.register_worker_with_bootstrap()

        # Create async worker tasks that process items from the queue
        sender_tasks = [
            asyncio.create_task(self._sender_worker(sock))
            for _ in range(self.num_sender_tasks)
        ]

        ready_event.set()

        try:
            while True:
                identity, metadata_bytes = await sock.recv_multipart()
                await self.sender_worker_queue.put((identity, metadata_bytes))
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake sender thread.")
        except Exception as e:
            logger.error("Error in Mooncake sender thread: %s. Exiting thread.", str(e))
        finally:
            # Clean up worker tasks
            for task in sender_tasks:
                task.cancel()
            await asyncio.gather(*sender_tasks, return_exceptions=True)
            sock.close()

    async def _sender_worker(self, sock: zmq.asyncio.Socket):
        while True:
            try:
                identity, metadata_bytes = await self.sender_worker_queue.get()
                try:
                    metadata = self._xfer_meta_decoder.decode(metadata_bytes)
                    await self.send_kv_to_decode(identity, sock, metadata)
                except Exception as e:
                    logger.error("Error processing Mooncake xfer request: %s", e)
                    error_response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.ERROR, err_msg=str(e)
                    )
                    await sock.send_multipart(
                        (identity, self._encoder.encode(error_response))
                    )
                finally:
                    self.sender_worker_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in _sender_worker: %s", e)

    async def send_kv_to_decode(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata
    ):
        async def reject_metadata(message: str) -> None:
            logger.error(message)
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_msg=message,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))

        if meta.remote_tp_size <= 0 or not 0 <= meta.remote_tp_rank < meta.remote_tp_size:
            await reject_metadata(
                "Mooncake remote TP size/rank is invalid: "
                f"size={meta.remote_tp_size}, rank={meta.remote_tp_rank}."
            )
            return
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(meta.remote_tp_size)
        if meta.remote_tp_rank not in remote_tp_ranks:
            # This D worker does not pair with the P worker.
            msg = (
                "This D tp_rank "
                f"{meta.remote_tp_rank} is not paired with P tp_rank "
                f"{self.tp_rank}; expected one of {remote_tp_ranks}."
            )
            await reject_metadata(msg)
            return
        has_transfer_blocks = any(
            any(group for group in block_groups)
            for _, block_groups in meta.req_blocks.values()
        )
        if has_transfer_blocks:
            metadata_err = _validate_phase1_metadata(
                local_layer_names=self.registered_layer_names,
                local_layer_indices=self.registered_layer_indices,
                local_group_indices=self.registered_group_indices,
                remote_base_addrs=meta.kv_caches_base_addr,
                remote_block_lens=meta.block_lens,
                remote_kv_block_lens=meta.kv_block_lens,
                remote_layer_names=meta.registered_layer_names,
                remote_layer_indices=meta.registered_layer_indices,
                remote_group_indices=meta.registered_group_indices,
                remote_num_blocks_per_layer=meta.num_blocks_per_layer,
            )
            if metadata_err is not None:
                await reject_metadata(metadata_err)
                return
        if self._has_mamba and self.transfer_topo.tp_ratio(meta.remote_tp_size) != 1:
            try:
                self._validate_glm53_kda_hetero(meta)
            except ValueError as error:
                await reject_metadata(
                    "Mooncake Mamba/GDN state transfer requires equal producer and "
                    f"consumer TP size; producer={self.tp_size}, "
                    f"consumer={meta.remote_tp_size}. {error}"
                )
                return
        local_regions = self._get_transfer_regions(
            self.kv_caches_base_addr,
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
            self.registered_layer_names,
            self.registered_layer_indices,
            self.registered_group_indices,
            num_blocks_per_layer=self.num_blocks_per_layer,
        )
        remote_regions = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
            num_blocks_per_layer=meta.num_blocks_per_layer,
        )
        local_regions, remote_regions, align_err = _align_transfer_regions(
            local_regions, remote_regions
        )
        if align_err is not None:
            await reject_metadata(align_err)
            return
        hetero_kda = self._has_mamba and self.tp_size != meta.remote_tp_size
        ordinary_pairs = [(local, remote) for local, remote in zip(local_regions, remote_regions)
                          if not (hetero_kda and local.layer_name in self.glm53_kda_layouts)]
        validation_err = _validate_asymmetric_region_lengths(
            local_regions=[local for local, _ in ordinary_pairs],
            remote_regions=[remote for _, remote in ordinary_pairs],
            transfer_topo=self.transfer_topo,
            remote_tp_size=meta.remote_tp_size,
            producer_cache_replicated=self._producer_cache_is_replicated(),
        )
        if validation_err is not None:
            await reject_metadata(validation_err)
            return
        # Multi-sample children in one pull may share a source. Plan all
        # destinations together and hold that source once for the whole write.
        children: dict[TransferId, list[ReqId]] = defaultdict(list)
        for d_req_id, (transfer_id, _) in meta.req_blocks.items():
            children[transfer_id].append(d_req_id)
        waits = {}
        for transfer_id, req_ids in children.items():
            if transfer_id not in self.reqs_need_send:
                # This req is not enqueued in P side yet, create it here.
                self.reqs_need_send[transfer_id] = SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
            send_meta = self.reqs_need_send[transfer_id]
            send_meta.waiters += 1
            waits[asyncio.create_task(send_meta.ready.wait())] = (req_ids, send_meta)

        try:
            timed_out = await self._send_batches(
                identity, sock, meta, waits, remote_tp_ranks, local_regions, remote_regions,
            )
        finally:
            # A D pull can precede P allocation. Remove only orphan events
            # after the last waiter leaves, including timeout and cancellation.
            cancelled = []
            for task, (_, send_meta) in waits.items():
                if not task.done():
                    task.cancel()
                    cancelled.append(task)
                send_meta.waiters -= 1
                if (not send_meta.waiters and not send_meta.p_req_id
                        and self.reqs_need_send.get(send_meta.transfer_id) is send_meta):
                    del self.reqs_need_send[send_meta.transfer_id]
            if cancelled:
                await asyncio.gather(*cancelled, return_exceptions=True)

        if timed_out:
            # A blocked reply socket must not keep ready waiters or orphan
            # transfer IDs alive after the deadline.
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.FINISH,
                err_reqs=timed_out,
                err_msg="Timeout waiting for P side ready.",
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))

    async def _send_batches(
        self, identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata,
        waits: dict[asyncio.Task, tuple[list[ReqId], SendBlockMeta]],
        remote_tp_ranks: list[int], local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
    ) -> list[ReqId] | None:
        wait_tasks = set(waits)
        rank = meta.remote_tp_rank

        while wait_tasks:
            done, pending = await asyncio.wait(
                wait_tasks,
                timeout=envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not done:
                pending_reqs = [req_id for task in wait_tasks for req_id in waits[task][0]]
                logger.warning(
                    "Timeout waiting for P side ready: %s", pending_reqs
                )
                return pending_reqs

            wait_tasks = pending
            response_status = (
                MooncakeXferResponseStatus.CONTINUE
                if wait_tasks
                else MooncakeXferResponseStatus.FINISH
            )
            ready_reqs: list[tuple[ReqId, SendBlockMeta]] = []
            sources = []
            rejected: list[ReqId] = []
            for task in done:
                task.result()
                req_ids, send_meta = waits[task]
                if self.reqs_need_send.get(send_meta.transfer_id) is not send_meta:
                    # Do not let FINISH silently omit a shard, or read pages
                    # already reclaimed and reused under the same transfer ID.
                    rejected.extend(req_ids)
                    logger.warning("Requests %s expired before sending on P side.", req_ids)
                    continue
                if not send_meta.need_send:
                    self.resolve_need_send(send_meta, remote_tp_ranks)
                # Allow distinct children to overlap only on disjoint pages.
                # Neither a retry nor a sibling counts as another TP rank.
                if (rank in send_meta.sent_ranks or send_meta.need_send != len(remote_tp_ranks)
                        or send_meta.overlaps_pull(meta, req_ids)):
                    rejected.extend(req_ids)
                    logger.warning("Duplicate or incompatible pull for %s from TP rank %d", req_ids, rank)
                    continue
                sources.append((send_meta, (rank, tuple(req_ids))))
                ready_reqs.extend((req_id, send_meta) for req_id in req_ids)

            for send_meta, key in sources:
                send_meta.active_pulls[key] = meta
            transfer = None
            try:
                src_ptrs, dst_ptrs, lengths, err_reqs, err_msg = await self._build_transfer_params(
                    ready_reqs, meta, local_regions, remote_regions,
                )
                if rejected:
                    err_reqs.extend(rejected)
                    err_msg = err_msg or "Expired, duplicate or incompatible Mooncake pull"
                err_req_set = set(err_reqs)
                ok_ready_reqs = [
                    (d_req_id, send_meta)
                    for d_req_id, send_meta in ready_reqs
                    if d_req_id not in err_req_set
                ]

                if src_ptrs:
                    for _, send_meta in ok_ready_reqs:
                        if not send_meta.ttft_send_start_logged:
                            log_ttft_event(
                                "p_send_kv_start",
                                transfer_id=send_meta.transfer_id,
                                req_id=send_meta.p_req_id or None,
                            )
                            send_meta.ttft_send_start_logged = True
                    remote_session = f"{meta.remote_hostname}:{meta.remote_port}"
                    transfer = self.sender_loop.run_in_executor(
                        self._sender_executor,
                        self._send_blocks,
                        remote_session,
                        src_ptrs,
                        dst_ptrs,
                        lengths,
                    )

                    ret_value = await asyncio.shield(transfer)
                    if ret_value != 0:
                        transfer_err_msg = f"Mooncake transfer engine returned {ret_value}"
                        err_msg = (
                            transfer_err_msg
                            if err_msg is None
                            else f"{err_msg}; {transfer_err_msg}"
                        )
                        err_reqs = list(err_reqs)
                        for d_req_id, _ in ok_ready_reqs:
                            err_reqs.append(d_req_id)
                        ok_ready_reqs = []
                for _, send_meta in ok_ready_reqs:
                    send_meta.sent_ranks.add(rank)
            finally:
                self._release_send_batch(sources, transfer)

            response = MooncakeXferResponse(
                status=response_status,
                ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,
                err_reqs=err_reqs or None,
                err_msg=err_msg,
            )
            await sock.send_multipart((identity, self._encoder.encode(response)))
        return None

    def _release_send_batch(
        self,
        batch: list[tuple[SendBlockMeta, tuple[int, tuple[ReqId, ...]]]],
        transfer: asyncio.Future | None,
    ) -> None:
        if transfer is not None:
            # Cancelling the sender cannot stop an executor's synchronous
            # write. Hold this exact batch until its result can be observed.
            if not transfer.done():
                transfer.add_done_callback(partial(self._release_send_batch, batch))
                return
            if not transfer.cancelled():
                transfer.exception()
        for held, key in batch:
            del held.active_pulls[key]
            if (held.sent == held.need_send and not held.sending
                    and self.reqs_need_send.get(held.transfer_id) is held):
                log_ttft_event(
                    "p_send_kv_done",
                    transfer_id=held.transfer_id,
                    req_id=held.p_req_id or None,
                )
                del self.reqs_need_send[held.transfer_id]
                self.finished_sending_reqs.add(held.p_req_id)

    def resolve_need_send(
        self,
        send_meta: SendBlockMeta,
        remote_tp_ranks: list[int],
    ):
        # Prepare for heterogeneous TP (one P pairs to multiple D)
        send_meta.need_send = len(remote_tp_ranks)
        logger.debug(
            "Mooncake request %s will be served by %d consumer TP workers: TP ranks=%s",
            send_meta.transfer_id,
            send_meta.need_send,
            remote_tp_ranks,
        )

    def _logical_to_kernel_block_ids(
        self, block_ids: list[list[int]]
    ) -> list[list[int]]:
        # For example, if a 544-token logical block is served by 32-token
        # FA kernel blocks, FA block id k expands to [17k, ..., 17k + 16],
        # while matching Mamba/GDN and K-pool tail state blocks remain k.
        # KpoolTailSpec is an AttentionSpec but stores one tail-state page,
        # not a sequence of physical MLA kernel blocks.
        if self._physical_blocks_per_logical_kv_block == 1:
            return block_ids

        block_arange = np.arange(self._physical_blocks_per_logical_kv_block).reshape(
            1, -1
        )
        group_specs = self.kv_cache_config.kv_cache_groups
        return [
            BlockTable.map_to_kernel_blocks(
                np.array(group),
                self._physical_blocks_per_logical_kv_block,
                block_arange,
            ).tolist()
            if _uses_kernel_block_ids(group_specs[i].kv_cache_spec)
            else group
            for i, group in enumerate(block_ids)
        ]

    async def _build_transfer_params(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        agent_meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
    ) -> tuple[list[int], list[int], list[int], list[ReqId], str | None]:
        src_ptrs = []
        dst_ptrs = []
        lengths = []
        err_reqs: list[ReqId] = []
        err_msg: str | None = None
        remote_session = f"{agent_meta.remote_hostname}:{agent_meta.remote_port}"
        for d_req_id, send_meta in ready_reqs:
            _, remote_block_ids_per_group = agent_meta.req_blocks[d_req_id]

            if not remote_block_ids_per_group or all(
                len(g) == 0 for g in remote_block_ids_per_group
            ):
                continue

            if len(send_meta.local_block_ids) != len(remote_block_ids_per_group):
                logger.error(
                    "req %s: KV group count mismatch: local=%d, remote=%d",
                    d_req_id,
                    len(send_meta.local_block_ids),
                    len(remote_block_ids_per_group),
                )
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = "KV group count mismatch"
                continue

            # Keep KV-cache group identity. Hybrid/HMA groups can carry
            # different semantics (e.g. full-attention KV pages vs GDN/Mamba
            # inner-state slots), so their block IDs must not be flattened and
            # reused for every registered region.
            local_block_ids_by_group: list[list[int]] = []
            remote_block_ids_by_group: list[list[int]] = []
            has_block_error = False
            group_specs = self.kv_cache_config.kv_cache_groups
            hetero_kda = self.tp_size != agent_meta.remote_tp_size and bool(getattr(self, "glm53_kda_layouts", {}))
            for group_index, (local_group, remote_group) in enumerate(
                zip(send_meta.local_block_ids, remote_block_ids_per_group)
            ):
                if hetero_kda and _uses_kernel_block_ids(group_specs[group_index].kv_cache_spec):
                    from .glm53_kda_transfer import plan_attention_blocks

                    try:
                        prefill_tokens = agent_meta.glm53_prefill_tokens.get(d_req_id, 0)
                        if send_meta.prefill_tokens != prefill_tokens or self.block_size != agent_meta.glm53_kernel_block_size:
                            raise ValueError("GLM53 producer/consumer prefill token boundary or kernel block size mismatch")
                        local_group, remote_group = plan_attention_blocks(
                            local_group, remote_group,
                            local_ratio=self._physical_blocks_per_logical_kv_block,
                            remote_ratio=agent_meta.glm53_physical_blocks_per_logical,
                            kernel_block_size=self.block_size, prefill_tokens=prefill_tokens,
                        )
                    except ValueError as error:
                        logger.error("req %s: %s", d_req_id, error)
                        has_block_error = True
                        err_msg = str(error)
                        break
                    local_block_ids_by_group.append(local_group)
                    remote_block_ids_by_group.append(remote_group)
                    continue
                is_mamba_group = _is_mamba_group_spec(
                    group_specs[group_index].kv_cache_spec
                )
                if is_mamba_group:
                    # Mamba/GDN prefix caching can use null blocks only as
                    # align-mode placeholders. They do not carry transferable
                    # state, so skip them on both producer and consumer sides.
                    local_group = [
                        block_id
                        for block_id in local_group
                        if block_id != NULL_BLOCK_ID
                    ]
                    remote_group = [
                        block_id
                        for block_id in remote_group
                        if block_id != NULL_BLOCK_ID
                    ]

                n_local = len(local_group)
                n_remote = len(remote_group)
                if n_local < n_remote:
                    logger.error(
                        "req %s: local blocks(%d) < remote blocks(%d) "
                        "in a KV cache group (is_mamba_group=%s)",
                        d_req_id,
                        n_local,
                        n_remote,
                        is_mamba_group,
                    )
                    has_block_error = True
                    break
                elif n_local > n_remote:
                    # Partial prefix cache hit: just read uncomputed blocks.
                    local_group = local_group[-n_remote:] if n_remote > 0 else []
                local_block_ids_by_group.append(local_group)
                remote_block_ids_by_group.append(remote_group)

            if has_block_error:
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = "P num blocks less than D"
                continue

            if not any(local_block_ids_by_group):
                continue

            if not hetero_kda:
                local_block_ids_by_group = self._logical_to_kernel_block_ids(local_block_ids_by_group)
                remote_block_ids_by_group = self._logical_to_kernel_block_ids(remote_block_ids_by_group)

            block_id_error = _validate_nonnegative_block_ids(
                local_block_ids_by_group,
                remote_block_ids_by_group,
            )
            if block_id_error is not None:
                logger.error("req %s: %s", d_req_id, block_id_error)
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = block_id_error
                continue

            bounds_error = None
            for regions, groups, side in (
                (local_regions, local_block_ids_by_group, "producer"),
                (remote_regions, remote_block_ids_by_group, "consumer"),
            ):
                max_block_ids = [max(group, default=-1) for group in groups]
                for region in regions:
                    if not 0 <= region.group_index < len(groups):
                        bounds_error = (
                            f"Mooncake {side} region references a missing KV group."
                        )
                        break
                    if (
                        region.num_blocks is not None
                        and max_block_ids[region.group_index] >= region.num_blocks
                    ):
                        bounds_error = (
                            f"Mooncake {side} block ID exceeds region capacity "
                            f"{region.num_blocks} for {region.layer_name}."
                        )
                        break
                if bounds_error is not None:
                    break
            if bounds_error is not None:
                err_reqs.append(d_req_id)
                if err_msg is None:
                    err_msg = bounds_error
                continue

            for local_region, remote_region in zip(local_regions, remote_regions):
                assert local_region.group_index == remote_region.group_index, (
                    "Aligned Mooncake transfer regions must belong to the same "
                    "KV group."
                )
                group_index = local_region.group_index
                assert group_index < len(local_block_ids_by_group), (
                    "Transfer region references a missing KV group."
                )
                local_block_ids = local_block_ids_by_group[group_index]
                remote_block_ids = remote_block_ids_by_group[group_index]
                if not local_block_ids:
                    continue

                if (self.tp_size != agent_meta.remote_tp_size and
                        local_region.layer_name in getattr(self, "glm53_kda_layouts", {})):
                    segments = plan_tp_to_tp1(
                        self.glm53_kda_layouts[local_region.layer_name],
                        agent_meta.glm53_kda_layouts[remote_region.layer_name],
                        producer_tp_size=self.tp_size, tp_rank=self.tp_rank,
                        local_payload=local_region.kv_block_len,
                        remote_payload=remote_region.kv_block_len,
                    )
                    ranked_segments = [(self.tp_rank, segments)]
                    for local_block, remote_block in zip(local_block_ids, remote_block_ids):
                        self._verify_glm53_kda_page(
                            "P", d_req_id, local_region.layer_name,
                            local_block, remote_block, ranked_segments,
                        )
                        for source, destination, length in segments:
                            src_ptrs.append(local_region.base_addr + local_block * local_region.block_len + source)
                            dst_ptrs.append(remote_region.base_addr + remote_block * remote_region.block_len + destination)
                            lengths.append(length)
                    continue

                # Group by indices within this region's KV-cache group only.
                group_local_block_ids, group_remote_block_ids = (
                    group_concurrent_contiguous(local_block_ids, remote_block_ids)
                )
                (
                    should_transfer,
                    src_region_offset,
                    dst_region_offset,
                    transfer_len,
                ) = self._get_sender_transfer_plan(
                    local_kv_block_len=local_region.kv_block_len,
                    remote_kv_block_len=remote_region.kv_block_len,
                    remote_tp_rank=agent_meta.remote_tp_rank,
                    remote_tp_size=agent_meta.remote_tp_size,
                )
                if not should_transfer:
                    # Replicated KV cache: only one producer rank in the TP group
                    # needs to send the actual bytes for this paired decoder rank.
                    # TODO: Account for replicated producer KV in
                    # get_target_remote_ranks() so we can avoid sending
                    # unnecessary ZMQ requests and remove this branch.
                    continue

                assert src_region_offset + transfer_len <= local_region.kv_block_len, (
                    "Computed source transfer region exceeds local KV block size."
                )
                assert dst_region_offset + transfer_len <= remote_region.kv_block_len, (
                    "Destination transfer region exceeds remote KV block size."
                )
                # Collapse one contiguous block group into a single larger
                # transfer descriptor when the per-block copy is identical.
                can_coalesce = _can_coalesce_block_transfers(
                    local_region_block_len=local_region.block_len,
                    remote_region_block_len=remote_region.block_len,
                    src_region_offset=src_region_offset,
                    dst_region_offset=dst_region_offset,
                    transfer_len=transfer_len,
                )

                for group_local_block_id, group_remote_block_id in zip(
                    group_local_block_ids, group_remote_block_ids
                ):
                    if can_coalesce:
                        src_ptrs.append(
                            local_region.base_addr
                            + group_local_block_id[0] * local_region.block_len
                            + src_region_offset
                        )
                        dst_ptrs.append(
                            remote_region.base_addr
                            + group_remote_block_id[0] * remote_region.block_len
                            + dst_region_offset
                        )
                        lengths.append(transfer_len * len(group_local_block_id))
                    else:
                        for local_block_id, remote_block_id in zip(
                            group_local_block_id, group_remote_block_id
                        ):
                            src_ptrs.append(
                                local_region.base_addr
                                + local_block_id * local_region.block_len
                                + src_region_offset
                            )
                            dst_ptrs.append(
                                remote_region.base_addr
                                + remote_block_id * remote_region.block_len
                                + dst_region_offset
                            )
                            lengths.append(transfer_len)

            logger.debug(
                "Sending kv_caches for request %s (%d blocks) to %s",
                d_req_id,
                sum(len(group) for group in local_block_ids_by_group),
                remote_session,
            )

        return src_ptrs, dst_ptrs, lengths, err_reqs, err_msg

    def _dsa_owns_layer(self, layer_index: int) -> bool:
        """Return whether this PCP producer transfers ``layer_index``."""
        if layer_index >= self._dsa_total_layers:
            return self.pcp_rank == self.pcp_size - 1
        start, end = self._dsa_owned_layer_range
        return start <= layer_index < end

    def _bind_sender_thread_device(self) -> None:
        """ThreadPoolExecutor initializer — binds each pool thread to the
        correct CUDA device.  CUDA device selection is thread-local, so
        without this, NVLink transfers fail for TP ranks > 0."""
        current_platform.set_device(self.device_id)

    def _send_blocks(
        self,
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        start_time = time.perf_counter()
        ret_value = self.engine.batch_transfer_sync_write(
            remote_session, src_ptrs, dst_ptrs, lengths
        )
        duration = time.perf_counter() - start_time
        if ret_value == 0:
            self.xfer_stats.record_transfer(
                duration_s=duration,
                total_bytes=sum(lengths),
                num_descs=len(src_ptrs),
            )
            logger.debug("Sending to %s done, took %s", remote_session, duration)
        else:
            self.xfer_stats.record_failed_transfer()
            logger.warning(
                "Sending to %s failed (ret=%s) after %s (%d descriptors, %d bytes)",
                remote_session,
                ret_value,
                duration,
                len(src_ptrs),
                sum(lengths),
            )
        return ret_value

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ):
        """Register the KV Cache data in mooncake."""

        logger.info("Registering KV_Caches. use_mla: %s", self.use_mla)

        kv_data_ptrs: list[int] = []
        kv_data_lens: list[int] = []
        region_base_addresses: list[int] = []
        seen_storage_ptrs: set[int] = set()
        self.block_len_per_layer = []
        self.kv_block_len_per_layer = []
        self.registered_layer_names = []
        self.registered_layer_indices = []
        self.registered_group_indices = []
        self.num_blocks_per_layer = []
        self.glm53_kda_layouts = {}
        self._glm53_kda_verify_dir = os.environ.get("VLLM_HCU_GLM53_KDA_TRANSFER_VERIFY_DIR")
        self._glm53_kda_verify_caches = {}
        self.glm53_kda_tp2_to_tp1 = self._glm53_kda_transfer_supported()
        self.glm53_kda_tp4_to_tp1 = self._glm53_kda_transfer_supported(4)

        for layer_name, cache in kv_caches.items():
            layer_index = extract_layer_index(layer_name)
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue
            if self._pp_layer_range is not None:
                start, end = self._pp_layer_range
                # KVCacheConfig above declares this worker's actual cache ownership.
                # Predictors may number draft layers after the backbone; those
                # layers are local to the final PP stage, outside [start, end).
                is_local_draft = (
                    self.pp_rank == self.pp_size - 1
                    and self.vllm_config.speculative_config is not None
                    and layer_index >= end
                )
                if not start <= layer_index < end and not is_local_draft:
                    raise ValueError(
                        f"Mooncake layer {layer_name} is outside PP stage [{start}, {end})."
                    )
            if self.dsa_layer_split_enabled and not self._dsa_owns_layer(
                layer_index
            ):
                logger.debug(
                    "Skipping non-owned layer %s for PCP rank %d/%d",
                    layer_name,
                    self.pcp_rank,
                    self.pcp_size,
                )
                continue
            # v0.28 allocates logical [B, H, N, C] page views. K and V
            # are part of C, not an extra axis that can be split in half.
            # LBHNC keeps whole heads contiguous for heterogeneous TP copies.
            if not isinstance(cache, torch.Tensor) or cache.ndim != 4:
                raise ValueError(
                    "HCU Mooncake on vLLM 0.28 requires a [B, H, N, C] "
                    f"KV page tensor for {layer_name}."
                )
            self._log_debug_cache_registration(layer_name, cache)
            if cache.shape[0] <= 0:
                raise ValueError(
                    f"KV cache {layer_name} must contain at least one block."
                )
            if not cache[0].is_contiguous():
                raise ValueError(
                    "HCU Mooncake requires canonical contiguous [H, N, C] "
                    f"page contents; layer={layer_name}. Use KV cache layout "
                    "LBHNC, or BLHNC when Qwen4Exp QSA is enabled."
                )
            base_addr = cache.data_ptr()
            block_len = cache.stride(0) * cache.element_size()
            if isinstance(layer_spec, KpoolTailSpec):
                # Match v0.28 Mooncake's raw-tail transfer payload.
                kv_block_len = layer_spec.unpadded_page_size_bytes // 2
            elif isinstance(layer_spec, AttentionSpec):
                ratio = self._physical_blocks_per_logical_kv_block
                if layer_spec.page_size_bytes % ratio:
                    raise ValueError(
                        "Mooncake KV page size must divide evenly into "
                        f"physical kernel blocks for {layer_name}."
                    )
                if layer_spec.page_size_bytes // ratio > block_len:
                    raise ValueError(
                        f"Mooncake KV page exceeds its physical block stride: {layer_name}."
                    )
                if isinstance(layer_spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
                    kv_block_len = layer_spec.page_size_bytes // ratio
                else:
                    if layer_spec.unpadded_page_size_bytes % ratio:
                        raise ValueError(
                            "Mooncake KV content must divide into kernel blocks."
                        )
                    kv_block_len = layer_spec.unpadded_page_size_bytes // ratio
                    if kv_block_len != cache[0].numel() * cache.element_size():
                        raise ValueError(
                            "Mooncake KV page shape does not match its spec."
                        )
            elif isinstance(layer_spec, MambaSpec):
                # v0.28 gives a Mamba/GDN layer the same [B, H, N, C] byte view
                # as attention: conv and SSM state are packed inside one page,
                # and mamba blocks are never split into kernel blocks. One
                # page is therefore one region whose payload is the packed state
                # content (stride(0) may exceed it when page_size_padded is set).
                kv_block_len = layer_spec.state_content_size_bytes
                if self.glm53_kda_tp2_to_tp1 or self.glm53_kda_tp4_to_tp1:
                    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

                    try:
                        layout = state_layout(
                            layer_spec.shapes, layer_spec.dtypes, get_conv_state_layout(),
                        )
                        if (layout["heads"], layout["head_dim"], layout["conv_width"]) != (
                            64 // self.tp_size, 128, 6,
                        ):
                            raise ValueError("unsupported GLM53 KDA state dimensions")
                    except ValueError as error:
                        # Registration precedes peer discovery. A whole-page
                        # equal-TP transfer does not need component offsets.
                        logger.warning("Disabling heterogeneous KDA transfer for %s: %s",
                                       layer_name, error)
                        self.glm53_kda_tp2_to_tp1 = False
                        self.glm53_kda_tp4_to_tp1 = False
                        self.glm53_kda_layouts.clear()
                        self._glm53_kda_verify_caches.clear()
                    else:
                        self.glm53_kda_layouts[layer_name] = layout
                        if self._glm53_kda_verify_dir:
                            self._glm53_kda_verify_caches[layer_name] = cache
                page_view_len = cache[0].numel() * cache.element_size()
                if page_view_len < kv_block_len:
                    raise ValueError(
                        "Mooncake Mamba/GDN page is smaller than its state "
                        f"content: layer={layer_name}, page={page_view_len}, "
                        f"state={kv_block_len}."
                    )
            else:
                raise NotImplementedError(
                    "HCU Mooncake supports attention and Mamba/GDN KV pages "
                    f"only; layer={layer_name}, spec={type(layer_spec).__name__}."
                )
            # Keep padded page strides separate from head payload lengths.
            # MLA copies its complete aligned page; sharded attention copies
            # only content, so TP offsets never include trailing page padding.
            if kv_block_len <= 0 or kv_block_len > block_len:
                raise ValueError(
                    "Mooncake KV payload exceeds its physical block stride: "
                    f"layer={layer_name}, stride={block_len}, "
                    f"payload_span={kv_block_len}."
                )
            region_base_addresses.append(base_addr)
            self.block_len_per_layer.append(block_len)
            self.kv_block_len_per_layer.append(kv_block_len)
            self.registered_layer_names.append(layer_name)
            self.registered_layer_indices.append(layer_index)
            self.registered_group_indices.append(self._layer_group_indices[layer_name])
            self.num_blocks_per_layer.append(cache.shape[0])
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            storage_len = storage.nbytes()
            view_offset = base_addr - storage_addr
            view_end = view_offset + (cache.shape[0] - 1) * block_len + kv_block_len
            if view_offset < 0 or view_end > storage_len:
                raise ValueError(
                    "KV cache view exceeds its registered storage: "
                    f"layer={layer_name}, view_offset={view_offset}, "
                    f"view_end={view_end}, storage_length={storage_len}."
                )
            if storage_addr not in seen_storage_ptrs:
                seen_storage_ptrs.add(storage_addr)
                kv_data_ptrs.append(storage_addr)
                kv_data_lens.append(storage_len)

        self.kv_caches_base_addr = region_base_addresses
        self.seen_base_addresses = kv_data_ptrs

        if not kv_data_ptrs:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        ret_value = self.engine.batch_register_memory(kv_data_ptrs, kv_data_lens)
        if ret_value != 0:
            raise RuntimeError("Mooncake batch memory registration failed.")

        self.device_kv_caches = kv_caches
        self.glm53_indexer_kcache_layout = ""
        if self.glm53_kda_tp2_to_tp1 or self.glm53_kda_tp4_to_tp1:
            # Glm5NextIndexerCache uses a compressed MLA spec. Also cover
            # uncompressed indexer layers, excluding the raw K-pool tail.
            if any(
                isinstance(self._layer_specs[name], MLAAttentionSpec)
                and ("indexer" in name.split(".")
                     or getattr(self._layer_specs[name], "tokens_per_state", 1) > 1)
                for name in self.registered_layer_names
            ):
                from vllm_hcu.patch.worker.core_fix.patch_glm5next_channel_fp8 import (
                    installed_indexer_kcache_layout,
                )

                self.glm53_indexer_kcache_layout = installed_indexer_kcache_layout()
            logger.info(
                "GLM53 KDA component-transfer cache registration: tp=%d, "
                "state_layers=%d, layout=%s",
                self.tp_size, len(self.glm53_kda_layouts),
                next(iter(self.glm53_kda_layouts.values()), None),
            )
        logger.debug(
            "registered block_lens=%s kv_block_lens=%s",
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
        )

        # No need to launch server for D node.
        if self.is_kv_consumer:
            return

        ready_event = threading.Event()
        asyncio.run_coroutine_threadsafe(
            self._mooncake_sender_listener(ready_event), self.sender_loop
        )
        ready_event.wait()  # Wait for listener ZMQ socket to be ready.

    async def fetch_finished_recving_reqs(self) -> set[ReqId]:
        if self._kv_load_error is not None:
            # Propagate on the worker thread via get_finished(), rather than
            # raising in an unobserved background asyncio task. HMA recompute
            # is unsupported by v0.28, so never mark invalid KV as ready.
            raise RuntimeError(self._kv_load_error)
        finished_recving_reqs = self.finished_recving_reqs
        self.finished_recving_reqs = set()
        return finished_recving_reqs

    async def fetch_finished_sending_reqs(self) -> set[ReqId]:
        finished_sending_reqs = self.finished_sending_reqs
        self.finished_sending_reqs = set()

        # Handle timeout to avoid stranding blocks on remote.
        now = time.perf_counter()

        expired_transfer_id = []
        for transfer_id, send_meta in self.reqs_need_send.items():
            if (
                send_meta.p_req_id
                and send_meta.expire_time < now
                and send_meta.sending == 0
            ):
                logger.warning(
                    "Request %s timed out after %d seconds without "
                    "being sent. Freeing its blocks on the producer side.",
                    send_meta.p_req_id,
                    envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                )
                self.xfer_stats.record_kv_expired_req()
                finished_sending_reqs.add(send_meta.p_req_id)
                expired_transfer_id.append(transfer_id)

        for transfer_id in expired_transfer_id:
            del self.reqs_need_send[transfer_id]

        return finished_sending_reqs

    def get_finished(self) -> tuple[set[str] | None, set[str] | None]:
        """
        Get requests that are done sending or recving on this specific worker.
        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        recv_fut = None
        send_fut = None
        if not self.is_kv_producer:
            recv_fut = asyncio.run_coroutine_threadsafe(
                self.fetch_finished_recving_reqs(), self.receiver_loop
            )

        if not self.is_kv_consumer:
            send_fut = asyncio.run_coroutine_threadsafe(
                self.fetch_finished_sending_reqs(), self.sender_loop
            )

        finished_recving_reqs = recv_fut.result() if recv_fut else set()
        finished_sending_reqs = send_fut.result() if send_fut else set()

        if finished_sending_reqs or finished_recving_reqs:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving",
                self.tp_rank,
                len(finished_sending_reqs),
                len(finished_recving_reqs),
            )

        return finished_sending_reqs or None, finished_recving_reqs or None

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Return transfer stats collected since the last call, or None
        if nothing has been recorded in this interval."""
        if self.xfer_stats.is_empty():
            return None
        return self.xfer_stats.clone_and_reset()

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        if not pull_metas:
            return
        req_ids = set(pull_metas)
        # Bind the request to the fan-out selected for this engine. A TP1
        # consumer can support both widths, but it must never advertise both
        # on one pull, even if bootstrap returned only the first worker.
        first = next(iter(pull_metas.values()))
        producer_tp = first.producer_tp_size
        if producer_tp <= 0 or any(
            meta.remote_engine_id != first.remote_engine_id or meta.producer_tp_size != producer_tp
            for meta in pull_metas.values()
        ):
            self._fail_pull_metas(pull_metas, "Missing or inconsistent Mooncake pull topology")
            return
        tp2 = producer_tp == 2 and getattr(self, "glm53_kda_tp2_to_tp1", False)
        tp4 = producer_tp == 4 and getattr(self, "glm53_kda_tp4_to_tp1", False)
        indexer_layout = getattr(self, "glm53_indexer_kcache_layout", "") if tp2 or tp4 else ""
        metadata = MooncakeXferMetadata(
            remote_hostname=self.hostname,
            remote_port=self.rpc_port,
            remote_tp_size=self.tp_size,
            remote_tp_rank=self.tp_rank,
            req_blocks={
                req_id: (pull_meta.transfer_id, pull_meta.local_block_ids)
                for req_id, pull_meta in pull_metas.items()
            },
            kv_caches_base_addr=self.kv_caches_base_addr,
            block_lens=self.block_len_per_layer,
            kv_block_lens=self.kv_block_len_per_layer,
            registered_layer_names=self.registered_layer_names,
            registered_layer_indices=self.registered_layer_indices,
            registered_group_indices=self.registered_group_indices,
            num_blocks_per_layer=self.num_blocks_per_layer,
            glm53_kda_tp2_to_tp1=tp2 and not indexer_layout,
            glm53_kda_layouts=getattr(self, "glm53_kda_layouts", {}),
            glm53_physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            glm53_kernel_block_size=self.block_size,
            glm53_prefill_tokens={req_id: pull_meta.prefill_tokens for req_id, pull_meta in pull_metas.items()},
            glm53_kda_tp4_to_tp1=tp4 and not indexer_layout,
            glm53_indexer_producer_tp=producer_tp if indexer_layout else 0,
            glm53_indexer_kcache_layout=indexer_layout,
        )

        encoded_data = self._encoder.encode(metadata)
        logger.debug(
            "Size of encoded MooncakeXferMetadata: %d bytes", len(encoded_data)
        )
        logger.debug(
            "Sending kv transfer request for %s on path: %s", req_ids, worker_addr
        )

        # Send query for the request.
        try:
            with make_zmq_socket(
                self.async_zmq_ctx, worker_addr, zmq.DEALER, bind=False, linger=0
            ) as sock:
                sock.setsockopt(zmq.RCVTIMEO, int(_pull_timeout_seconds() * 1000))
                await sock.send(encoded_data)
                # Responses can span multiple messages. Count each request
                # once per producer socket before updating shared TP progress.
                pending = req_ids.copy()
                while True:
                    ret_msg = await sock.recv()
                    response = self._xfer_resp_decoder.decode(ret_msg)
                    if response.status == MooncakeXferResponseStatus.ERROR:
                        logger.error(
                            "Error happens during transferring kvcache for %s: %s",
                            req_ids,
                            response.err_msg,
                        )
                        if not response.err_reqs:
                            response = MooncakeXferResponse(
                                status=MooncakeXferResponseStatus.ERROR,
                                err_reqs=list(pull_metas),
                                err_msg=response.err_msg,
                            )
                        self.process_pulling_result(response, pull_metas)
                        self.xfer_stats.record_failed_recv()
                        return
                    reported = (response.ok_reqs or []) + (response.err_reqs or [])
                    if len(set(reported)) != len(reported) or not pending.issuperset(reported):
                        raise ValueError("Duplicate or unknown Mooncake response ID")
                    pending.difference_update(reported)
                    if response.status == MooncakeXferResponseStatus.FINISH and pending:
                        raise ValueError(f"Mooncake FINISH missing request IDs: {pending}")
                    if response.status == MooncakeXferResponseStatus.CONTINUE and not reported:
                        raise ValueError("Empty Mooncake CONTINUE response")
                    self.process_pulling_result(response, pull_metas)
                    if response.status == MooncakeXferResponseStatus.FINISH:
                        break
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")
        except Exception as e:
            logger.error("MooncakeXferMetadata transfer failed for %s: %s", req_ids, e)
            self._fail_pull_metas(pull_metas, str(e))
            self.xfer_stats.record_failed_recv()
            return

    def process_pulling_result(
        self,
        response: MooncakeXferResponse,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        ok_reqs: list[ReqId] = response.ok_reqs or []
        err_reqs: list[ReqId] = response.err_reqs or []

        if err_reqs:
            self._kv_load_error = (
                f"Mooncake KV receive failed for {err_reqs}: {response.err_msg}"
            )
            logger.error("%s", self._kv_load_error)
            return

        for req_id in dict.fromkeys(ok_reqs):
            pull_meta = pull_metas[req_id]
            # No race because we are in async loop.
            pull_meta.pull_tasks_count -= 1
            if pull_meta.pull_tasks_count == 0:
                if ((getattr(self, "glm53_kda_tp2_to_tp1", False)
                     or getattr(self, "glm53_kda_tp4_to_tp1", False))
                        and getattr(self, "_glm53_kda_verify_dir", None)
                        and any(pull_meta.local_block_ids)):
                    self._verify_received_glm53_kda(req_id, pull_meta)
                self.finished_recving_reqs.add(pull_meta.d_req_id)
                log_ttft_event(
                    "d_kv_ready",
                    transfer_id=pull_meta.transfer_id,
                    req_id=pull_meta.d_req_id,
                )

        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)

    def _fail_pull_metas(
        self, pull_metas: dict[ReqId, PullReqMeta], err_msg: str
    ) -> None:
        """Report a fatal receive error without releasing invalid KV for decoding."""
        self.process_pulling_result(
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_reqs=list(pull_metas),
                err_msg=err_msg,
            ),
            pull_metas,
        )

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str):
        url = remote_bootstrap_addr + "/query"
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(url)
                response.raise_for_status()
                data: dict = response.json()
                for _, dp_entry in data.items():
                    remote_engine_id = dp_entry["engine_id"]
                    worker_addr = {
                        int(tp_rank): {
                            int(pp_rank): addr
                            for pp_rank, addr in tp_entry.items()
                        }
                        for tp_rank, tp_entry in dp_entry["worker_addr"].items()
                    }
                    remote_pcp_size = int(dp_entry.get("pcp_size", 1) or 1)
                    remote_layer_split = bool(
                        dp_entry.get("enable_dsa_cache_layer_split", False)
                    )
                    num_virtual = len(worker_addr)
                    _validate_bootstrap_worker_topology(
                        worker_addr,
                        remote_pcp_size,
                        remote_layer_split,
                    )
                    self._remote_agents[remote_engine_id] = worker_addr
                    self._remote_pcp_info[remote_engine_id] = (
                        remote_pcp_size,
                        remote_layer_split,
                    )
                    self._tp_size[remote_engine_id] = (
                        num_virtual // remote_pcp_size
                        if remote_layer_split
                        else num_virtual
                    )
        except Exception as e:
            logger.error(
                "Failed to connect to bootstrap server %s: %s",
                remote_bootstrap_addr,
                e,
            )

        # Always notify others regardless of connection success or failure.
        self._pending_bootstrap_queries[remote_bootstrap_addr].set()
        del self._pending_bootstrap_queries[remote_bootstrap_addr]

    def receive_kv(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        producer_tp = self._tp_size[remote_engine_id]
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(producer_tp)
        remote_pcp_size, remote_layer_split = self._remote_pcp_info.get(
            remote_engine_id, (1, False)
        )
        if remote_pcp_size > 1:
            if not remote_layer_split:
                virtual_ranks = [
                    tp_rank * remote_pcp_size for tp_rank in remote_tp_ranks
                ]
            else:
                virtual_ranks = [
                    tp_rank * remote_pcp_size + pcp_rank
                    for tp_rank in remote_tp_ranks
                    for pcp_rank in range(remote_pcp_size)
                ]
        else:
            virtual_ranks = remote_tp_ranks
        worker_addrs: list[str] = []
        selected_remote_pp: dict[int, list[int]] = {}
        for remote_tp_rank in virtual_ranks:
            pp_to_addr = self._remote_agents[remote_engine_id][remote_tp_rank]
            if self.pp_size == len(pp_to_addr) and self.pp_rank in pp_to_addr:
                pp_ranks = [self.pp_rank]
            else:
                pp_ranks = sorted(pp_to_addr)
            selected_remote_pp[remote_tp_rank] = pp_ranks
            worker_addrs.extend(pp_to_addr[pp_rank] for pp_rank in pp_ranks)

        count = len(worker_addrs)
        if producer_tp != self.tp_size and (
            getattr(self, "glm53_kda_tp2_to_tp1", False)
            or getattr(self, "glm53_kda_tp4_to_tp1", False)
        ):
            # A prefix of the replicated PCP ranks also passes the generic
            # bootstrap stride check. Require one distinct PP1 endpoint per shard.
            if (remote_layer_split or (producer_tp, remote_pcp_size) not in ((2, 4), (4, 2))
                    or count != producer_tp or len(set(worker_addrs)) != producer_tp):
                self._fail_pull_metas(pull_metas, "Incomplete or incompatible GLM53 KDA producer topology")
                return
        logger.debug(
            "Receiving Mooncake KV for engine %s from producer virtual TP "
            "ranks %s (pcp_size=%d, layer_split=%s) and PP ranks %s",
            remote_engine_id,
            virtual_ranks,
            remote_pcp_size,
            remote_layer_split,
            selected_remote_pp,
        )
        for pull_meta in pull_metas.values():
            pull_meta.producer_tp_size = producer_tp
            pull_meta.pull_tasks_count = count
        for worker_addr in worker_addrs:
            asyncio.create_task(
                self.receive_kv_from_single_worker(worker_addr, pull_metas)
            )

    async def handle_new_engine_id(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_bootstrap_addr = next(iter(pull_metas.values())).remote_bootstrap_addr
        if remote_bootstrap_addr not in self._pending_bootstrap_queries:
            self._pending_bootstrap_queries[remote_bootstrap_addr] = asyncio.Event()
            await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
        else:
            await self._pending_bootstrap_queries[remote_bootstrap_addr].wait()

        if remote_engine_id not in self._remote_agents:
            self._fail_pull_metas(
                pull_metas,
                f"engine_id {remote_engine_id} not found at "
                f"{remote_bootstrap_addr}",
            )
            return

        self.receive_kv(remote_engine_id, pull_metas)

    async def _start_load_kv(
        self, reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]]
    ):
        for remote_engine_id, pull_metas in reqs_to_recv.items():
            if remote_engine_id not in self._remote_agents:
                asyncio.create_task(
                    self.handle_new_engine_id(remote_engine_id, pull_metas)
                )
            else:
                self.receive_kv(remote_engine_id, pull_metas)

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata):
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            send_meta = self.reqs_need_send.get(transfer_id)
            if send_meta is not None and send_meta.p_req_id:
                if send_meta.p_req_id != p_req_id:
                    # Never rebind an event that a D pull may already hold.
                    # Only the unused second request's blocks can be freed.
                    logger.warning("Transfer %s already belongs to %s, ignoring %s",
                                   transfer_id, send_meta.p_req_id, p_req_id)
                    if block_ids:
                        self.finished_sending_reqs.add(p_req_id)
                    continue
                if send_meta.ready.is_set():
                    continue
            if block_ids:
                if self._pcp_dummy_sender:
                    # Plain PCP replicates the gathered cache: only CP rank 0
                    # transfers. Dummy CP ranks complete immediately so the
                    # executor-side finished-sending aggregation does not wait
                    # on them.
                    self.reqs_need_send.pop(transfer_id, None)
                    self.finished_sending_reqs.add(p_req_id)
                    continue
                # Already gone through request_finished()
                if send_meta is None:
                    # An ignored second owner may finish after the first
                    # owner's source was already released.
                    self.finished_sending_reqs.add(p_req_id)
                    continue
                send_meta.p_req_id = p_req_id
                send_meta.local_block_ids = block_ids
                send_meta.prefill_tokens = metadata.prefill_tokens.get(p_req_id, 0)
                send_meta.expire_time = (
                    time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
                send_meta.ready.set()
                log_ttft_event(
                    "p_ready",
                    transfer_id=transfer_id,
                    req_id=p_req_id,
                )
            else:
                # From update_state_after_alloc(),
                # but not reach request_finished() yet
                # This may be already created by send_kv_to_decode()
                # when D is sending MooncakeXferMetadata.
                if send_meta is None:
                    self.reqs_need_send[transfer_id] = SendBlockMeta(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
                elif not send_meta.p_req_id:
                    # Claim a D-created event before the waiting pull times out.
                    send_meta.p_req_id = p_req_id
        for transfer_id in metadata.reqs_not_processed:
            send_meta = self.reqs_need_send.get(transfer_id)
            if (send_meta is not None and not send_meta.ready.is_set()
                    and (not send_meta.p_req_id or send_meta.p_req_id in metadata.aborted_req_ids)):
                del self.reqs_need_send[transfer_id]

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        if not self.is_kv_producer and metadata.reqs_to_recv:
            asyncio.run_coroutine_threadsafe(
                self._start_load_kv(metadata.reqs_to_recv), self.receiver_loop
            )

        if not self.is_kv_consumer and (
            metadata.reqs_to_send or metadata.reqs_not_processed
        ):
            asyncio.run_coroutine_threadsafe(
                self.record_send_reqs(metadata), self.sender_loop
            )

    def _producer_cache_is_replicated(self) -> bool:
        return self.transfer_topo.local_replicates_kv_cache

    def _verify_received_glm53_kda(self, req_id, pull_meta):
        # A single consumer can serve TP1, TP2 and TP4 peers. Only a successful
        # heterogeneous transfer has per-producer KDA segments to digest.
        producer_tp_size = pull_meta.producer_tp_size
        if not ((producer_tp_size == 2 and getattr(self, "glm53_kda_tp2_to_tp1", False))
                or (producer_tp_size == 4 and getattr(self, "glm53_kda_tp4_to_tp1", False))):
            return
        for name, remote_layout in self.glm53_kda_layouts.items():
            local_layout = dict(remote_layout, heads=remote_layout["heads"] // producer_tp_size)
            remote_payload = self.kv_block_len_per_layer[self.registered_layer_names.index(name)]
            blocks = pull_meta.local_block_ids[self._layer_group_indices[name]]
            ranked_segments = []
            for rank in range(producer_tp_size):
                segments = plan_tp_to_tp1(
                    local_layout, remote_layout, tp_rank=rank,
                    producer_tp_size=producer_tp_size,
                    local_payload=remote_payload // producer_tp_size,
                    remote_payload=remote_payload,
                )
                ranked_segments.append((rank, segments))
            for block in blocks:
                if block != NULL_BLOCK_ID:
                    self._verify_glm53_kda_page("D", req_id, name, block, block, ranked_segments)

    def _verify_glm53_kda_page(self, role, request_id, name, block,
                               destination_block, ranked_segments):
        directory = getattr(self, "_glm53_kda_verify_dir", None)
        if not directory:
            return
        cache = self._glm53_kda_verify_caches[name]
        page = memoryview(cache[block].contiguous().view(torch.uint8).cpu().numpy()).cast("B")
        records = []
        for producer_rank, segments in ranked_segments:
            for source, destination, length in segments:
                offset = source if role == "P" else destination
                records.append({"request_id": request_id, "layer": name,
                                "destination_block": destination_block,
                                "producer_tp_rank": producer_rank,
                                "destination_offset": destination, "length": length,
                                "sha256": hashlib.sha256(page[offset:offset + length]).hexdigest()})
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        with (output / f"{role}.dp{self.dp_rank}.tp{self.tp_rank}.jsonl").open("a") as stream:
            stream.write("".join(json.dumps(record) + "\n" for record in records))

    def _glm53_kda_transfer_supported(self, producer_tp_size: int = 2) -> bool:
        if producer_tp_size not in (2, 4):
            return False
        model = getattr(self, "model_config", None)
        architectures = getattr(getattr(model, "hf_config", None), "architectures", [])
        text_config = getattr(model, "hf_text_config", None) or getattr(
            getattr(model, "hf_config", None), "text_config", None
        )
        config = self.vllm_config
        parallel = getattr(config, "parallel_config", None)
        speculative = getattr(config, "speculative_config", None)
        if (
            "Glm5NextForConditionalGeneration" not in architectures
            or tuple(getattr(text_config, field, None) for field in (
                "linear_num_heads", "linear_head_dim", "linear_conv_kernel_dim"
            )) != (64, 128, 4)
            or getattr(speculative, "num_speculative_tokens", 0) != 3
            or getattr(self, "dsa_layer_split_enabled", False)
            or glm53_kda_cp_head_shard_enabled(config)
            or getattr(parallel, "pipeline_parallel_size", 1) != 1
            or getattr(parallel, "decode_context_parallel_size", 1) != 1
        ):
            return False
        topology = (
            self.tp_size,
            getattr(parallel, "prefill_context_parallel_size", 1),
            getattr(parallel, "data_parallel_size", 1),
            getattr(parallel, "data_parallel_size_local", 1),
        )
        return topology == ((1, 1, 8, 8) if self.is_kv_consumer else
                            (producer_tp_size, 8 // producer_tp_size, 1, 1))

    def _validate_glm53_kda_hetero(self, meta: MooncakeXferMetadata) -> None:
        capability = {2: "glm53_kda_tp2_to_tp1", 4: "glm53_kda_tp4_to_tp1"}.get(self.tp_size)
        local_encoding = getattr(self, "glm53_indexer_kcache_layout", "")
        remote_encoding = meta.glm53_indexer_kcache_layout
        if local_encoding or remote_encoding or meta.glm53_indexer_producer_tp:
            if local_encoding not in ("normal", "preshuffle") or local_encoding != remote_encoding:
                raise ValueError(
                    "GLM53 indexer K-cache layout missing or incompatible: "
                    f"producer={local_encoding or 'missing'}, consumer={remote_encoding or 'missing'}"
                )
            negotiated = (
                meta.glm53_indexer_producer_tp == self.tp_size
                and not meta.glm53_kda_tp2_to_tp1 and not meta.glm53_kda_tp4_to_tp1
            )
        else:
            negotiated = (capability is not None and getattr(meta, capability, False)
                          and meta.glm53_kda_tp2_to_tp1 != meta.glm53_kda_tp4_to_tp1)
        if not (
            capability is not None
            and getattr(self, capability, False)
            and negotiated
            and meta.remote_tp_size == 1
            and meta.remote_tp_rank == 0
        ):
            raise ValueError("GLM53 KDA TP2/PCP4 or TP4/PCP2 to TP1/DP8 capability not negotiated")
        local_layouts = self.glm53_kda_layouts
        if not local_layouts or set(local_layouts) != set(meta.glm53_kda_layouts):
            raise ValueError("GLM53 KDA producer/consumer state layer sets differ")
        for names in (self.registered_layer_names, meta.registered_layer_names):
            if len(names) != len(set(names)):
                raise ValueError("GLM53 KDA transfer requires unique registered layers")
        # Generic PP alignment permits a subset. KDA requires PP1 on both
        # sides, so a consumer-only attention layer would never be populated.
        if set(self.registered_layer_names) != set(meta.registered_layer_names):
            raise ValueError("GLM53 KDA producer/consumer registered layer sets differ")
        for name, layout in local_layouts.items():
            if name not in meta.registered_layer_names or name not in self.registered_layer_names:
                raise ValueError("GLM53 KDA transfer references an unregistered state layer")
            local_index = self.registered_layer_names.index(name)
            remote_index = meta.registered_layer_names.index(name)
            plan_tp_to_tp1(
                layout,
                meta.glm53_kda_layouts[name],
                producer_tp_size=self.tp_size, tp_rank=self.tp_rank,
                local_payload=self.kv_block_len_per_layer[local_index],
                remote_payload=meta.kv_block_lens[remote_index],
            )
        logger.info(
            "GLM53 KDA TP%d/PCP%d to TP1/DP8 state transfer negotiated: "
            "producer_tp_rank=%d, state_layers=%d; component-wise conv/SSM copies; "
            "producer_kernel=%d, producer_page_factor=%d, "
            "consumer_kernel=%d, consumer_page_factor=%d",
            self.tp_size, 8 // self.tp_size, self.tp_rank, len(local_layouts), self.block_size,
            self._physical_blocks_per_logical_kv_block,
            meta.glm53_kernel_block_size, meta.glm53_physical_blocks_per_logical,
        )

    def _get_transfer_regions(
        self,
        base_addrs: list[int],
        block_lens: list[int],
        kv_block_lens: list[int],
        layer_names: list[str],
        layer_indices: list[int],
        group_indices: list[int] | None = None,
        num_blocks_per_layer: list[int] | None = None,
    ) -> list[TransferRegion]:
        if not group_indices:
            group_indices = [
                self._layer_group_indices.get(layer_name, 0)
                for layer_name in layer_names
            ]
        return _expand_transfer_regions(
            base_addrs=base_addrs,
            block_lens=block_lens,
            kv_block_lens=kv_block_lens,
            layer_names=layer_names,
            layer_indices=layer_indices,
            # One transfer region per v0.28 page, including both K and V.
            is_kv_layout_blocks_first=False,
            group_indices=group_indices,
            num_blocks_per_layer=num_blocks_per_layer,
        )

    def _get_sender_transfer_plan(
        self,
        local_kv_block_len: int,
        remote_kv_block_len: int,
        remote_tp_rank: int,
        remote_tp_size: int,
    ) -> tuple[bool, int, int, int]:
        return _compute_sender_transfer_plan(
            transfer_topo=self.transfer_topo,
            remote_tp_rank=remote_tp_rank,
            remote_tp_size=remote_tp_size,
            local_kv_block_len=local_kv_block_len,
            remote_kv_block_len=remote_kv_block_len,
            producer_cache_replicated=self._producer_cache_is_replicated(),
        )

    def _log_debug_cache_registration(
        self, layer_name: str, cache: torch.Tensor
    ) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "Mooncake register view layer=%s shape=%s stride=%s "
            "storage_offset=%d contiguous=%s dense=%s data_ptr=%d",
            layer_name,
            tuple(cache.shape),
            tuple(cache.stride()),
            cache.storage_offset(),
            cache.is_contiguous(),
            _get_tensor_dense_flag(cache),
            cache.data_ptr(),
        )


def group_concurrent_contiguous(
    src_indices: list[int], dst_indices: list[int]
) -> tuple[list[list[int]], list[list[int]]]:
    """Vectorised NumPy implementation."""
    if len(src_indices) == 0:
        return [], []

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def get_mooncake_side_channel_port(vllm_config: VllmConfig) -> int:
    # This logic is now centralized
    return (
        envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
        + vllm_config.parallel_config.data_parallel_index
        * vllm_config.parallel_config.tensor_parallel_size
    )


def _async_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


def should_launch_bootstrap_server(vllm_config: VllmConfig) -> bool:
    assert (parallel_config := vllm_config.parallel_config)
    kv_role = getattr(vllm_config.kv_transfer_config, "kv_role", None)
    if kv_role not in ("kv_producer", "kv_both"):
        return False
    if parallel_config.prefill_context_parallel_size > 1:
        if kv_role != "kv_producer":
            return False
        pcp_group = get_pcp_group()
        # GroupCoordinator.rank is global. Never use local_rank or a fallback
        # that assumes rank zero when the distributed group is unavailable.
        if pcp_group.rank != 0 or not pcp_group.is_first_rank:
            return False
    # Only the TP=0, PP=0 worker of the designated engine should launch it.
    if get_tensor_model_parallel_rank() != 0:
        return False
    if get_pp_group().rank_in_group != 0:
        return False

    # In hybrid or external LB mode,
    # each instance should have its own bootstrap server.
    if parallel_config.local_engines_only:
        return parallel_config.data_parallel_rank_local == 0

    # In internal LB mode,
    # only the first data-parallel engine should launch the bootstrap server.
    return parallel_config.data_parallel_index == 0


def get_mooncake_bootstrap_addr(vllm_config: VllmConfig) -> tuple[str, int]:
    """
    Returns the address of the Mooncake bootstrap server.
    This is only used by prefillers to register workers.
    Decoders should get addr from kv_transfer_params.
    """
    assert (parallel_config := vllm_config.parallel_config)
    if parallel_config.local_engines_only:
        # In hybrid or external LB mode, connect to local server.
        host = "127.0.0.1"
    elif parallel_config.nnodes_within_dp > 1:
        # Internal LB multi-node TP/PP uses the model-parallel master as the
        # single bootstrap endpoint for all ranks in the engine.
        host = parallel_config.master_addr
    else:
        host = parallel_config.data_parallel_master_ip
    port = envs.VLLM_MOONCAKE_BOOTSTRAP_PORT
    return (host, port)
