# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import re
import sys
import threading
import time
import weakref
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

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
    KVConnectorWorkerMetadata,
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
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.block_table import BlockTable
from vllm.v1.worker.utils import select_common_block_size
from .glm53_kda_transfer import plan_tp_to_tp1, state_layout

from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.step5_aux import (
    create_step5_aux_manager,
    snapshot_capacity,
)
from vllm_hcu.runtime_compat.step5 import is_step5_pd_config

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


_ATTEMPT_PREFIX = "step5-attempt:"


def _step5_wire_id(params: dict[str, Any]) -> str | None:
    """P and D must share a fresh transfer_id for every attempt, including retries.

    Proxies that reuse a business ID must also supply the same fresh
    transfer_attempt_id on both legs. Never derive it from local request IDs
    or counters: either endpoint can miss a previous request entirely.
    """
    tid = params.get("transfer_id")
    if not isinstance(tid, str) or not tid.strip() or tid.startswith(_ATTEMPT_PREFIX):
        return None
    if "transfer_attempt_id" not in params:
        return tid
    attempt = params["transfer_attempt_id"]
    if not isinstance(attempt, str) or not attempt.strip():
        return None
    # Length framing keeps arbitrary delimiters unambiguous. Reserve the
    # prefix above so a legacy transfer cannot impersonate a scoped one.
    return f"{_ATTEMPT_PREFIX}{len(tid)}:{tid}{attempt}"


@lru_cache(maxsize=256)
def _canonical_bootstrap_addr(addr: str) -> str:
    """Require an absolute HTTP(S) base before reserving the transfer ID."""
    # HTTPX normalizes host names and default ports but also accepts relative
    # references. urlsplit.port validates the numeric range of explicit ports.
    scheme, _, rest = addr.partition(":")
    if scheme.lower() not in ("http", "https"):
        raise ValueError("Mooncake bootstrap requires HTTP(S)")
    # Some HTTPX releases look up default ports before lowercasing the scheme.
    parsed = httpx.URL(f"{scheme.lower()}:{rest}")
    host = parsed.raw_host
    if b":" in host:
        # HTTPX keeps the input IPv6 spelling. Use one identity for ownership,
        # bootstrap and cancellation, preserving the scope ID and URL authority.
        literal = ipaddress.IPv6Address(parsed.host)
        if literal.scope_id and any(c.isspace() for c in literal.scope_id):
            raise ValueError("Invalid Mooncake IPv6 scope")
        parsed = parsed.copy_with(host=literal.compressed)
    else:
        # Validate HTTPX's ASCII/IDNA representation locally. A final root dot
        # and internal service names with underscores are both valid here.
        name = host.removesuffix(b".")
        if len(name) > 253 or not all(
            re.fullmatch(rb"[a-zA-Z0-9_](?:[a-zA-Z0-9_-]{0,61}[a-zA-Z0-9_])?", label)
            for label in name.split(b".")
        ):
            raise ValueError("Invalid Mooncake bootstrap host")
    url = urlsplit(str(parsed))
    if not parsed.host or not url.hostname or url.port == 0:
        raise ValueError("Mooncake bootstrap requires an HTTP(S) host and valid port")
    return url._replace(path=url.path.rstrip("/"), fragment="").geturl()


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
    # Logical sizes, before flattening TP x PCP. Older servers omit both.
    tp_size: int | None = None
    pp_size: int | None = None

    def registration_complete(self) -> bool:
        """Validate declared dimensions and wait for every expected rank."""
        tp, pp = self.tp_size, self.pp_size
        if tp is None and pp is None:
            # Older producers only report addresses. The caller still checks
            # their rank layout, but cannot discover an absent trailing rank.
            return True
        if type(tp) is not int or type(pp) is not int or min(tp, pp, self.pcp_size) <= 0:
            raise ValueError("Mooncake requires positive TP, PP and PCP sizes")
        expected = tp * (self.pcp_size if self.enable_dsa_cache_layer_split else 1)
        for rank, stages in self.worker_addr.items():
            if (
                not 0 <= rank < tp * self.pcp_size
                or (not self.enable_dsa_cache_layer_split and rank % self.pcp_size)
                or any(not 0 <= stage < pp for stage in stages)
            ):
                raise ValueError("Mooncake rank outside declared producer topology")
        return len(self.worker_addr) == expected and all(
            len(stages) == pp for stages in self.worker_addr.values()
        )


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
    endpoints = [addr for stages in worker_addr.values() for addr in stages.values()]
    if len(set(endpoints)) != len(endpoints) or not all(endpoints):
        raise ValueError("Mooncake bootstrap requires a distinct address for each worker")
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
    if not pp_ranks:
        raise ValueError("Mooncake bootstrap registered no PP workers")
    if pp_ranks != tuple(range(len(pp_ranks))):
        raise ValueError(
            "Mooncake bootstrap registered non-contiguous PP ranks: "
            f"{pp_ranks}"
        )


class HCUMooncakeBootstrapServer(MooncakeBootstrapServer):
    """Bootstrap server that records PCP topology per engine."""

    def __init__(self, host: str, port: int, *, tp_size: int, pp_size: int):
        super().__init__(host, port)
        self.tp_size = tp_size
        self.pp_size = pp_size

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
        if (
            not 0 <= payload.tp_rank < self.tp_size * payload.pcp_size
            or not 0 <= payload.pp_rank < self.pp_size
            or (not payload.enable_dsa_cache_layer_split and payload.tp_rank % payload.pcp_size)
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Worker outside the producer topology: "
                    f"tp_rank={payload.tp_rank}, pp_rank={payload.pp_rank}"
                ),
            )

        if not payload.addr.strip():
            raise HTTPException(status_code=400, detail="Missing worker address")
        if payload.dp_rank not in self.workers:
            self.workers[payload.dp_rank] = HCUEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                tp_size=self.tp_size,
                pp_size=self.pp_size,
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
        if any(
            payload.addr in stages.values() for stages in dp_entry.worker_addr.values()
        ):
            raise HTTPException(status_code=400, detail="Duplicate worker address")
        tp_entry = dp_entry.worker_addr.setdefault(payload.tp_rank, {})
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
        # A contiguous prefix (e.g. TP0 and TP1 of TP4) looks like a smaller
        # complete group to legacy clients. Never publish such a prefix.
        return {
            rank: entry if entry.registration_complete() else replace(entry, worker_addr={})
            for rank, entry in self.workers.items()
        }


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
    # Per-request replicated DSA summaries and pending K/Z destinations.
    dsa_aux: dict[str, dict[str, tuple[int, int, int, int, int, int, int, int]]] = (
        msgspec.field(default_factory=dict)
    )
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
    # Subset of err_reqs for which this sender guarantees no further writes.
    # Older consumers still see an error, never a successful KV transfer.
    retired_reqs: list[ReqId] | None = None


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
    cancelled: bool = field(default=False, init=False)
    bootstrap_error: str | None = field(default=None, init=False)
    num_prompt_tokens: int = 0
    dsa_aux: dict[str, tuple[int, int, int, int, int, int, int, int]] = field(
        default_factory=dict
    )
    prefill_tokens: int = 0
    # Snapshot alongside the endpoints. Bootstrap may refresh the same
    # engine through another address before the socket tasks start.
    producer_tp_size: int = 0


class _RetiredTransfers:
    """Remember recent completions even if a new producer reuses the key."""

    def __init__(self, capacity: int = 4096):
        self._ids: OrderedDict[TransferId, None] = OrderedDict()
        self._completed: OrderedDict[tuple[TransferId, ReqId], None] = OrderedDict()
        # Before P admission there is no durable SendBlockMeta to own the
        # no-write promise. Keep these identities out of the evictable LRU.
        self._unclaimed: dict[TransferId, set[ReqId]] = {}
        self._unclaimed_count = 0
        self._capacity = capacity

    def fence_unclaimed(self, transfer_id: TransferId, req_id: ReqId) -> bool:
        if req_id in self._unclaimed.get(transfer_id, ()):
            return True
        if self._unclaimed_count >= self._capacity:
            # Report a normal failure instead of certifying a safe release
            # when we cannot retain the fence until publication or abort.
            return False
        self._unclaimed.setdefault(transfer_id, set()).add(req_id)
        self._unclaimed_count += 1
        return True

    def claim(self, transfer_id: TransferId) -> set[ReqId]:
        consumers = self._unclaimed.pop(transfer_id, set())
        self._unclaimed_count -= len(consumers)
        return consumers

    def add(self, transfer_id: TransferId, consumers=()) -> None:
        for req_id in self.claim(transfer_id):
            self.remember_consumer(transfer_id, req_id)
        self._ids[transfer_id] = None
        self._ids.move_to_end(transfer_id)
        if len(self._ids) > self._capacity:
            self._ids.popitem(last=False)
        for req_id in consumers:
            self.remember_consumer(transfer_id, req_id)

    def remember_consumer(self, transfer_id: TransferId, req_id: ReqId) -> None:
        """Retire one known D identity without retiring the entire transfer."""
        key = (transfer_id, req_id)
        self._completed[key] = None
        self._completed.move_to_end(key)
        if len(self._completed) > self._capacity:
            self._completed.popitem(last=False)

    def completed(self, transfer_id: TransferId, req_id: ReqId) -> bool:
        return ((transfer_id, req_id) in self._completed
                or req_id in self._unclaimed.get(transfer_id, ()))

    def discard(self, transfer_id: TransferId) -> None:
        # Only clear the current transfer marker, not retired D identities.
        self._ids.pop(transfer_id, None)

    def __contains__(self, transfer_id: TransferId) -> bool:
        return transfer_id in self._ids


class _EarlyReleases:
    """Bounded, expiring release intents. Never block a sender on empty KV."""

    def __init__(self, capacity: int = 4096):
        self._entries: OrderedDict[
            TransferId, tuple[float, int, set[int], set[ReqId]]
        ] = OrderedDict()
        self._capacity = capacity
        self._consumer_count = 0

    def _drop_oldest(self) -> None:
        _, (_, _, _, consumers) = self._entries.popitem(last=False)
        self._consumer_count -= len(consumers)

    def expire(self) -> None:
        now = time.perf_counter()
        while self._entries and next(iter(self._entries.values()))[0] <= now:
            self._drop_oldest()

    def remember(self, tid: TransferId, tp_size: int, rank: int, ids: set[ReqId]) -> None:
        self.expire()
        if tid not in self._entries:
            deadline = time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
            self._entries[tid] = (deadline, tp_size, set(), set())
        _, size, ranks, consumers = self._entries[tid]
        # Keep all known identities for replay protection, but credit each
        # rank at most once, and only for the first observed topology.
        self._consumer_count += len(ids - consumers)
        consumers.update(ids)
        if size == tp_size:
            ranks.add(rank)
        # Evicted producers still have normal safe timeout reclamation.
        while self._consumer_count > self._capacity:
            self._drop_oldest()

    def pop(self, tid: TransferId) -> tuple[int, set[int], set[ReqId]] | None:
        self.expire()
        entry = self._entries.pop(tid, None)
        if entry is None:
            return None
        self._consumer_count -= len(entry[3])
        return entry[1:]


# A page number belongs to one KV group on one destination worker/rank.
_Destination = tuple[str, int, int, int]


def _destination_pages(meta: MooncakeXferMetadata, groups, retired: list[ReqId]):
    """Check the complete RPC before any source can become ready and write."""
    pages: dict[TransferId, dict[_Destination, set[int]]] = defaultdict(dict)
    conflicts: set[TransferId] = set()
    seen: dict[_Destination, set[int]] = defaultdict(set)
    for rid, (tid, destinations) in meta.req_blocks.items():
        if rid in retired:
            continue
        for index, blocks in enumerate(destinations):
            if not blocks:
                continue
            key = (meta.remote_hostname, meta.remote_port, meta.remote_tp_rank, index)
            unique = set(blocks)
            count = len(blocks)
            # Only Mamba strips null placeholders during transfer planning.
            if (NULL_BLOCK_ID in unique and index < len(groups)
                    and _is_mamba_group_spec(groups[index].kv_cache_spec)):
                unique.discard(NULL_BLOCK_ID)
                count -= blocks.count(NULL_BLOCK_ID)
            if not unique:
                continue
            if len(unique) != count:
                conflicts.add(tid)
            if not seen[key].isdisjoint(unique):
                # Only scan individual owners on the exceptional overlap path.
                conflicts.add(tid)
                conflicts.update(owner for owner, other in pages.items()
                                 if key in other and not unique.isdisjoint(other[key]))
            if len(meta.req_blocks) > 1:
                seen[key].update(unique)
            if key in pages[tid]:
                pages[tid][key].update(unique)
            else:
                pages[tid][key] = unique
    return pages, conflicts


@dataclass
class SendBlockMeta:
    p_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    ready: asyncio.Event
    expire_time: float = float("inf")
    waiters: dict[int, int] = field(default_factory=dict)
    remote_tp_size: int | None = None
    consumers: set[ReqId] = field(default_factory=set)
    sent_ranks: set[int] = field(default_factory=set)
    snapshot_generation: object | None = None
    ttft_send_start_logged: bool = False
    # A publication can take longer than the bounded retirement history.
    # Keep rejected destinations fenced until this producer itself retires.
    timed_out_consumers: set[ReqId] = field(default_factory=set)

    need_send: int = 0
    prefill_tokens: int = 0
    # Multiple children can pull from the same rank in separate RPCs.
    # Hold the source once per write, but count each TP rank only once.
    active_pulls: dict[tuple[int, tuple[ReqId, ...]], MooncakeXferMetadata] = field(default_factory=dict)

    @property
    def sending(self) -> int:
        return len(self.active_pulls)

    def has_active_child(self, rank: int, req_ids: list[ReqId]) -> bool:
        if not self.active_pulls:
            return False
        requested = set(req_ids)
        return any(other == rank and not requested.isdisjoint(ids)
                   for other, ids in self.active_pulls)

    @property
    def sent(self) -> int:
        return len(self.sent_ranks)

    @property
    def sending_ranks(self) -> set[int]:
        return {rank for rank, _ in self.active_pulls}

    def drop_waiter(self, rank: int) -> None:
        self.waiters[rank] -= 1
        if not self.waiters[rank]:
            del self.waiters[rank]
        if not self.waiters and not self.active_pulls and not self.sent_ranks:
            # Waiters only reserve a provisional topology. _send_ready_batch
            # commits it after validating the destinations, before any await.
            self.remote_tp_size = None


@dataclass
class Step5ImportReleases(KVConnectorWorkerMetadata):
    """Ranks that no longer pin a request's imported DSA tail."""

    ranks: dict[ReqId, set[tuple[int, int]]]

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "Step5ImportReleases":
        assert isinstance(other, Step5ImportReleases)
        for req_id, ranks in other.ranks.items():
            self.ranks.setdefault(req_id, set()).update(ranks)
        return self


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Use (engine_id, dp_rank) to group reqs with same dp.
        # See comments in MooncakeBootstrapServer.
        self.reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]] = defaultdict(dict)
        self.reqs_to_send: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        self.reqs_not_processed: set[TransferId] = set()
        self.dsa_source_blocks: dict[TransferId, list[list[int]]] = {}
        self.dsa_preempted: set[TransferId] = set()
        self.dsa_finished: set[ReqId] = set()
        self.cancelled_pulls: set[ReqId] = set()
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
                num_prompt_tokens=int(kv_transfer_params.get("_hcu_dsa_prompt_tokens", 0)),
                prefill_tokens=prefill_tokens,
            )
        else:
            self.reqs_to_send[request_id] = (transfer_id, local_block_ids)
            source = kv_transfer_params.get("_hcu_dsa_source_blocks")
            if source is not None:
                self.dsa_source_blocks[transfer_id] = source


def _step5_request_token_budget(scheduler) -> int:
    """Maximum tokens Core can schedule for one waiter in an empty step."""
    config = scheduler.scheduler_config
    spec = scheduler.vllm_config.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
    budget = min(scheduler.max_num_scheduled_tokens, config.max_num_batched_tokens - draft_slots)
    threshold = config.long_prefill_token_threshold
    return min(budget, threshold) if threshold > 0 else budget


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

    def _bind_step5_kv_admission(self, scheduler) -> None:
        state = self.connector_scheduler
        if state is None or not state._needs_step5_aux:
            return
        if state.is_kv_consumer:
            state._decode_scheduler = weakref.proxy(scheduler)
            if (
                getattr(scheduler, "use_v2_model_runner", False)
                and scheduler.num_prefill_lookahead > 1
            ):
                # Even a local retry must be able to schedule the final
                # lookahead rows together, or chunked prefill cannot finish.
                depth = scheduler.num_prefill_lookahead
                budget = _step5_request_token_budget(scheduler)
                if budget < depth:
                    raise ValueError(
                        f"Step5 MTP prefill lookahead requires at least {depth} tokens "
                        f"per request, got {budget}. Check max_num_scheduled_tokens, "
                        "max_num_batched_tokens after drafting slots, and "
                        "long_prefill_token_threshold."
                    )
                scheduler._hcu_step5_prepare_imports = state._limit_imported_drafts
            if (
                getattr(scheduler, "num_spec_tokens", 0) > 0
                and 0 < scheduler.scheduler_config.long_prefill_token_threshold <= scheduler.num_spec_tokens
                and scheduler.dynamic_sd_lookup is None
                and scheduler.num_sampled_tokens_per_step > 0
            ):
                state._track_step5_running_batch(scheduler.kv_cache_manager)
        if state._is_hma_required:
            state._retain_step5_replay_window(scheduler)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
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

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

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
    def shutdown(self) -> None:
        worker = getattr(self, "connector_worker", None)
        if worker is not None:
            worker.shutdown()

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
        active = getattr(self, "_step5_active_pulls", {})
        for rid in finished_req_ids:
            if rid in active:
                active[rid].cancelled = True
        result = self.connector_worker.get_finished()
        for rid in result[1] or ():
            active.pop(rid, None)
        auxiliary = getattr(self.connector_worker, "_step5_aux", None)
        if auxiliary is not None:
            auxiliary.finish_pulls(result[1] or set(), finished_req_ids)
        elif result[1] and getattr(self.connector_worker, "_step5_pd", False):
            # A PP stage without sparse layers has no tail to consume.
            self._step5_no_tail = result[1]
        return result

    def build_connector_worker_meta(self) -> Step5ImportReleases | None:
        worker = self.connector_worker
        if worker is None or not worker._step5_pd or not worker.is_kv_consumer:
            return None
        auxiliary = getattr(worker, "_step5_aux", None)
        if auxiliary is None:
            released = getattr(self, "_step5_no_tail", None)
            self._step5_no_tail = None
        else:
            released = auxiliary.take_released_imports()
        if not released:
            return None
        rank = (worker.pp_rank, worker.bootstrap_tp_rank)
        return Step5ImportReleases({rid: {rank} for rid in released})

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        # Model Runner V2 may defer producer start_load_kv until post-forward.
        # Snapshot capture must know the source blocks before indexer forward.
        worker = self.connector_worker
        auxiliary = getattr(worker, "_step5_aux", None)
        if getattr(worker, "_step5_pd", False) and not worker.is_kv_producer:
            # Only the model worker owns this map. Keep the actual pending
            # object so cancellation cannot attach to a later pull by ID.
            active = self.__dict__.setdefault("_step5_active_pulls", {})
            for pulls in connector_metadata.reqs_to_recv.values():
                for rid, pull in pulls.items():
                    if any(pull.local_block_ids):
                        active[rid] = pull
            for rid in connector_metadata.cancelled_pulls:
                if rid in active:
                    active[rid].cancelled = True
        if (
            auxiliary is not None
            and not worker.is_kv_producer
            and connector_metadata.dsa_finished
        ):
            # Process cancellations before another import can reuse the same
            # physical KV block. In-flight destinations stay pinned until DMA.
            auxiliary.finish_pulls(set(), connector_metadata.dsa_finished)
        if auxiliary is not None and worker.is_kv_producer:
            assert isinstance(connector_metadata, MooncakeConnectorMetadata)
            # The scheduler can reassign the same first block in this batch.
            # Preemption drops the snapshot, not the pending transfer event.
            for transfer_id in connector_metadata.dsa_preempted:
                auxiliary.release(transfer_id)
            for transfer_id in connector_metadata.reqs_not_processed:
                auxiliary.release(transfer_id)
            for transfer_id, groups in connector_metadata.dsa_source_blocks.items():
                if transfer_id not in connector_metadata.reqs_not_processed:
                    auxiliary.track_source(transfer_id, groups)
            # These blocks belong to requests completed by the previous step.
            # Publish them before the next long prefill, rather than waiting
            # for Runner V2's deferred post-forward load hook.
            if any(any(groups) for _, groups in connector_metadata.reqs_to_send.values()):
                worker.start_load_kv(connector_metadata)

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
        self._needs_step5_aux = is_step5_pd_config(vllm_config)
        if self._needs_step5_aux:
            # Step5 allocates one import row per sequence in addition to
            # active and speculative rollback rows. Async loads bypass the
            # core running-request limit, so budget them independently.
            self._import_limit = vllm_config.scheduler_config.max_num_seqs
            self._snapshot_limit = snapshot_capacity(self._import_limit)
            self._imports: dict[ReqId, set[tuple[int, int]]] = {}
            self._snapshots: dict[ReqId, TransferId] = {}
            # A preemption releases physical rows but the P/D rendezvous
            # still belongs to the original request until ACK or cancellation.
            self._transfer_owners: dict[tuple[EngineId, str, TransferId], ReqId] = {}
            self._request_transfers: dict[ReqId, tuple[EngineId, str, TransferId]] = {}
            # Reject accidental recent reuse at admission. Correctness across
            # cache eviction or restart requires the proxy's one-shot IDs.
            self._retired_routes: OrderedDict[tuple[EngineId, str, TransferId], None] = OrderedDict()
            self._decode_scheduler = None
            self._drain_for_one_token = False
            self._scheduled_running = False
            self._prefill_scheduled = False
            self._import_headroom: dict[ReqId, int] = {}
            self._draft_history: dict[ReqId, int] = {}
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

    def _limit_imported_drafts(self, output: SchedulerOutput) -> None:
        """Verify only as many drafts as local MTP history can replay."""
        history = self._draft_history
        for rid in output.finished_req_ids:
            history.pop(rid, None)
        for rid in output.preempted_req_ids or ():
            history.pop(rid, None)
        for req in output.scheduled_new_reqs:
            if req.req_id in self._imports:
                # Mooncake transfers KV, not the drafter's previous inputs.
                history[req.req_id] = 0
        if not history:
            return

        drafts = output.scheduled_spec_decode_tokens
        for rid, count in output.num_scheduled_tokens.items():
            if rid not in history:
                continue
            tokens = drafts.get(rid, ())
            real = count - len(tokens)
            # If all K proposals are rejected, multi-module MTP reads K-1
            # cached input rows. The first step has no local proposals.
            available = history[rid]
            keep = min(len(tokens), available + 1) if available else 0
            if keep < len(tokens):
                if keep:
                    # AsyncScheduler can share a placeholder list across requests.
                    drafts[rid] = tokens[:keep]
                else:
                    del drafts[rid]
                output.num_scheduled_tokens[rid] = real + keep
                output.total_num_scheduled_tokens -= len(tokens) - keep
            # The draft cache is rewritten from this step's query only.
            # A later short batch can reduce the valid history again.
            history[rid] = real + max(0, keep - 1)

    def _retain_step5_replay_window(self, scheduler) -> None:
        """Retain the earliest attended page through prompt handoff."""
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        managers = scheduler.kv_cache_manager.coordinator.single_type_managers
        for index, manager in enumerate(managers):
            if not isinstance(manager, SlidingWindowManager):
                continue
            spec = manager.kv_cache_spec
            page = manager.block_size
            # Core prunes at N but restarts D at N-1. Keep the draft
            # re-prefill margin as well. P does not know D's draft depth,
            # so preserve one boundary page even without a local drafter.
            extra = spec.extra_retained_tokens + 1
            if self.is_kv_producer:
                extra = max(extra, page)
            manager.extra_retained_tokens = extra
            if manager._max_admission_blocks_per_request is not None:
                retained = replace(spec, extra_retained_tokens=extra)
                manager._max_admission_blocks_per_request = (
                    retained.max_admission_blocks_per_request(
                        max_in_flight_tokens=self.vllm_config.max_in_flight_tokens,
                        max_model_len=scheduler.max_model_len,
                    )
                )
            # The retained interval can start at the last slot of a page.
            width = manager.sliding_window - 1 + extra
            self.blocks_per_sw[index] = cdiv(width + page - 1, page)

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

    def _claim_step5_transfer(self, request: "Request") -> bool:
        """Return False if another request owns this producer's transfer ID."""
        params = request.kv_transfer_params
        if not params:
            return True
        pull = bool(params.get("do_remote_prefill"))
        send = bool(params.get("do_remote_decode"))
        if not (pull or send):
            return True
        transfer_id = _step5_wire_id(params)
        engine = params.get("remote_engine_id") if pull else ""
        addr = params.get("remote_bootstrap_addr") if pull else ""
        if pull and isinstance(addr, str) and addr.strip():
            try:
                # The same params flow into PullReqMeta, endpoint batching,
                # the topology cache and the HTTP request itself.
                addr = _canonical_bootstrap_addr(addr)
                params["remote_bootstrap_addr"] = addr
            except (httpx.InvalidURL, ValueError):
                addr = None
        route = (transfer_id, engine, addr) if pull else (transfer_id,)
        if (
            pull != self.is_kv_consumer
            or send != self.is_kv_producer
            or not all(isinstance(value, str) and value.strip() for value in route)
        ):
            # Core enters WAITING_FOR_REMOTE_KVS after an async match. If
            # there is no route, use local computation from the start and
            # never enqueue an unroutable cleanup on a pre-allocation abort.
            logger.warning("Ignoring invalid Step5 KV route for %s", request.request_id)
            params["do_remote_prefill"] = params["do_remote_decode"] = False
            return True
        # Two independent producers can advertise the same engine ID.
        # Scope cancellation and admission to the same route as the worker.
        key = (engine, addr, transfer_id)
        if key in self._retired_routes:
            logger.warning(
                "Step5 KV transfer already retired for %s. Use a fresh transfer_id "
                "or shared transfer_attempt_id on retry.", request.request_id,
            )
            params["do_remote_prefill"] = params["do_remote_decode"] = False
            return True
        if self._transfer_owners.setdefault(key, request.request_id) != request.request_id:
            return False
        self._request_transfers[request.request_id] = key
        return True

    def _forget_step5_transfer(self, req_id: ReqId) -> None:
        key = self._request_transfers.pop(req_id, None)
        if key is not None and self._transfer_owners.get(key) == req_id:
            del self._transfer_owners[key]
            self._retired_routes[key] = None
            if len(self._retired_routes) > 4096:
                self._retired_routes.popitem(last=False)
        if req_id not in self._imports:
            self._import_headroom.pop(req_id, None)

    def _track_step5_running_batch(self, manager) -> None:
        """Observe successful allocations only on the affected D instance."""
        from functools import wraps

        allocate = manager.allocate_slots

        @wraps(allocate)
        def allocate_slots(request, *args, **kwargs):
            blocks = allocate(request, *args, **kwargs)
            # Core records the same two flags before considering waiters.
            # A newly admitted waiter is still WAITING/PREEMPTED here, even
            # though Core appends it to running before the next admission.
            if blocks is not None and request.status == RequestStatus.RUNNING:
                self._scheduled_running = True
                self._prefill_scheduled |= request.is_prefill_chunk
            return blocks

        manager.allocate_slots = allocate_slots

    def _step5_match_with_capacity(
        self, request: "Request", remote_tokens: int
    ) -> tuple[int | None, bool]:
        """Skip a new waiter if allocating it would strand an imported prompt."""
        scheduler = self._decode_scheduler
        match = (remote_tokens, remote_tokens > 0)
        if scheduler is None or request.request_id in self._imports:
            return match
        if scheduler.running and self._drain_for_one_token:
            return None, False
        # Core also pads a *local* one-token prompt when mixing it with
        # running decodes. A shorter prefill threshold would then truncate
        # the padded step. Retry without allocating KV or notifying P yet.
        if (
            self._scheduled_running
            and not self._prefill_scheduled
            and request.num_tokens == 1
            and 1 + scheduler.num_spec_tokens + scheduler.num_sampled_tokens_per_step
            <= scheduler.max_model_len
        ):
            # Returning None skips this waiter, so without pausing later
            # admissions a steady stream can keep running nonempty forever.
            self._drain_for_one_token = True
            return None, False
        if not remote_tokens and not self._imports:
            return match

        # Step5 P/D disables prefix caching. Ask Core's own coordinator for
        # the actual hybrid allocation, including pages skipped by SWA.
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        length = min(remote_tokens or request.num_tokens, scheduler.max_model_len)

        def pages(main_tokens, lookahead=0, *, admission_cap=False):
            return manager.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=min(main_tokens + lookahead, scheduler.max_model_len),
                new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=remote_tokens,
                num_local_computed_tokens=0,
                num_tokens_main_model=main_tokens,
                apply_admission_cap=admission_cap,
            )

        extra = 0
        if remote_tokens:
            needed = pages(length)
            # Async pulls omit lookahead. Core may pad the recomputed last
            # token to a full speculative step immediately after receipt.
            drafts = scheduler.num_spec_tokens
            if (
                scheduler.dynamic_sd_lookup is not None
                or scheduler.num_sampled_tokens_per_step == 0
                or length + drafts + scheduler.num_sampled_tokens_per_step
                > scheduler.max_model_len
            ):
                drafts = 0
            # Before the MTP history hook can trim proposals, Core schedules
            # the last imported token plus all static drafts as one unit.
            if drafts and _step5_request_token_budget(scheduler) < 1 + drafts:
                return (None, False) if self._imports else (0, False)
            if drafts or scheduler.num_lookahead_tokens:
                extra = max(0, pages(length + drafts, scheduler.num_lookahead_tokens) - needed)
            if needed + extra > pool.num_gpu_blocks - 1:
                # No amount of waiting will make this remote handoff fit.
                # Let Core schedule local prefill and notify P to release KV.
                return (None, False) if self._imports else (0, False)
        else:
            # An import holds pages until it runs. A higher-priority local
            # retry that only fits its first chunk can repeatedly preempt
            # itself before that import runs. Include final-chunk lookahead
            # even when Core's optional full-sequence reservation is off.
            chunk = min(length, _step5_request_token_budget(scheduler))
            needed = max(
                pages(chunk, scheduler.num_lookahead_tokens),
                pages(length, scheduler.num_lookahead_tokens, admission_cap=True),
            )

        # One ready import must be able to advance, regardless of queue
        # priority. Returning None skips this waiter instead of breaking the
        # entire waiting loop on an unsuccessful allocate_slots call.
        reserve = max((self._import_headroom.get(rid, 0) for rid in self._imports), default=0)
        free = pool.get_num_free_blocks()
        if scheduler.running:
            free -= manager.watermark_blocks
        if remote_tokens:
            free -= scheduler._inflight_prefill_reserved_blocks()
        if needed + max(reserve, extra) > free:
            return None, False
        if remote_tokens:
            self._import_headroom[request.request_id] = extra
        return match

    def on_new_request(self, request: "Request") -> None:
        if self._needs_step5_aux:
            self._claim_step5_transfer(request)
        # Truncate before the scheduler's local prefix-cache lookup: a later
        # truncation would leave a full-length cache hit against the shorter
        # prompt and nothing left to schedule.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode") and self._has_mamba:
            self._truncate_mamba_request_for_prefill(request)
        if not self._needs_step5_aux and params and params.get("do_remote_prefill"):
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
        # Step5 owns its route by engine, canonical bootstrap and wire attempt.
        if self._needs_step5_aux:
            return False
        now = time.monotonic()
        while self._dispatched_pulls and next(iter(self._dispatched_pulls.values())) <= now:
            self._dispatched_pulls.popitem(last=False)
        return (params.get("remote_engine_id"), params.get("transfer_id")) in self._dispatched_pulls

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the external KV
              cache, or None to retry after DSA capacity becomes available.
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

        if self._needs_step5_aux and not self._claim_step5_transfer(request):
            return None, False

        check_capacity = (
            self._needs_step5_aux and self.is_kv_consumer and not num_computed_tokens
        )
        if params and params.get("do_remote_prefill"):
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
                if (
                    self._needs_step5_aux
                    and len(self._imports) >= self._import_limit
                    and request.request_id not in self._imports
                ):
                    return None, False
                if check_capacity:
                    return self._step5_match_with_capacity(request, count)
                return count, True

        if check_capacity:
            return self._step5_match_with_capacity(request, 0)
        if (
            self._needs_step5_aux
            and params
            and params.get("do_remote_decode")
            and params.get("transfer_id")
            and len(self._snapshots) >= self._snapshot_limit
            and request.request_id not in self._snapshots
        ):
            return None, False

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

        if self._needs_step5_aux:
            if not self._claim_step5_transfer(request):
                return
            params["_hcu_dsa_prompt_tokens"] = int(request.num_prompt_tokens)
            if params.get("do_remote_decode"):
                params["_hcu_dsa_source_blocks"] = [
                    list(group) for group in blocks.get_unhashed_block_ids_all_groups()
                ]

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
                if self._needs_step5_aux and any(local_block_ids):
                    self._imports.setdefault(request.request_id, set())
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
                if self._needs_step5_aux:
                    self._snapshots[request.request_id] = self._request_transfers[request.request_id][2]
                self._reqs_need_send[request.request_id] = (request, [])

    def update_connector_output(self, output: KVConnectorOutput) -> None:
        if not self._needs_step5_aux:
            return
        # Both acknowledgement and safe timeout release the sender's snapshot.
        for req_id in output.finished_sending or ():
            self._snapshots.pop(req_id, None)
            self._forget_step5_transfer(req_id)
        for req_id in output.finished_recving or ():
            self._forget_step5_transfer(req_id)
        meta = output.kv_connector_worker_meta
        if not isinstance(meta, Step5ImportReleases):
            return
        # finished_recving only means DMA completed. A ready request may
        # still wait many steps before its first decode consumes the tail.
        expected = (
            output.expected_finished_count
            or self.vllm_config.parallel_config.world_size
        )
        for req_id, ranks in meta.ranks.items():
            released = self._imports.get(req_id)
            if released is not None:
                released.update(ranks)
                if len(released) == expected:
                    del self._imports[req_id]
                    self._import_headroom.pop(req_id, None)

    def _wire_params(self, request: "Request") -> dict[str, Any]:
        # Use exactly the identity claimed at admission, also for pre-allocation
        # cancellation and DSA snapshots. Preserve the caller's business ID.
        params = request.kv_transfer_params
        assert params is not None
        if self._needs_step5_aux:
            wire_id = self._request_transfers[request.request_id][2]
            if wire_id != params["transfer_id"]:
                return dict(params, transfer_id=wire_id)
        return params

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()
        if self._needs_step5_aux:
            # This ends the admission pass. A cancelled waiter must never
            # hold the next step, even if another decode is still running.
            self._drain_for_one_token = False
            self._scheduled_running = False
            self._prefill_scheduled = False
            preempted = getattr(scheduler_output, "preempted_req_ids", None) or set()
            if self._imports:
                retired = scheduler_output.finished_req_ids | preempted
                meta.dsa_finished = self._imports.keys() & retired
                # Preemption alone does not authorize a failed KV receipt.
                meta.cancelled_pulls = meta.dsa_finished & scheduler_output.finished_req_ids
            for req_id in preempted:
                transfer_id = self._snapshots.get(req_id)
                if transfer_id is None:
                    continue
                meta.dsa_preempted.add(transfer_id)
                # A cache reset may preempt and reschedule the same request
                # in one step. Publish its new binding after retiring the old.
                if req_id not in scheduler_output.num_scheduled_tokens:
                    del self._snapshots[req_id]
                    self._reqs_need_send.pop(req_id, None)

        # Loop through scheduled reqs and convert to PullReqMeta.
        if not self.is_kv_producer:
            for req_id, (req, block_ids) in self._reqs_need_recv.items():
                assert req.kv_transfer_params is not None
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=self._wire_params(req),
                    prefill_tokens=self._get_remote_prefill_token_count(req.num_prompt_tokens),
                )
                if self._needs_step5_aux and not any(block_ids):
                    self._forget_step5_transfer(req_id)
                if not self._needs_step5_aux:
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
                    kv_transfer_params=self._wire_params(req),
                    load_remote_cache=False,
                    prefill_tokens=req.num_computed_tokens if self._has_mamba else 0,
                )
            self._reqs_need_send.clear()
            meta.reqs_not_processed = self._reqs_not_processed
            self._reqs_not_processed = set()
            if self._needs_step5_aux:
                # Do not let a retry share a metadata batch with its
                # predecessor's cancellation.
                for tid in meta.reqs_not_processed:
                    owner = self._transfer_owners.get(("", "", tid))
                    if owner is not None:
                        self._forget_step5_transfer(owner)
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

        if self._needs_step5_aux and not self._claim_step5_transfer(request):
            # Cancelling a queued duplicate must not cancel the actual owner.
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
        wire_id = self._wire_params(request)["transfer_id"]

        if request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            # Also include the case of a P/D Prefill request with immediate
            # block free (eg abort). Stop tracking this request.
            self._reqs_not_processed.add(wire_id)
            self._aborted_req_ids.add(request.request_id)
            if self._needs_step5_aux:
                self._snapshots.pop(request.request_id, None)
                self._reqs_need_send.pop(request.request_id, None)
            return False, None

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = any(len(group) > 0 for group in block_ids)

        if delay_free_blocks:
            self._reqs_need_send[request.request_id] = (
                request,
                self.get_sw_clipped_blocks(block_ids),
            )
        elif self._needs_step5_aux:
            self._snapshots.pop(request.request_id, None)
            self._reqs_need_send.pop(request.request_id, None)
            self._reqs_not_processed.add(wire_id)
            self._aborted_req_ids.add(request.request_id)

        return delay_free_blocks, None


def _attention_transfer_page_views(
    cache: torch.Tensor, *, allow_explicit_kv: bool = False,
) -> list[torch.Tensor]:
    """Return head-contiguous, zero-copy KV transfer views.

    Modern packed backends may provide [B,H,N,C], while HCU FlashAttention
    retains logical [B,2,N,H,D] over physical [B,2,H,N,D] storage. Split the
    latter's explicit K/V axis before applying heterogeneous-TP head offsets.
    Never flatten or copy a non-contiguous view: RDMA must address the storage
    consumed by attention, including its original per-block padding.
    """
    if not isinstance(cache, torch.Tensor):
        raise ValueError("Mooncake requires a KV page tensor")
    if cache.ndim == 4:
        views = [cache]
    elif allow_explicit_kv and cache.ndim == 5 and cache.shape[1] == 2:
        views = [cache.select(1, index).transpose(1, 2) for index in (0, 1)]
    else:
        raise ValueError(
            "HCU Mooncake requires [B,H,N,C] or [B,2,N,H,D] KV cache views; "
            f"got shape={tuple(cache.shape)}, stride={cache.stride()}"
        )
    for view in views:
        if view.shape[0] <= 0:
            raise ValueError("Mooncake KV cache must contain at least one block")
        if not view[0].is_contiguous():
            raise ValueError(
                "HCU Mooncake requires canonical contiguous, head-contiguous "
                "[H,N,C] page contents; "
                f"got shape={tuple(cache.shape)}, stride={cache.stride()}. "
                "Use KV cache layout LBHNC, or BLHNC when Qwen4Exp QSA is enabled."
            )
    return views


class MooncakeConnectorWorker:
    """Implementation of Worker side methods"""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self._shutdown_lock = threading.RLock()
        self._closing = False
        self._sender_local = threading.local()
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
        self._step5_pd = is_step5_pd_config(vllm_config)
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
        # Keep at most two ready writes per executor thread in flight.
        # Requests still waiting for prefill do not consume this budget.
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

        # Cache the entire topology by its source. A late query for another
        # endpoint must not replace the TP/PCP layout of a live transfer.
        self._remote_agents: dict[tuple[EngineId, str], HCUEngineEntry] = {}
        self._pending_bootstrap_queries: dict[tuple[EngineId, str, bool], asyncio.Task] = {}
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
        # All sources on this sender share the destination worker's page pool.
        self._active_destinations: dict[_Destination, set[int]] = {}
        # Per RPC: a producer event can still be pending when a later RPC
        # for the same D worker arrives with a different, ready source.
        self._waiting_destinations: dict[
            _Destination, dict[asyncio.Task, tuple[MooncakeXferMetadata, set[int]]]
        ] = {}
        self._retired_transfers = _RetiredTransfers()
        self._early_releases = _EarlyReleases()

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
                self.bootstrap_server = HCUMooncakeBootstrapServer(
                    "0.0.0.0", port, tp_size=self.tp_size, pp_size=self.pp_size
                )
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
        self._retired_pulls: dict[ReqId, PullReqMeta] = {}
        self._kv_send_error: str | None = None

        self.xfer_stats = MooncakeKVConnectorStats()

        self.attn_backends = get_current_attn_backends(vllm_config)
        self.kv_cache_layout = get_kv_cache_layout()
        logger.debug(
            "Detected attention backends %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.debug("Detected kv cache layout %s", self.kv_cache_layout)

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
        # Threading and asyncio may already have been cleared by Python.
        # Normal teardown goes through MooncakeConnector.shutdown().
        if getattr(self, "_closing", True) or sys is None or sys.is_finalizing():
            return
        self.shutdown()

    def shutdown(self):
        """Close private I/O loops and their sockets before terminating ZMQ."""
        threads = (
            (getattr(self, "_sender_listener_t", None), getattr(self, "sender_loop", None)),
            (getattr(self, "_mooncake_receiver_t", None), getattr(self, "receiver_loop", None)),
        )
        if (
            any(thread is threading.current_thread() for thread, _ in threads)
            or getattr(self._sender_local, "active", False)
        ):
            # A listener or executor callback must never wait for its own join.
            if not self._closing:
                threading.Thread(target=self.shutdown, daemon=True).start()
            return
        with self._shutdown_lock:
            if self._closing:
                return
            self._closing = True
            # Cancelling a Python task cannot interrupt a synchronous DMA.
            # Keep the sender loop available for its unpin callbacks until
            # all executor writes have returned, even during partial startup.
            if hasattr(self, "_sender_executor"):
                self._sender_executor.shutdown(wait=True)
            for thread, loop in threads:
                if thread is None or loop is None or loop.is_closed():
                    continue
                if thread.is_alive():
                    loop.call_soon_threadsafe(loop.stop)
                elif not loop.is_running():
                    loop.close()
            for thread, _ in threads:
                if thread is not None and thread.is_alive():
                    thread.join()
            if hasattr(self, "async_zmq_ctx"):
                self.async_zmq_ctx.term()
            if hasattr(self, "bootstrap_server"):
                self.bootstrap_server.shutdown()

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
        dispatcher = None
        try:
            self.side_channel_port = sock.bind_to_random_port(f"tcp://{self.hostname}")
            logger.debug(
                "Mooncake sender starting listening on path: tcp://%s:%d",
                self.hostname,
                self.side_channel_port,
            )

            await self.register_worker_with_bootstrap()

            self._sender_write_slots = asyncio.BoundedSemaphore(self.num_sender_tasks)
            dispatcher = asyncio.create_task(self._sender_worker(sock))

            ready_event.set()
            while True:
                identity, metadata_bytes = await sock.recv_multipart()
                await self.sender_worker_queue.put((identity, metadata_bytes))
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake sender thread.")
        except Exception as exc:
            self._kv_send_error = f"Mooncake sender listener failed: {exc}"
            logger.exception("Mooncake sender listener failed")
            raise
        finally:
            try:
                if dispatcher is not None:
                    dispatcher.cancel()
                    await asyncio.gather(dispatcher, return_exceptions=True)
                    # The listener is no longer accepting messages. Account
                    # for any queued items the dispatcher never picked up.
                    while not self.sender_worker_queue.empty():
                        self.sender_worker_queue.get_nowait()
                        self.sender_worker_queue.task_done()
            finally:
                sock.close(linger=0)

    async def _sender_worker(self, sock: zmq.asyncio.Socket):
        # A batch can wait for multiple producer events, including after a
        # CONTINUE reply. Let later, already-ready requests pass such batches.
        pending: set[asyncio.Task] = set()

        async def serve(identity, metadata_bytes):
            try:
                metadata = self._xfer_meta_decoder.decode(metadata_bytes)
                await self.send_kv_to_decode(identity, sock, metadata)
            except Exception as exc:
                logger.error("Error processing Mooncake xfer request: %s", exc)
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR, err_msg=str(exc)
                )
                await sock.send_multipart((identity, self._encoder.encode(response)))

        def completed(task):
            # A task cancelled before its first instruction never enters
            # serve(), so queue accounting belongs in the completion callback.
            pending.discard(task)
            self.sender_worker_queue.task_done()
            if not task.cancelled() and (error := task.exception()) is not None:
                logger.error("Failed to send Mooncake error response: %s", error)

        try:
            while True:
                identity, metadata_bytes = await self.sender_worker_queue.get()
                task = asyncio.create_task(serve(identity, metadata_bytes))
                pending.add(task)
                task.add_done_callback(completed)
                if not self.sender_worker_queue.empty():
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            return
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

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
        if (
            has_transfer_blocks and getattr(self, "_step5_pd", False)
            and self.pp_size == 1 and self.pcp_size == 1
        ):
            # A full-stage producer must cover every consumer region. The
            # PP alignment below intentionally drops consumer-only layers.
            if not local_regions or len(local_regions) != len(remote_regions):
                await reject_metadata("Step5 P/D KV region counts differ or are empty")
                return
            auxiliary = getattr(self, "_step5_aux", None)
            indexers = auxiliary.indexers if auxiliary is not None else {}
            for rid, (_, destinations) in meta.req_blocks.items():
                if any(destinations) and indexers.keys() != meta.dsa_aux.get(rid, {}).keys():
                    await reject_metadata("Step5 P/D DSA layer sets differ")
                    return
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
        pending_reqs: dict[TransferId, tuple[SendBlockMeta, list[ReqId]]] = {}
        # Never count the same consumer twice. A live request takes priority
        # over duplicate cleanup notices, regardless of their order on wire.
        transfer_ids = set()
        retired: list[ReqId] = []
        step5 = getattr(self, "_step5_pd", False)
        rank = meta.remote_tp_rank
        cleanups: dict[TransferId, set[ReqId]] = defaultdict(set)
        for rid, (transfer_id, destinations) in meta.req_blocks.items():
            if any(destinations):
                completed = self._retired_transfers.completed(transfer_id, rid)
                entry = self.reqs_need_send.get(transfer_id)
                if step5 and (
                    transfer_id in self._retired_transfers
                    or completed
                    or (entry is not None and rid in entry.timed_out_consumers)
                ):
                    # A different TP rank may have timed out first. Never
                    # promise no further writes on behalf of a running pull.
                    if entry is not None and (rank in entry.waiters or rank in entry.sending_ranks):
                        await reject_metadata("Mooncake consumer still has an active pull")
                        return
                    retired.append(rid)
                elif completed:
                    await reject_metadata("Mooncake consumer already completed this transfer")
                    return
                if step5 and transfer_id in transfer_ids:
                    await reject_metadata("Duplicate Mooncake transfer ID in one batch")
                    return
                transfer_ids.add(transfer_id)
            else:
                cleanups[transfer_id].add(rid)
        pages, conflicts = _destination_pages(
            meta, self.kv_cache_config.kv_cache_groups if has_transfer_blocks else (), retired
        )
        # Check before waiting, not only when the source is ready: a faster
        # transfer could otherwise finish and drop its hold in the meantime.
        for tid, targets in pages.items():
            for key, blocks in targets.items():
                if not blocks.isdisjoint(self._active_destinations.get(key, ())):
                    conflicts.add(tid)
                    break
                # Identical pulls can share a readiness event. Cancelling
                # one must leave the other waiting, with its pages reserved.
                waiting = self._waiting_destinations.get(key, {})
                if any(not blocks.isdisjoint(other_blocks) and meta != other_meta
                       for other_meta, other_blocks in waiting.values()):
                    conflicts.add(tid)
                    break
        invalid = []
        for d_req_id, (transfer_id, destinations) in meta.req_blocks.items():
            if d_req_id in retired:
                continue
            if transfer_id in conflicts and any(destinations):
                invalid.append(d_req_id)
                continue
            if not any(destinations):
                if (
                    transfer_id in transfer_ids
                    or self._retired_transfers.completed(transfer_id, d_req_id)
                    or transfer_id in self._retired_transfers
                ):
                    continue
                transfer_ids.add(transfer_id)
                entry = self.reqs_need_send.get(transfer_id)
                if step5 and entry is not None and d_req_id in entry.timed_out_consumers:
                    continue
                if entry is None or not entry.ready.is_set():
                    self._early_releases.remember(
                        transfer_id, meta.remote_tp_size, rank, cleanups[transfer_id]
                    )
                    continue
                if rank in entry.waiters:
                    # Publication woke an earlier waiter which still owns
                    # this rank until its send plan has been constructed.
                    continue
            if transfer_id not in self.reqs_need_send:
                # This req is not enqueued in P side yet, create it here.
                self.reqs_need_send[transfer_id] = SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
            send_meta = self.reqs_need_send[transfer_id]
            if send_meta.remote_tp_size is None:
                # A live waiter takes priority over an early release notification.
                send_meta.remote_tp_size = meta.remote_tp_size
            # A waiter can outlive the producer that it first addressed.
            # Remember its identity even if cancellation prevents the DMA.
            send_meta.consumers.add(d_req_id)
            if transfer_id not in pending_reqs:
                pending_reqs[transfer_id] = (send_meta, [])
                send_meta.waiters[rank] = send_meta.waiters.get(rank, 0) + 1
            pending_reqs[transfer_id][1].append(d_req_id)

        # A skipped cleanup must never count as progress but its ID must
        # still be recognized if it is replayed after the transfer is reused.
        for tid, ids in cleanups.items():
            entry = self.reqs_need_send.get(tid)
            if tid in self._retired_transfers:
                # There can already be a real waiter for the next producer.
                # Its placeholder does not own late releases for the old one.
                for rid in ids:
                    if entry is None or rid not in entry.consumers:
                        self._retired_transfers.remember_consumer(tid, rid)
            elif entry is not None:
                entry.consumers.update(ids)

        # KDA requires a complete set of IDs, including release-only siblings.
        # Other mixed batches acknowledge only the live pull for each source.
        skipped = []
        if not pending_reqs or hetero_kda:
            skipped = [rid for tid, ids in cleanups.items() for rid in ids
                       if tid not in pending_reqs or rid not in pending_reqs[tid][1]]

        async def reply(response: MooncakeXferResponse) -> None:
            if invalid:
                response.err_reqs = [*(response.err_reqs or ()), *invalid]
                response.err_msg = response.err_msg or "Overlapping Mooncake destination pages"
                invalid.clear()
            if skipped:
                response.ok_reqs = [*(response.ok_reqs or ()), *skipped]
                skipped.clear()
            # Send retired IDs exactly once, alongside the next ready batch.
            if retired:
                response.err_reqs = [*(response.err_reqs or ()), *retired]
                response.retired_reqs = retired.copy()
                response.err_msg = response.err_msg or "Step5 KV transfer attempt already retired"
                retired.clear()
            # A replayed cleanup can be the only ready event while another
            # source is pending. Such a CONTINUE carries no progress and is
            # invalid on the receiver. Wait for real IDs or the final reply.
            if (response.status == MooncakeXferResponseStatus.CONTINUE
                    and not response.ok_reqs and not response.err_reqs):
                return
            await sock.send_multipart((identity, self._encoder.encode(response)))

        if not pending_reqs:
            await reply(MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH))
            return

        # All children of one source share a readiness event and one DMA hold.
        waits = {asyncio.create_task(entry.ready.wait()): tid
                 for tid, (entry, _) in pending_reqs.items()}

        def drop_wait(task):
            tid = waits.pop(task)
            targets = pages.pop(tid, {})
            for key in targets:
                waiting = self._waiting_destinations[key]
                del waiting[task]
                if not waiting:
                    del self._waiting_destinations[key]
            return tid, targets

        timeout_response = None
        try:
            for task, tid in waits.items():
                for key, blocks in pages.get(tid, {}).items():
                    self._waiting_destinations.setdefault(key, {})[task] = (meta, blocks)
            while waits:
                done, _ = await asyncio.wait(
                    waits, timeout=envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    failed = []
                    for tid, (entry, ids) in pending_reqs.items():
                        for rid in ids:
                            if not any(meta.req_blocks[rid][1]):
                                continue
                            if not step5:
                                if not entry.p_req_id and not hetero_kda:
                                    self._retired_transfers.remember_consumer(tid, rid)
                            elif (
                                not entry.ready.is_set()
                                and entry.waiters.get(rank) == 1
                                and rank not in entry.sending_ranks
                                and rank not in entry.sent_ranks
                                and (entry.p_req_id or self._retired_transfers.fence_unclaimed(tid, rid))
                            ):
                                entry.timed_out_consumers.add(rid)
                                self._retired_transfers.remember_consumer(tid, rid)
                                retired.append(rid)
                                continue
                            failed.append(rid)
                    timeout_response = MooncakeXferResponse(
                        status=MooncakeXferResponseStatus.FINISH, err_reqs=failed or None,
                        err_msg="Timeout waiting for P side ready.",
                    )
                    break

                ready_reqs = []
                rejected = []
                claimed = []
                for task in done:
                    task.result()
                    tid, targets = drop_wait(task)
                    entry, ids = pending_reqs.pop(tid)
                    entry.drop_waiter(rank)
                    live = any(meta.req_blocks[ids[0]][1])
                    if self.reqs_need_send.get(tid) is not entry:
                        if live and step5:
                            retired.extend(ids)
                        elif live or hetero_kda:
                            rejected.extend(ids)
                        continue
                    # No await between removing the wait and acquiring the
                    # executor hold. A matching retry may already be writing.
                    occupied = any(
                        not blocks.isdisjoint(self._active_destinations.get(key, ()))
                        for key, blocks in targets.items()
                    )
                    if (rank in entry.sent_ranks
                            or entry.remote_tp_size not in (None, meta.remote_tp_size)
                            or ((step5 or not live) and rank in entry.sending_ranks)
                            or entry.has_active_child(rank, ids) or occupied):
                        if live or not step5:
                            rejected.extend(ids)
                        continue
                    claimed.extend(targets.items())
                    ready_reqs.extend((rid, entry) for rid in ids)

                status = (MooncakeXferResponseStatus.CONTINUE if waits
                          else MooncakeXferResponseStatus.FINISH)
                response = await self._send_ready_batch(
                    ready_reqs, meta, local_regions, remote_regions, remote_tp_ranks, status,
                    claimed=claimed,
                )
                if rejected:
                    response.err_reqs = [*(response.err_reqs or ()), *rejected]
                    response.err_msg = response.err_msg or "Expired, duplicate or incompatible Mooncake pull"
                await reply(response)
        finally:
            cancelled = list(waits)
            for task in cancelled:
                task.cancel()
                drop_wait(task)
            for entry, _ in pending_reqs.values():
                entry.drop_waiter(rank)
                if (not entry.p_req_id and not entry.waiters
                        and self.reqs_need_send.get(entry.transfer_id) is entry):
                    del self.reqs_need_send[entry.transfer_id]
            if cancelled:
                await asyncio.gather(*cancelled, return_exceptions=True)

        # A blocked socket must not keep orphan events or wait tasks alive.
        if timeout_response is not None:
            await reply(timeout_response)

    async def _send_ready_batch(
        self,
        ready_reqs: list[tuple[ReqId, SendBlockMeta]],
        meta: MooncakeXferMetadata,
        local_regions: list[TransferRegion],
        remote_regions: list[TransferRegion],
        remote_tp_ranks: list[int],
        response_status: MooncakeXferResponseStatus,
        *,
        claimed: list[tuple[_Destination, set[int]]] | None = None,
    ) -> MooncakeXferResponse:
        rank = meta.remote_tp_rank
        expected_ranks = set(remote_tp_ranks)
        children = defaultdict(list)
        for rid, entry in ready_reqs:
            children[entry.transfer_id].append(rid)
        holds = []
        for tid, ids in children.items():
            entry = self.reqs_need_send[tid]
            entry.remote_tp_size = meta.remote_tp_size
            entry.need_send = len(expected_ranks)
            key = (rank, tuple(ids))
            entry.active_pulls[key] = meta
            holds.append((entry, key))

        auxiliary = getattr(self, "_step5_aux", None)
        pinned = []
        slots = getattr(self, "_sender_write_slots", None)
        acquired = False

        def unpin(_future=None):
            for destination, blocks in claimed or ():
                active = self._active_destinations[destination]
                active.difference_update(blocks)
                if not active:
                    del self._active_destinations[destination]
            for source in pinned:
                auxiliary.unpin_source(source)
            if _future is not None and not _future.cancelled():
                _future.exception()
            for entry, key in holds:
                del entry.active_pulls[key]
                self._finish_send_if_complete(entry, expected_ranks)
            if acquired:
                slots.release()

        writing = None
        # No await since the overlap check. Keep the pages reserved even
        # if the asyncio sender is cancelled before the executor returns.
        for destination, blocks in claimed or ():
            self._active_destinations.setdefault(destination, set()).update(blocks)
        try:
            if auxiliary is not None:
                for rid, entry in ready_reqs:
                    if not any(meta.req_blocks[rid][1]):
                        continue
                    source = auxiliary.pin_source(entry.transfer_id)
                    pinned.append(source)
                    if (
                        entry.snapshot_generation is not None
                        and entry.snapshot_generation is not source
                    ):
                        raise RuntimeError("Step5 snapshot changed between consumer ranks")
                    entry.snapshot_generation = source
            if slots is not None and any(
                any(meta.req_blocks[rid][1]) for rid, _ in ready_reqs
            ):
                # Claim rank and snapshot ownership before yielding. Release
                # the permit with the actual write, even on task cancellation.
                await slots.acquire()
                acquired = True
            (
                src_ptrs,
                dst_ptrs,
                lengths,
                err_reqs,
                err_msg,
            ) = await self._build_transfer_params(
                ready_reqs,
                meta,
                local_regions,
                remote_regions,
            )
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
                writing = self.sender_loop.run_in_executor(
                    self._sender_executor,
                    self._send_blocks,
                    remote_session,
                    src_ptrs,
                    dst_ptrs,
                    lengths,
                )

                ret_value = await asyncio.shield(writing)
                if ret_value != 0:
                    transfer_err_msg = f"Mooncake transfer engine returned {ret_value}"
                    err_msg = (
                        transfer_err_msg
                        if err_msg is None
                        else f"{err_msg}; {transfer_err_msg}"
                    )
                    err_reqs = list(err_reqs)
                    err_reqs.extend(d_req_id for d_req_id, _ in ok_ready_reqs)
                    ok_ready_reqs = []
            for _, entry in ok_ready_reqs:
                entry.sent_ranks.add(rank)
        finally:
            # Cancelling an asyncio task does not stop the synchronous DMA
            # already running in the executor. Keep its source alive until
            # the executor finishes, including on errors and cancellation.
            if writing is not None and not writing.done():
                writing.add_done_callback(unpin)
            else:
                unpin()

        return MooncakeXferResponse(
            status=response_status,
            ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,
            err_reqs=err_reqs or None,
            err_msg=err_msg,
        )

    def _finish_send_if_complete(self, entry: SendBlockMeta, expected: set[int]) -> None:
        tid = entry.transfer_id
        if entry.sending or entry.sent_ranks != expected or self.reqs_need_send.get(tid) is not entry:
            return
        log_ttft_event("p_send_kv_done", transfer_id=tid, req_id=entry.p_req_id or None)
        del self.reqs_need_send[tid]
        self._retired_transfers.add(tid, entry.consumers)
        auxiliary = getattr(self, "_step5_aux", None)
        if auxiliary is not None:
            auxiliary.release(tid, entry.snapshot_generation)
        self.finished_sending_reqs.add(entry.p_req_id)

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
            hetero_kda = (bool(getattr(self, "glm53_kda_layouts", {}))
                          and self.tp_size != agent_meta.remote_tp_size)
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
                if (
                    getattr(self, "_step5_pd", False)
                    and isinstance(group_specs[group_index].kv_cache_spec, SlidingWindowSpec)
                    and NULL_BLOCK_ID in local_group
                ):
                    # An older producer or incompatible retention policy can
                    # leave a placeholder at the front of the requested suffix.
                    err_msg = "Step5 sliding-window transfer requires a released KV page"
                    has_block_error = True
                    break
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

            auxiliary = getattr(self, "_step5_aux", None)
            if auxiliary is not None:
                try:
                    aux_src, aux_dst, aux_sizes = auxiliary.transfer_parameters(
                        d_req_id, agent_meta,
                        local_block_ids_by_group, remote_block_ids_by_group,
                        generation=send_meta.snapshot_generation,
                    )
                except (ValueError, RuntimeError) as error:
                    err_reqs.append(d_req_id)
                    if err_msg is None:
                        err_msg = str(error)
                    logger.error("Step5 DSA auxiliary transfer rejected: %s", error)
                    continue
                src_ptrs.extend(aux_src)
                dst_ptrs.extend(aux_dst)
                lengths.extend(aux_sizes)
                logger.debug(
                    "Step5 DSA auxiliary descriptors req=%s count=%d bytes=%d",
                    d_req_id, len(aux_sizes), sum(aux_sizes),
                )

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

                if hetero_kda and local_region.layer_name in self.glm53_kda_layouts:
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
        self._sender_local.active = True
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
            transfer_views = _attention_transfer_page_views(
                cache, allow_explicit_kv=getattr(self, "_step5_pd", False),
            )
            self._log_debug_cache_registration(layer_name, cache)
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
            # Keep the actual block stride and backing allocation. For the
            # five-dimensional FlashAttention cache, K and V are separate,
            # head-contiguous regions sharing the same padded block stride.
            if len(transfer_views) == 2:
                if not isinstance(layer_spec, AttentionSpec) or isinstance(
                    layer_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
                ):
                    raise ValueError("Explicit K/V cache requires a non-MLA attention spec")
                if kv_block_len % 2:
                    raise ValueError("Explicit K/V payload must divide into two equal regions")
            region_payload = kv_block_len // len(transfer_views)
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            storage_len = storage.nbytes()
            for view in transfer_views:
                base_addr = view.data_ptr()
                view_stride = view.stride(0) * view.element_size()
                if view_stride != block_len:
                    raise ValueError("KV transfer view changed its physical block stride")
                if region_payload <= 0 or region_payload > block_len:
                    raise ValueError(
                        "Mooncake KV payload exceeds its physical block stride: "
                        f"layer={layer_name}, stride={block_len}, payload={region_payload}"
                    )
                if len(transfer_views) == 2 and (
                    region_payload != view[0].numel() * view.element_size()
                ):
                    raise ValueError("Explicit K/V page contents do not match their spec")
                view_offset = base_addr - storage_addr
                view_end = view_offset + (view.shape[0] - 1) * block_len + region_payload
                if view_offset < 0 or view_end > storage_len:
                    raise ValueError(
                        "KV cache view exceeds its registered storage: "
                        f"layer={layer_name}, view_offset={view_offset}, "
                        f"view_end={view_end}, storage_length={storage_len}."
                    )
                region_base_addresses.append(base_addr)
                self.block_len_per_layer.append(block_len)
                self.kv_block_len_per_layer.append(region_payload)
                # Existing wire metadata supports repeated layer occurrences;
                # preserve K-then-V order and the original KV-group identity.
                self.registered_layer_names.append(layer_name)
                self.registered_layer_indices.append(layer_index)
                self.registered_group_indices.append(self._layer_group_indices[layer_name])
                self.num_blocks_per_layer.append(view.shape[0])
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
        self._step5_aux = create_step5_aux_manager(self, kv_caches)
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
        listener = asyncio.run_coroutine_threadsafe(
            self._mooncake_sender_listener(ready_event), self.sender_loop
        )
        # A failed bind or bootstrap registration exits before signalling
        # readiness. Wake the model worker and propagate the original error.
        listener.add_done_callback(lambda _: ready_event.set())
        ready_event.wait()
        if listener.done():
            listener.result()
            raise RuntimeError("Mooncake sender stopped during registration")

    async def fetch_finished_recving_reqs(self) -> set[ReqId]:
        if self._kv_load_error is not None:
            # Propagate on the worker thread via get_finished(), rather than
            # raising in an unobserved background asyncio task. HMA recompute
            # is unsupported by v0.28, so never mark invalid KV as ready.
            raise RuntimeError(self._kv_load_error)
        # A retired transfer is never valid KV. Core only uses its terminal
        # notification to free the delayed blocks of an already finished request.
        retired = getattr(self, "_retired_pulls", {})
        for rid, pull in retired.items():
            if not pull.cancelled:
                if pull.bootstrap_error is not None:
                    raise RuntimeError(
                        f"Mooncake KV receive setup failed for {rid}: {pull.bootstrap_error}"
                    )
                raise RuntimeError(f"Mooncake KV receive failed for {rid}: "
                                   "Step5 KV transfer attempt already retired")
        finished_recving_reqs = self.finished_recving_reqs
        for rid, pull in list(retired.items()):
            if pull.pull_tasks_count == 0:
                finished_recving_reqs.add(rid)
                del retired[rid]
        self.finished_recving_reqs = set()
        return finished_recving_reqs

    async def fetch_finished_sending_reqs(self) -> set[ReqId]:
        if self._kv_send_error is not None:
            raise RuntimeError(self._kv_send_error)
        finished_sending_reqs = self.finished_sending_reqs
        self.finished_sending_reqs = set()

        # Handle timeout to avoid stranding blocks on remote.
        self._early_releases.expire()
        now = time.perf_counter()

        expired_transfer_id = []
        for transfer_id, send_meta in self.reqs_need_send.items():
            if (
                send_meta.p_req_id
                and send_meta.expire_time < now
                and not send_meta.sending_ranks
                # A later item in the same batch can become ready while
                # an earlier write is still running. It already has a peer.
                and (not send_meta.waiters or self._glm53_pull())
            ):
                logger.warning(
                    "Request %s timed out after %d seconds without "
                    "being sent. Freeing its blocks on the producer side.",
                    send_meta.p_req_id,
                    envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                )
                self.xfer_stats.record_kv_expired_req()
                auxiliary = getattr(self, "_step5_aux", None)
                if auxiliary is not None:
                    auxiliary.release(transfer_id, send_meta.snapshot_generation)
                finished_sending_reqs.add(send_meta.p_req_id)
                expired_transfer_id.append(transfer_id)

        for transfer_id in expired_transfer_id:
            expired = self.reqs_need_send.pop(transfer_id)
            self._retired_transfers.add(transfer_id, expired.consumers)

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

    def _fail_response(self, worker_addr: str, reason: str) -> None:
        # A malformed frame invalidates the protocol even when CONTINUE has
        # accounted for every ID. Do not filter it as a per-request failure.
        self._kv_load_error = f"Mooncake KV receive failed from {worker_addr}: {reason}"
        self.xfer_stats.record_failed_recv()
        logger.error("%s", self._kv_load_error)

    async def receive_kv_from_single_worker(
        self,
        worker_addr: str,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        if not pull_metas:
            return
        pending = set(pull_metas)
        # Classify the whole route, not just IDs left after a CONTINUE.
        # A mixed KDA pull must still satisfy the full ACK contract.
        cleanup_only = not any(any(p.local_block_ids) for p in pull_metas.values())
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
        # The same TP1 decoder can also receive ordinary TP1 pulls. Only
        # negotiated KDA connections require ACKs for release-only siblings.
        kda = self._glm53_pull(producer_tp)
        tp2 = kda and producer_tp == 2
        tp4 = kda and producer_tp == 4
        indexer_layout = getattr(self, "glm53_indexer_kcache_layout", "") if kda else ""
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
            dsa_aux={
                req_id: pull.dsa_aux for req_id, pull in pull_metas.items()
                if pull.dsa_aux
            },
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
            "Sending kv transfer request for %s on path: %s", pending, worker_addr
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
                while True:
                    ret_msg = await sock.recv()
                    try:
                        response = self._xfer_resp_decoder.decode(ret_msg)
                    except (msgspec.DecodeError, UnicodeDecodeError) as exc:
                        self._fail_response(worker_addr, f"Invalid Mooncake response frame: {exc}")
                        return
                    terminal_error = response.status == MooncakeXferResponseStatus.ERROR
                    failed = response.err_reqs or ()
                    acknowledgements = response.ok_reqs or ()
                    retired = response.retired_reqs or ()
                    if cleanup_only:
                        # Release-only replies never publish KV. Validate every
                        # frame against the same socket's outstanding IDs before
                        # treating a known refusal as a route-local failure.
                        reported = [*acknowledgements, *failed]
                        finished = response.status == MooncakeXferResponseStatus.FINISH
                        if (retired or (terminal_error and acknowledgements)
                                or len(reported) != len(set(reported))
                                or not pending.issuperset(reported)
                                or (kda and finished and len(reported) != len(pending))
                                or (not finished and not terminal_error and not reported)):
                            self._fail_response(
                                worker_addr, "Invalid Mooncake release response: "
                                "Duplicate, unknown, conflicting or missing request IDs",
                            )
                            return
                        if terminal_error or failed:
                            self.xfer_stats.record_failed_recv()
                            logger.warning(
                                "Mooncake release refused for engine %s at %s, requests %s: %s",
                                first.remote_engine_id, worker_addr, failed or pending, response.err_msg,
                            )
                        if terminal_error:
                            return
                        pending.difference_update(reported)
                        # Only successful acknowledgements count toward the
                        # number of producer shards which observed a release.
                        for rid in acknowledgements:
                            pull_metas[rid].pull_tasks_count -= 1
                        if finished:
                            return
                        continue
                    # Validate the original frame before merging failed IDs
                    # into a set or consuming a retirement as a shard ACK.
                    if terminal_error and (acknowledgements or retired):
                        self._fail_response(worker_addr, "Terminal error carries an acknowledgement")
                        return
                    if failed and (len(failed) != len(set(failed))
                                   or not pending.issuperset(failed)
                                   or not set(failed).isdisjoint(acknowledgements)):
                        self._fail_response(worker_addr, "Duplicate, unknown or conflicting error IDs")
                        return
                    if terminal_error:
                        # A terminal error cannot validate any outstanding KV.
                        # Earlier CONTINUE acknowledgements remain valid.
                        response.err_reqs = list(pending)
                        if not self.process_pulling_result(response, pull_metas):
                            self.xfer_stats.record_failed_recv()
                        return
                    if retired and (
                        not getattr(self, "_step5_pd", False)
                        or len(set(retired)) != len(retired)
                        or not set(retired).issubset(failed)
                        or any(not any(pull_metas[rid].local_block_ids) for rid in retired)
                    ):
                        self._fail_response(worker_addr, "Invalid retirement acknowledgement")
                        return
                    if response.status == MooncakeXferResponseStatus.CONTINUE and not (
                        acknowledgements or failed
                    ):
                        self._fail_response(worker_addr, "Empty Mooncake CONTINUE response")
                        return
                    unique = set()
                    for rid in acknowledgements:
                        if rid in pending and rid not in unique:
                            unique.add(rid)
                            continue
                        if (not kda and rid in pull_metas
                                and not any(pull_metas[rid].local_block_ids)):
                            continue
                        self._fail_response(worker_addr, f"Duplicate or unknown acknowledgement for {rid}")
                        return
                    if len(unique) != len(acknowledgements):
                        response.ok_reqs = list(unique)
                    finished = response.status == MooncakeXferResponseStatus.FINISH
                    if finished and pending:
                        # A release-only notification has no destination KV.
                        missing = [
                            rid for rid in pending.difference(unique, failed)
                            if kda or any(pull_metas[rid].local_block_ids)
                        ]
                        if missing:
                            self._fail_response(
                                worker_addr, f"Missing acknowledgement, missing request IDs: {missing}"
                            )
                            return
                    if not self.process_pulling_result(response, pull_metas):
                        self.xfer_stats.record_failed_recv()
                        return
                    pending.difference_update(unique, failed)
                    if finished:
                        break
        except zmq.ContextTerminated:
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")
        except Exception as e:
            self.xfer_stats.record_failed_recv()
            if cleanup_only and isinstance(e, (OSError, asyncio.TimeoutError, zmq.ZMQError)):
                # No destination was advertised. P either processed the release
                # already or will expire the source in fetch_finished_sending_reqs.
                logger.warning(
                    "Mooncake release notification failed for engine %s at %s, requests %s: %r",
                    first.remote_engine_id, worker_addr, pending, e,
                )
                return
            logger.error("MooncakeXferMetadata transfer failed for %s: %s", pending, e)
            self._fail_pull_metas({rid: pull_metas[rid] for rid in pending}, str(e))

    def _glm53_pull(self, producer_tp: int | None = None) -> bool:
        """Check worker capability or the selected producer on a TP1 decoder."""
        tp2 = getattr(self, "glm53_kda_tp2_to_tp1", False)
        tp4 = getattr(self, "glm53_kda_tp4_to_tp1", False)
        if producer_tp is None:
            return tp2 or tp4
        return self.tp_size == 1 and ((producer_tp == 2 and tp2) or (producer_tp == 4 and tp4))

    def process_pulling_result(
        self,
        response: MooncakeXferResponse,
        pull_metas: dict[ReqId, PullReqMeta],
    ) -> bool:
        # Older senders include release-only notifications in err_reqs.
        # Ignore only known empty destinations, never an unknown ID or a
        # transfer with data in any KV group (including block number zero).
        ok_reqs: list[ReqId] = response.ok_reqs or []
        retired = set(getattr(response, "retired_reqs", None) or ())
        err_reqs = [
            rid for rid in response.err_reqs or ()
            if rid not in retired and (
                rid not in pull_metas or any(pull_metas[rid].local_block_ids)
                or self._glm53_pull(pull_metas[rid].producer_tp_size)
            )
        ]

        if err_reqs:
            self._kv_load_error = (
                f"Mooncake KV receive failed for {err_reqs}: {response.err_msg}"
            )
            logger.error("%s", self._kv_load_error)
            return False

        # All TP/PP partners share this pull object. Only a validated reply
        # from each partner may consume its completion slot.
        if retired:
            self.__dict__.setdefault("_retired_pulls", {}).update(
                (rid, pull_metas[rid]) for rid in retired
            )
        for req_id in dict.fromkeys([*ok_reqs, *retired]):
            pull_meta = pull_metas[req_id]
            # No race because we are in async loop.
            pull_meta.pull_tasks_count -= 1
            if pull_meta.pull_tasks_count == 0:
                # Empty destinations only acknowledge producer-block release
                # after an abort before allocation. The scheduler has already
                # retired that request; no decoder KV became ready.
                if not any(pull_meta.local_block_ids):
                    continue
                if req_id in getattr(self, "_retired_pulls", {}):
                    continue
                if self._glm53_pull() and getattr(self, "_glm53_kda_verify_dir", None):
                    self._verify_received_glm53_kda(req_id, pull_meta)
                self.finished_recving_reqs.add(pull_meta.d_req_id)
                log_ttft_event(
                    "d_kv_ready",
                    transfer_id=pull_meta.transfer_id,
                    req_id=pull_meta.d_req_id,
                )

        if ok_reqs:
            logger.debug("pulling kv_caches for %s finished", ok_reqs)
        return True

    def _fail_pull_metas(
        self, pull_metas: dict[ReqId, PullReqMeta], err_msg: str
    ) -> None:
        """Report failed KV loads without poisoning release-only notifications."""
        self.process_pulling_result(
            MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR,
                err_reqs=list(pull_metas),
                err_msg=err_msg,
            ),
            pull_metas,
        )

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str) -> dict:
        base = urlsplit(remote_bootstrap_addr)
        endpoint = base._replace(path=base.path.rstrip("/") + "/query", fragment="")
        async with httpx.AsyncClient() as client:
            response = await client.get(endpoint.geturl())
            response.raise_for_status()
            return response.json()

    def receive_kv(
        self,
        agent: HCUEngineEntry,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        remote_engine_id = agent.engine_id
        remote_pcp_size = agent.pcp_size
        remote_layer_split = agent.enable_dsa_cache_layer_split
        tp_size = len(agent.worker_addr)
        if remote_layer_split:
            tp_size //= remote_pcp_size
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(tp_size)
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
            pp_to_addr = agent.worker_addr[remote_tp_rank]
            if self.pp_size == len(pp_to_addr) and self.pp_rank in pp_to_addr:
                pp_ranks = [self.pp_rank]
            else:
                pp_ranks = sorted(pp_to_addr)
            selected_remote_pp[remote_tp_rank] = pp_ranks
            worker_addrs.extend(pp_to_addr[pp_rank] for pp_rank in pp_ranks)

        count = len(worker_addrs)
        if not count or any(not ranks for ranks in selected_remote_pp.values()):
            self._fail_pull_metas(
                pull_metas, f"Incomplete Mooncake producer topology for {remote_engine_id}"
            )
            return
        if tp_size != self.tp_size and self._glm53_pull():
            # A prefix of the replicated PCP ranks also passes the generic
            # bootstrap stride check. Require one distinct PP1 endpoint per shard.
            if (remote_layer_split or (tp_size, remote_pcp_size) not in ((2, 4), (4, 2))
                    or count != tp_size or len(set(worker_addrs)) != tp_size):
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
            pull_meta.producer_tp_size = tp_size
            pull_meta.pull_tasks_count = count
        cleanup_only = not any(any(p.local_block_ids) for p in pull_metas.values())
        for worker_addr in worker_addrs:
            asyncio.create_task(
                self._run_pull(
                    self.receive_kv_from_single_worker, worker_addr, pull_metas,
                    cleanup_only=cleanup_only,
                )
            )

    async def _resolve_bootstrap(
        self, engine: EngineId, addr: str, live: bool
    ) -> HCUEngineEntry:
        """Wait for the requested DP engine, independently of its peers."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        delay = 0.0
        while True:
            if delay:
                await asyncio.sleep(min(delay, max(0, deadline - loop.time())))
            delay = min(1.0, delay * 2) if delay else 0.05
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(f"Mooncake registration incomplete for {engine} at {addr}")
            try:
                data = await asyncio.wait_for(
                    self._connect_to_prefiller_bootstrap(addr), timeout=remaining
                )
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"Mooncake registration incomplete for {engine} at {addr}"
                ) from exc
            entries = [
                entry for entry in data.values()
                if isinstance(entry, dict) and entry.get("engine_id") == engine
            ]
            # A running bootstrap service can answer before this DP
            # engine's *first* worker has registered. Treat that the same
            # as a partial registration. A populated legacy directory has
            # no registration state, so preserve its missing-engine error.
            if not entries and (
                not data or any(
                    isinstance(item, dict) and "tp_size" in item and "pp_size" in item
                    for item in data.values()
                )
            ):
                continue
            if len(entries) != 1:
                raise ValueError(
                    f"Expected one entry for engine {engine} at {addr}, got {len(entries)}"
                )
            entry = entries[0]
            workers = {
                int(tp): {int(pp): endpoint for pp, endpoint in ranks.items()}
                for tp, ranks in entry["worker_addr"].items()
            }
            agent = HCUEngineEntry(
                engine_id=engine,
                worker_addr=workers,
                pcp_size=int(entry.get("pcp_size", 1)),
                enable_dsa_cache_layer_split=bool(entry.get("enable_dsa_cache_layer_split", False)),
                tp_size=entry.get("tp_size"),
                pp_size=entry.get("pp_size"),
            )
            if agent.registration_complete():
                break

        _validate_bootstrap_worker_topology(
            workers, agent.pcp_size, agent.enable_dsa_cache_layer_split
        )
        # Publish before the shared task completes. Otherwise a new waiter
        # could start another query between task retirement and cache fill.
        if live:
            self._remote_agents[engine, addr] = agent
        return agent

    async def handle_new_engine_id(
        self,
        remote_engine_id: EngineId,
        pull_metas: dict[ReqId, PullReqMeta],
    ):
        addresses = {p.remote_bootstrap_addr for p in pull_metas.values()}
        if len(addresses) != 1:
            raise ValueError("A Mooncake bootstrap batch requires one producer address")
        addr = addresses.pop()
        live = any(any(p.local_block_ids) for p in pull_metas.values())
        agent = self._remote_agents.get((remote_engine_id, addr))
        if agent is None:
            # An earlier cleanup or another DP engine may have queried the
            # endpoint while this engine was still registering its ranks.
            query_key = (remote_engine_id, addr, live)
            query = self._pending_bootstrap_queries.get(query_key)
            if query is None:
                query = asyncio.create_task(self._resolve_bootstrap(*query_key))
                self._pending_bootstrap_queries[query_key] = query

                def forget(done):
                    self._pending_bootstrap_queries.pop(query_key, None)
                    if not done.cancelled():
                        # Observe failures even if every waiter was cancelled.
                        done.exception()

                query.add_done_callback(forget)

            # Cancelling one waiter must not cancel the shared HTTP request.
            try:
                agent = await asyncio.shield(query)
            except Exception as exc:
                if not live or not getattr(self, "_step5_pd", False):
                    raise
                # This query failed before receive_kv could submit any local
                # pull. Only this rank can retire here. Other ranks must drain
                # their own writes. Check cancellation at poll time because
                # the model worker can bind it after this callback has run.
                retired = self.__dict__.setdefault("_retired_pulls", {})
                for rid, pull in pull_metas.items():
                    if not any(pull.local_block_ids):
                        continue
                    if pull.pull_tasks_count or rid in retired:
                        raise
                    pull.bootstrap_error = str(exc)
                    retired[rid] = pull
                return

        self.receive_kv(agent, pull_metas)

    async def _run_pull(self, operation, *args, cleanup_only=False):
        # These tasks run independently of the worker thread. Surface failures
        # before socket I/O (readiness, bootstrap, encoding) through get_finished.
        try:
            await operation(*args)
        except Exception as exc:
            if cleanup_only:
                logger.warning("Mooncake release notification failed: %s", exc)
                return
            if self._kv_load_error is None:
                self._kv_load_error = f"Mooncake KV receive setup failed: {exc}"
            logger.exception("Mooncake KV receive setup failed")

    async def _start_load_kv(
        self, reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]], readiness=None
    ):
        if readiness is not None:
            await asyncio.get_running_loop().run_in_executor(None, readiness.synchronize)
        for engine, pulls in reqs_to_recv.items():
            # Empty destinations release KV on their own producer, even
            # when every live pull in this step goes to a different one.
            batches: dict[str, dict[ReqId, PullReqMeta]] = {}
            for rid, pull in pulls.items():
                batches.setdefault(pull.remote_bootstrap_addr, {})[rid] = pull
            for addr, batch in batches.items():
                agent = self._remote_agents.get((engine, addr))
                if agent is None:
                    asyncio.create_task(
                        self._run_pull(
                            self.handle_new_engine_id, engine, batch,
                            cleanup_only=not any(any(p.local_block_ids) for p in batch.values()),
                        )
                    )
                else:
                    try:
                        self.receive_kv(agent, batch)
                    except Exception as exc:
                        self._fail_pull_metas(batch, str(exc))

    async def record_send_reqs(self, metadata: MooncakeConnectorMetadata, readiness=None):
        # The sender loop serializes metadata updates only until the first
        # await. Establish all identities before a later batch can cancel or
        # finish a request that was allocated alongside a completed request.
        pending = []
        step5 = getattr(self, "_step5_pd", False)
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            current = self.reqs_need_send.get(transfer_id)
            if current is not None and current.p_req_id:
                if current.p_req_id != p_req_id:
                    if step5:
                        raise ValueError(f"Mooncake transfer {transfer_id} already has an active producer")
                    if block_ids:
                        self.finished_sending_reqs.add(p_req_id)
                    continue
                if current.ready.is_set():
                    continue
            if step5:
                if transfer_id in self._retired_transfers:
                    raise ValueError("Cannot reopen a retired Step5 KV transfer attempt")
            else:
                if block_ids and (current is None or not current.p_req_id) and transfer_id in self._retired_transfers:
                    # Late publication by a sibling after the owner finished.
                    self.finished_sending_reqs.add(p_req_id)
                    continue
                self._retired_transfers.discard(transfer_id)
            if block_ids and self._pcp_dummy_sender:
                # Only CP rank zero transfers the replicated cache.
                self.reqs_need_send.pop(transfer_id, None)
                self.finished_sending_reqs.add(p_req_id)
                continue
            send_meta = current
            if send_meta is None:
                send_meta = SendBlockMeta(
                    p_req_id=p_req_id,
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
                self.reqs_need_send[transfer_id] = send_meta
            elif not send_meta.p_req_id:
                # Adopt an early D query before any readiness wait.
                send_meta.p_req_id = p_req_id
            if step5:
                fenced = self._retired_transfers.claim(transfer_id)
                send_meta.timed_out_consumers.update(fenced)
                send_meta.consumers.update(fenced)
            if block_ids:
                pending.append((transfer_id, send_meta, p_req_id, block_ids))
        for transfer_id in metadata.reqs_not_processed:
            send_meta = self.reqs_need_send.get(transfer_id)
            # An abort can precede allocation or arrive while another owner
            # is publishing the same ID. Check identity before touching state.
            if send_meta is None and not step5:
                continue
            if send_meta is not None and send_meta.p_req_id:
                if send_meta.p_req_id not in metadata.aborted_req_ids:
                    continue
                if send_meta.ready.is_set() and not step5:
                    continue
            early = self._early_releases.pop(transfer_id)
            if send_meta is not None:
                if send_meta.ready.is_set() or getattr(send_meta, "sending_ranks", None):
                    raise RuntimeError("Cannot retire a published Mooncake transfer on abort")
                del self.reqs_need_send[transfer_id]
            consumers = early[2] if early else set()
            if send_meta is not None:
                consumers.update(send_meta.consumers)
            self._retired_transfers.add(transfer_id, consumers)
            if send_meta is not None:
                if getattr(send_meta, "waiters", 0):
                    # The waiting task checks identity before touching pages.
                    send_meta.ready.set()

        if pending and readiness is not None:
            await asyncio.get_running_loop().run_in_executor(None, readiness.synchronize)
        for transfer_id, send_meta, p_req_id, block_ids in pending:
            # Cancellation or reuse while waiting must invalidate this publish.
            if (
                self.reqs_need_send.get(transfer_id) is not send_meta
                or send_meta.ready.is_set()
            ):
                continue
            send_meta.p_req_id = p_req_id
            send_meta.local_block_ids = block_ids
            send_meta.prefill_tokens = metadata.prefill_tokens.get(p_req_id, 0)
            send_meta.expire_time = (
                time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
            )
            send_meta.ready.set()
            log_ttft_event("p_ready", transfer_id=transfer_id, req_id=p_req_id)
            early = self._early_releases.pop(transfer_id)
            if early is not None:
                tp_size, releases, consumers = early
                send_meta.consumers.update(consumers)
                if send_meta.remote_tp_size not in (None, tp_size):
                    continue
                # A real KV pull queued before publication owns its rank.
                for rank in releases:
                    if rank not in send_meta.waiters:
                        send_meta.sent_ranks.add(rank)
                if send_meta.sent_ranks:
                    send_meta.remote_tp_size = tp_size
                    targets = self.transfer_topo.handshake_target_ranks(tp_size)
                    self._finish_send_if_complete(send_meta, set(targets))

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        auxiliary = getattr(self, "_step5_aux", None)
        readiness = None
        if auxiliary is not None:
            readiness = auxiliary.prepare_pulls([
                pull for pulls in metadata.reqs_to_recv.values() for pull in pulls.values()
            ])
        if not self.is_kv_producer and metadata.reqs_to_recv:
            asyncio.run_coroutine_threadsafe(
                self._run_pull(self._start_load_kv, metadata.reqs_to_recv, readiness),
                self.receiver_loop,
            )

        if not self.is_kv_consumer and (
            metadata.reqs_to_send or metadata.reqs_not_processed
        ):
            early_producer = auxiliary is not None and self.is_kv_producer
            if early_producer and getattr(self, "_step5_send_metadata", None) is metadata:
                return
            send_readiness = None
            if early_producer:
                completed = [tid for tid, groups in metadata.reqs_to_send.values() if any(groups)]
                if completed:
                    send_readiness = auxiliary.prepare_send(completed)
                self._step5_send_metadata = metadata

            async def record_sends():
                try:
                    await self.record_send_reqs(metadata, send_readiness)
                except Exception as exc:
                    # The worker polls this loop through get_finished(). Keep
                    # failures visible instead of losing the submission future.
                    self._kv_send_error = f"Mooncake send metadata failed: {exc}"
                    logger.exception("Mooncake send metadata failed")

            asyncio.run_coroutine_threadsafe(record_sends(), self.sender_loop)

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
            # One region per registered view: a packed page or an explicit K/V half.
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
    """Run one private Mooncake loop, never the model runner's event loop."""
    asyncio.set_event_loop(loop)

    async def drain():
        # Includes shielded bootstrap queries and pull tasks detached from
        # their original model step. Each worker owns its own thread and loop.
        pending = asyncio.all_tasks(loop) - {asyncio.current_task()}
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await loop.shutdown_asyncgens()
        await loop.shutdown_default_executor()

    try:
        loop.run_forever()
    finally:
        try:
            loop.run_until_complete(drain())
        finally:
            loop.close()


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
