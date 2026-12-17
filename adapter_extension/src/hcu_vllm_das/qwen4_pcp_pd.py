# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen4Exp PCP Mooncake PD support: direct GDN head-state byte-range transfer.

A packed Mamba page contains ``conv(Q, K, V)`` followed by the recurrent
value-head state. Neither the whole page nor the concatenated Q/K/V channels can
be sliced as a single contiguous head interval when PCP widths differ (or when
transferring between PCP>1 head-sharded P and PCP1 D).

This module provides:
- ``gdn_transfer_segments``: pure-Python byte-range mapper between arbitrary P/D
  GDN head-partition widths, deriving conv orientation from actual cache shapes.
- ``apply_mooncake_pcp``: idempotent runtime patches for vLLM 0.33's
  ``MooncakeBootstrapServer`` and ``MooncakeConnectorWorker`` so all PCP ranks
  register with bootstrap, transmit disjoint GDN head slices directly over RDMA,
  and let rank 0 send replicated QSA/PLE/draft caches.
"""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache, wraps
from ipaddress import ip_address
from itertools import chain
from math import prod
from typing import Any
from urllib.parse import urlsplit

import msgspec

from .environment import gdn_master_enabled
from .qwen4_pcp_config import qwen4_gdn_head_size

logger = logging.getLogger(f"vllm.{__name__}")

# (conv_shape, conv_element_bytes, ssm_shape, ssm_element_bytes, conv_dtype, ssm_dtype)
GDNLayout = tuple[list[int], int, list[int], int, str, str]

_PATCH_MARKER = "_hcu_qwen4_pcp_mooncake_patched"
_REMOTE_PCP_SIZE: ContextVar[int] = ContextVar(
    "hcu_mooncake_remote_pcp_size", default=1
)


def _validate_gdn_dtypes(source: GDNLayout, destination: GDNLayout) -> None:
    if len(source) != 6 or len(destination) != 6:
        raise ValueError("Qwen4 GDN transfer requires conv and SSM dtype metadata")
    for state, index in (("conv", 4), ("SSM", 5)):
        src, dst = source[index], destination[index]
        if not src or src != dst:
            raise ValueError(f"Qwen4 GDN {state} dtype mismatch: {src} vs {dst}")


def _validate_pcp_pages(meta: Any) -> None:
    """Check the wire layout before Core expands, caches or coalesces it."""
    count = len(meta.registered_layer_names)
    required = (meta.kv_caches_base_addr, meta.block_lens, meta.kv_block_lens,
                meta.registered_layer_indices)
    optional = (meta.registered_group_indices, meta.registered_shared_group_ids,
                meta.registered_row_offsets)
    if any(len(v) != count for v in required) or any(
        v and len(v) != count for v in optional
    ):
        raise ValueError("Inconsistent Mooncake PCP page metadata lengths")
    for i, (stride, length) in enumerate(zip(meta.block_lens, meta.kv_block_lens)):
        # Core uses -1 for unpacked pages and omits offsets on older peers.
        offset = meta.registered_row_offsets[i] if meta.registered_row_offsets else -1
        if offset < -1 or length <= 0 or max(0, offset) + length > stride:
            raise ValueError("Mooncake PCP page exceeds physical block stride")


def _validate_unsharded_gdn_layouts(worker: Any, meta: Any) -> None:
    """Validate whole GDN pages before Core can coalesce or reuse regions."""
    sources = getattr(worker, "_qwen4_gdn_layouts", {})
    destinations = getattr(meta, "qwen4_gdn_layouts_v2", {})
    names = sources.keys() | destinations.keys()
    if worker.pp_size != meta.remote_pp_size:
        # As in Core's alignment, only common layers transfer across PP shards.
        names.intersection_update(worker.registered_layer_names)
        names.intersection_update(meta.registered_layer_names)
    for name in names:
        source = sources.get(name)
        dest = destinations.get(name)
        if source is None or dest is None:
            raise ValueError(
                f"Qwen4 PCP GDN transfer requires conv and SSM dtype metadata "
                f"for {name}; upgrade both peers"
            )
        _validate_gdn_dtypes(source, dest)
        if source[:4] != dest[:4]:
            raise ValueError(
                f"Qwen4 PCP GDN shape or element size mismatch for {name}: "
                f"{source[:4]} vs {dest[:4]}"
            )


def gdn_transfer_segments(
    source: GDNLayout,
    destination: GDNLayout,
    source_size: int,
    source_rank: int,
    destination_size: int,
    destination_rank: int,
    key_channels: int,
    value_channels: int,
    *,
    source_ssm_offset: int | None = None,
    destination_ssm_offset: int | None = None,
) -> list[tuple[int, int, int]]:
    """Return ``(source_offset, destination_offset, byte_count)`` for one page."""
    if (
        source_size <= 0
        or destination_size <= 0
        or not 0 <= source_rank < source_size
        or not 0 <= destination_rank < destination_size
    ):
        raise ValueError("invalid Qwen4 GDN head ownership")
    if any(
        channels % size
        for channels in (key_channels, value_channels)
        for size in (source_size, destination_size)
    ):
        raise ValueError("Qwen4 GDN channels do not divide across PCP ranks")
    _validate_gdn_dtypes(source, destination)
    sc, sc_bytes, ss, ss_bytes = source[:4]
    dc, dc_bytes, ds, ds_bytes = destination[:4]
    if (
        len(sc) != 2
        or len(dc) != 2
        or len(ss) != 3
        or len(ds) != 3
        or sc_bytes != dc_bytes
        or ss_bytes != ds_bytes
        or min(sc_bytes, ss_bytes, *sc, *dc, *ss, *ds) <= 0
    ):
        raise ValueError("incompatible Qwen4 GDN state shapes or dtypes")
    channels = 2 * key_channels + value_channels
    source_channels = channels // source_size
    destination_channels = channels // destination_size

    # Derive orientation from the actual cache shape rather than an env var.
    def orientation(shape: list[int], width: int) -> tuple[bool, int]:
        if shape[1] == width:
            return False, shape[0]
        if shape[0] == width:
            return True, shape[1]
        raise ValueError("GDN conv state does not match its head partition")

    source_dim_first, window = orientation(sc, source_channels)
    destination_dim_first, destination_window = orientation(dc, destination_channels)
    if window != destination_window:
        raise ValueError("GDN conv windows differ; use matching P/D MTP settings")
    if source_dim_first != destination_dim_first:
        raise ValueError("Qwen4 PD requires matching conv state layouts")
    if ss[0] * source_size != ds[0] * destination_size or ss[1:] != ds[1:]:
        raise ValueError("GDN recurrent state head dimensions differ")
    if ss[0] * source_size * ss[1] != value_channels:
        raise ValueError("GDN recurrent heads do not match value channels")

    ranges: list[tuple[int, int, int]] = []
    source_base = 0
    destination_base = 0
    for width in (key_channels, key_channels, value_channels):
        sw = width // source_size
        dw = width // destination_size
        start = max(source_rank * sw, destination_rank * dw)
        end = min((source_rank + 1) * sw, (destination_rank + 1) * dw)
        if start < end:
            so = source_base + start - source_rank * sw
            do = destination_base + start - destination_rank * dw
            if source_dim_first and destination_dim_first:
                ranges.append(
                    (
                        so * window * sc_bytes,
                        do * window * sc_bytes,
                        (end - start) * window * sc_bytes,
                    )
                )
            else:
                for row in range(window):
                    ranges.append(
                        (
                            (row * source_channels + so) * sc_bytes,
                            (row * destination_channels + do) * sc_bytes,
                            (end - start) * sc_bytes,
                        )
                    )
        source_base += sw
        destination_base += dw

    start = max(source_rank * ss[0], destination_rank * ds[0])
    end = min((source_rank + 1) * ss[0], (destination_rank + 1) * ds[0])
    if start < end:
        head_bytes = prod(ss[1:]) * ss_bytes
        s_off = prod(sc) * sc_bytes if source_ssm_offset is None else source_ssm_offset
        d_off = (
            prod(dc) * dc_bytes
            if destination_ssm_offset is None
            else destination_ssm_offset
        )
        ranges.append(
            (
                s_off + (start - source_rank * ss[0]) * head_bytes,
                d_off + (start - destination_rank * ds[0]) * head_bytes,
                (end - start) * head_bytes,
            )
        )
    return ranges


def _is_qwen4_model_config(model_config: Any) -> bool:
    archs = getattr(model_config, "architectures", None) or ()
    return any(
        arch
        in (
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
            "Qwen4ExpMTP",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
        )
        for arch in archs
    )


@lru_cache(maxsize=512)
def _worker_address_key(addr: str):
    """Compare TCP endpoints without DNS lookup or rewriting the wire address."""
    addr = addr.strip()
    if not addr.lower().startswith("tcp://"):
        return addr
    endpoint = urlsplit(addr)
    host = endpoint.hostname
    port = endpoint.port
    if not host or not port:
        raise ValueError("Invalid Mooncake TCP worker address")
    try:
        host = str(ip_address(host))
    except ValueError:
        host = host.rstrip(".")
    return host, port


def _validate_head_peers(addresses):
    seen = set()
    for address in addresses:
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Invalid Mooncake PCP worker address")
        key = _worker_address_key(address)
        if key in seen:
            raise ValueError("Duplicate Mooncake worker address for distinct PCP shards")
        seen.add(key)


def _worker_rank(key: str) -> int:
    # JSON object keys must round-trip. Otherwise e.g. "0" and "00"
    # silently overwrite each other when building the routing table.
    rank = int(key)
    if rank < 0 or str(rank) != key:
        raise ValueError("Invalid Mooncake worker rank")
    return rank


def _validate_bootstrap_worker_topology(
    worker_addr: dict[int, dict[int, str]],
    pcp_size: int,
    head_sharded: bool,
) -> None:
    if type(pcp_size) is not int or pcp_size < 1 or type(head_sharded) is not bool:
        raise ValueError("Invalid Mooncake PCP metadata")
    if head_sharded and pcp_size == 1:
        raise ValueError("Mooncake head sharding requires pcp_size > 1")
    if not worker_addr:
        raise ValueError("Mooncake bootstrap returned empty worker_addr for PCP engine")
    if head_sharded and len(worker_addr) % pcp_size != 0:
        raise ValueError(
            "Mooncake PCP head-sharded bootstrap worker count "
            f"{len(worker_addr)} is not divisible by pcp_size={pcp_size}"
        )
    if worker_addr.keys() != set(range(len(worker_addr))):
        raise ValueError("Mooncake bootstrap requires contiguous worker ranks")
    pp_ranks = set(range(len(worker_addr[0])))
    if not pp_ranks or any(peers.keys() != pp_ranks for peers in worker_addr.values()):
        raise ValueError("Mooncake bootstrap requires complete PP ranks")
    if any(
        not isinstance(addr, str) or not addr.strip()
        for peers in worker_addr.values()
        for addr in peers.values()
    ):
        raise ValueError("Mooncake bootstrap returned an invalid worker address")
    if head_sharded:
        _validate_head_peers(
            addr for peers in worker_addr.values() for addr in peers.values()
        )


def _gdn_layouts_cache_key(layouts: dict[str, GDNLayout] | None) -> tuple:
    """Include both dtype names: BF16 and FP16 have the same element size."""
    return tuple(
        (name, tuple(conv), cb, tuple(ssm), sb, conv_dtype, ssm_dtype)
        for name, (conv, cb, ssm, sb, conv_dtype, ssm_dtype) in sorted(
            (layouts or {}).items()
        )
    )


def _build_qwen4_head_transfer_regions(
    worker: Any,
    meta: Any,
    local_regions: list[Any],
    remote_regions: list[Any],
) -> tuple[list[Any], list[Any]]:
    """Expand packed GDN pages into disjoint head-owned byte ranges."""
    source_size = int(getattr(worker, "_qwen4_gdn_head_size", 1))
    dest_size = int(getattr(meta, "qwen4_gdn_head_size", 1))
    if source_size == 1 and dest_size == 1:
        return local_regions, remote_regions
    if worker.tp_size != 1 or meta.remote_tp_size != 1:
        raise ValueError("Qwen4 PCP GDN transfer requires TP1 on P and D")

    source_rank = int(getattr(worker, "pcp_rank", 0)) if source_size > 1 else 0
    dest_rank = int(getattr(meta, "qwen4_gdn_head_rank", 0)) if dest_size > 1 else 0
    source_layouts: dict[str, GDNLayout] = getattr(worker, "_qwen4_gdn_layouts", {})
    dest_layouts: dict[str, GDNLayout] = getattr(meta, "qwen4_gdn_layouts_v2", {}) or {}
    hf_cfg = worker.model_config.hf_text_config
    keys = int(hf_cfg.linear_num_key_heads) * int(hf_cfg.linear_key_head_dim)
    values = int(hf_cfg.linear_num_value_heads) * int(hf_cfg.linear_value_head_dim)

    sources: list[Any] = []
    destinations: list[Any] = []
    for local, remote in zip(local_regions, remote_regions):
        source = source_layouts.get(local.layer_name)
        destination = dest_layouts.get(remote.layer_name)
        if source is None and destination is None:
            if source_rank == 0:
                sources.append(local)
                destinations.append(remote)
            continue
        if source is None or destination is None:
            raise ValueError(
                "Qwen4 PCP GDN transfer requires P/D state layouts with conv "
                f"and SSM dtype metadata for {local.layer_name}; upgrade both peers"
            )
        for layout, region in ((source, local), (destination, remote)):
            content_bytes = prod(layout[0]) * layout[1] + prod(layout[2]) * layout[3]
            if content_bytes > region.kv_block_len:
                raise ValueError(
                    "Qwen4 GDN layout exceeds registered page content "
                    f"({content_bytes} > {region.kv_block_len})"
                )
        segments = gdn_transfer_segments(
            source,
            destination,
            source_size,
            source_rank,
            dest_size,
            dest_rank,
            keys,
            values,
        )
        for source_offset, destination_offset, length in segments:
            sources.append(
                replace(
                    local,
                    base_addr=local.base_addr + source_offset,
                    kv_block_len=length,
                )
            )
            destinations.append(
                replace(
                    remote,
                    base_addr=remote.base_addr + destination_offset,
                    kv_block_len=length,
                )
            )
    return sources, destinations


def apply_mooncake_pcp(mc_mod=None, utils_mod=None) -> bool:
    """Patch vLLM 0.33 Mooncake connector & bootstrap server for Qwen4 PCP."""
    if not gdn_master_enabled():
        return False
    if mc_mod is None:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_connector as mc_mod,
        )
    if utils_mod is None:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
            mooncake_utils as utils_mod,
        )

    if getattr(mc_mod, _PATCH_MARKER, False):
        return False

    # 1. Extend bootstrap payload & entry with PCP / head-sharding metadata.
    base_payload_cls = utils_mod.RegisterWorkerPayload
    base_entry_cls = utils_mod.EngineEntry

    class Qwen4PCPRegisterWorkerPayload(base_payload_cls):
        pcp_size: int = 1
        qwen4_gdn_head_sharded: bool = False

    @dataclass
    class Qwen4PCPEngineEntry(base_entry_cls):
        pcp_size: int = 1
        qwen4_gdn_head_sharded: bool = False

    utils_mod.RegisterWorkerPayload = Qwen4PCPRegisterWorkerPayload
    utils_mod.EngineEntry = Qwen4PCPEngineEntry
    mc_mod.RegisterWorkerPayload = Qwen4PCPRegisterWorkerPayload
    mc_mod.EngineEntry = Qwen4PCPEngineEntry

    bootstrap_cls = utils_mod.MooncakeBootstrapServer

    def _register_routes(self):
        self.app.post("/register")(self.register_worker)
        self.app.get("/query", response_model=dict[int, Qwen4PCPEngineEntry])(
            self.query
        )

    async def _register_worker(self, payload):
        from fastapi import HTTPException

        if (
            payload.pcp_size < 1
            or (payload.qwen4_gdn_head_sharded and payload.pcp_size == 1)
            or min(payload.dp_rank, payload.tp_rank, payload.pp_rank) < 0
            or not payload.addr.strip()
            or not payload.engine_id.strip()
            or any(
                dp != payload.dp_rank and entry.engine_id == payload.engine_id
                for dp, entry in self.workers.items()
            )
        ):
            raise HTTPException(
                status_code=400, detail="Invalid Mooncake worker metadata"
            )
        if payload.qwen4_gdn_head_sharded:
            # Validate before setdefault so a rejected registration cannot
            # leave an empty rank in /query. Identical retries are idempotent.
            slot = (payload.dp_rank, payload.tp_rank, payload.pp_rank)
            others = (
                addr
                for dp, entry in self.workers.items()
                if entry.engine_id == payload.engine_id
                for tp, peers in entry.worker_addr.items()
                for pp, addr in peers.items()
                if (dp, tp, pp) != slot
            )
            try:
                _validate_head_peers(chain((payload.addr,), others))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if payload.dp_rank not in self.workers:
            self.workers[payload.dp_rank] = Qwen4PCPEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                pcp_size=payload.pcp_size,
                qwen4_gdn_head_sharded=payload.qwen4_gdn_head_sharded,
            )
        dp_entry = self.workers[payload.dp_rank]
        if dp_entry.engine_id != payload.engine_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"DP rank {payload.dp_rank} already registered with engine_id "
                    f"{dp_entry.engine_id}, got {payload.engine_id}."
                ),
            )
        if (
            dp_entry.pcp_size != payload.pcp_size
            or dp_entry.qwen4_gdn_head_sharded != payload.qwen4_gdn_head_sharded
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"DP rank {payload.dp_rank} PCP metadata mismatch: "
                    f"existing=({dp_entry.pcp_size}, {dp_entry.qwen4_gdn_head_sharded}), "
                    f"got=({payload.pcp_size}, {payload.qwen4_gdn_head_sharded})."
                ),
            )
        tp_entry = dp_entry.worker_addr.setdefault(payload.tp_rank, {})
        existing_addr = tp_entry.get(payload.pp_rank)
        if existing_addr is not None and existing_addr != payload.addr:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Worker (dp={payload.dp_rank}, tp={payload.tp_rank}, "
                    f"pp={payload.pp_rank}) already registered with addr "
                    f"{existing_addr}, got {payload.addr}."
                ),
            )
        tp_entry[payload.pp_rank] = payload.addr
        return {"status": "ok"}

    # Bind the concrete Pydantic model class (not a stringified annotation from
    # PEP 563) so FastAPI parses the JSON request body instead of query params.
    _register_worker.__annotations__ = {"payload": Qwen4PCPRegisterWorkerPayload}

    bootstrap_cls._register_routes = _register_routes
    bootstrap_cls.register_worker = _register_worker

    # 2. Only PCP rank 0 launches the bootstrap server.
    orig_should_launch = mc_mod.should_launch_bootstrap_server

    @wraps(orig_should_launch)
    def should_launch_bootstrap_server(vllm_config):
        if not orig_should_launch(vllm_config):
            return False
        pcp_size = int(
            getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
        )
        if pcp_size > 1:
            from vllm.distributed import get_pcp_group

            if get_pcp_group().rank_in_group != 0:
                return False
        return True

    mc_mod.should_launch_bootstrap_server = should_launch_bootstrap_server

    # 3. Extend MooncakeXferMetadata with optional Qwen4 GDN head fields.
    base_xfer_meta = mc_mod.MooncakeXferMetadata

    class Qwen4PCPMooncakeXferMetadata(
        base_xfer_meta,
        omit_defaults=True,  # type: ignore[call-arg]
    ):
        qwen4_gdn_head_size: int = 1
        qwen4_gdn_head_rank: int = 0
        remote_pcp_size: int = 1
        # Use a distinct field so an older producer also sees a missing
        # layout and rejects head resharding instead of trusting byte sizes.
        qwen4_gdn_layouts_v2: dict[str, GDNLayout] = msgspec.field(default_factory=dict)

    mc_mod.MooncakeXferMetadata = Qwen4PCPMooncakeXferMetadata

    # 4. Patch MooncakeConnectorWorker lifecycle & transfer planning.
    worker_cls = mc_mod.MooncakeConnectorWorker
    orig_init = worker_cls.__init__
    orig_register_bootstrap = worker_cls.register_worker_with_bootstrap
    orig_register_kv = worker_cls.register_kv_caches
    orig_connect_bootstrap = worker_cls._connect_to_prefiller_bootstrap
    orig_receive_kv = worker_cls.receive_kv
    orig_build_pull = worker_cls._build_pull_metadata
    orig_prepare_regions = worker_cls._prepare_transfer_regions
    orig_peer_layout_key = worker_cls._peer_layout_key
    orig_record_send_reqs = worker_cls.record_send_reqs
    orig_send_kv_to_decode = worker_cls.send_kv_to_decode
    orig_resolve_need_send = worker_cls.resolve_need_send

    @wraps(orig_init)
    def worker_init(self, vllm_config, *args, **kwargs):
        orig_init(self, vllm_config, *args, **kwargs)
        decoder = msgspec.msgpack.Decoder(Qwen4PCPMooncakeXferMetadata)
        self._decoder = decoder
        self._xfer_meta_decoder = decoder
        self.pcp_size = int(
            getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
        )
        self.pcp_rank = 0
        if self.pcp_size > 1:
            from vllm.distributed import get_pcp_group

            self.pcp_rank = int(get_pcp_group().rank_in_group)
        self._qwen4_gdn_head_size = qwen4_gdn_head_size(vllm_config)
        self._qwen4_gdn_layouts: dict[str, GDNLayout] = {}
        self._remote_qwen4_head_sharded: dict[Any, bool] = {}
        self._remote_pcp_info: dict[Any, int] = {}
        self._qwen4_pcp_pull_tasks: set[asyncio.Task] = set()
        self._skip_bootstrap_registration = (
            self.pcp_size > 1
            and not self.is_kv_consumer
            and self._qwen4_gdn_head_size == 1
            and self.pcp_rank != 0
        )
        if self._qwen4_gdn_head_size > 1:
            logger.info(
                "Qwen4 Mooncake: direct GDN head transfer from PCP rank %d/%d; "
                "QSA/PLE replicas sent by rank 0",
                self.pcp_rank,
                self._qwen4_gdn_head_size,
            )

    @wraps(orig_register_bootstrap)
    async def register_worker_with_bootstrap(self):
        if getattr(self, "_skip_bootstrap_registration", False):
            return
        if getattr(self, "pcp_size", 1) <= 1 and getattr(
            self, "_qwen4_gdn_head_size", 1
        ) <= 1:
            return await orig_register_bootstrap(self)
        import httpx

        host, port = mc_mod.get_mooncake_bootstrap_addr(self.vllm_config)
        url = mc_mod.make_zmq_path("http", host, port) + "/register"
        worker_addr = mc_mod.make_zmq_path("tcp", self.hostname, self.side_channel_port)
        payload = Qwen4PCPRegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=(
                self.tp_rank * self.pcp_size + self.pcp_rank
                if self._qwen4_gdn_head_size > 1
                else self.tp_rank
            ),
            pp_rank=self.pp_rank,
            addr=worker_addr,
            pcp_size=self.pcp_size,
            qwen4_gdn_head_sharded=self._qwen4_gdn_head_size > 1,
        )
        timeout = mc_mod.envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        max_attempts = getattr(mc_mod, "_BOOTSTRAP_MAX_ATTEMPTS", 10)
        backoff = 1.0
        for attempt in range(1, max_attempts + 1):
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                return
            except (httpx.ConnectError, httpx.TimeoutException):
                if attempt == max_attempts:
                    break
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
        raise RuntimeError(
            f"Failed to register {payload} with Mooncake bootstrap at {url}"
        )

    @wraps(orig_record_send_reqs)
    async def record_send_reqs(self, metadata):
        if getattr(self, "_skip_bootstrap_registration", False):
            # Replicated PCP producer ranks != 0 are never contacted by D;
            # mark their completed send requests as immediately done so P
            # frees blocks in lockstep with rank 0.
            for p_req_id, (_transfer_id, block_ids) in metadata.reqs_to_send.items():
                if block_ids:
                    self.finished_sending_reqs.add(p_req_id)
            return
        return await orig_record_send_reqs(self, metadata)

    @wraps(orig_register_kv)
    def register_kv_caches(self, kv_caches):
        self._qwen4_gdn_layouts = {}
        if not _is_qwen4_model_config(getattr(self, "model_config", None)):
            return orig_register_kv(self, kv_caches)
        from vllm.v1.kv_cache_interface import MambaSpec

        for layer_name in kv_caches:
            layer_spec = self._layer_specs.get(layer_name)
            if isinstance(layer_spec, MambaSpec) and not getattr(
                layer_spec, "tp_replicated", False
            ):
                if len(layer_spec.shapes) != 2 or len(layer_spec.dtypes) != 2:
                    raise ValueError(
                        "Qwen4 PD expects conv and recurrent GDN states"
                    )
                self._qwen4_gdn_layouts[layer_name] = (
                    list(layer_spec.shapes[0]),
                    layer_spec.dtypes[0].itemsize,
                    list(layer_spec.shapes[1]),
                    layer_spec.dtypes[1].itemsize,
                    str(layer_spec.dtypes[0]),
                    str(layer_spec.dtypes[1]),
                )
        return orig_register_kv(self, kv_caches)

    @wraps(orig_connect_bootstrap)
    async def connect_to_prefiller_bootstrap(self, remote_bootstrap_addr: str):
        import httpx

        url = remote_bootstrap_addr + "/query"
        max_attempts = getattr(mc_mod, "_BOOTSTRAP_MAX_ATTEMPTS", 10)
        try:
            async with httpx.AsyncClient(
                timeout=mc_mod.envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
            ) as client:
                retry_delay = 0.1
                for attempt in range(1, max_attempts + 1):
                    try:
                        response = await client.get(url)
                        break
                    except httpx.RequestError:
                        if attempt == max_attempts:
                            raise
                        await asyncio.sleep(retry_delay)
                response.raise_for_status()
                data: dict = response.json()
                entries = {}
                for dp_entry in data.values():
                    remote_engine_id = dp_entry["engine_id"]
                    if (
                        not isinstance(remote_engine_id, str)
                        or not remote_engine_id.strip()
                        or remote_engine_id in entries
                    ):
                        raise ValueError("Invalid or duplicate Mooncake engine_id")
                    worker_addr = {
                        _worker_rank(tp_rank): {
                            _worker_rank(pp_rank): addr
                            for pp_rank, addr in tp_entry.items()
                        }
                        for tp_rank, tp_entry in dp_entry["worker_addr"].items()
                    }
                    remote_pcp_size = dp_entry.get("pcp_size", 1)
                    remote_head_sharded = dp_entry.get("qwen4_gdn_head_sharded", False)
                    _validate_bootstrap_worker_topology(
                        worker_addr, remote_pcp_size, remote_head_sharded
                    )
                    entries[remote_engine_id] = (
                        worker_addr,
                        remote_pcp_size,
                        remote_head_sharded,
                    )
                for engine_id, (agents, pcp_size, sharded) in entries.items():
                    self._remote_qwen4_head_sharded[engine_id] = sharded
                    self._remote_pcp_info[engine_id] = pcp_size
                    self._tp_size[engine_id] = (
                        len(agents) // pcp_size if sharded else len(agents)
                    )
                    self._remote_agents[engine_id] = agents
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.error(
                "Failed to connect to bootstrap server %s (%s: %s)",
                remote_bootstrap_addr,
                type(exc).__name__,
                exc,
            )
        finally:
            event = self._pending_bootstrap_queries.get(remote_bootstrap_addr)
            if event is not None:
                event.set()
                del self._pending_bootstrap_queries[remote_bootstrap_addr]

    @wraps(orig_receive_kv)
    def receive_kv(self, remote_engine_id, pull_metas):
        remote_pcp_size = self._remote_pcp_info.get(remote_engine_id)
        remote_head_sharded = self._remote_qwen4_head_sharded.get(remote_engine_id)
        if remote_pcp_size is None or remote_head_sharded is None:
            self._handle_failed_recv(
                pull_metas, list(pull_metas), "Missing Mooncake bootstrap metadata"
            )
            return
        if not remote_head_sharded:
            return orig_receive_kv(self, remote_engine_id, pull_metas)
        # Validate the entire cached topology before scheduling any peer.
        # An empty PP map would otherwise silently reduce pull_tasks_count.
        try:
            remote_tp_size = self._tp_size[remote_engine_id]
            agents = self._remote_agents[remote_engine_id]
            _validate_bootstrap_worker_topology(agents, remote_pcp_size, remote_head_sharded)
            if len(agents) != remote_tp_size * remote_pcp_size:
                raise ValueError("Mooncake PCP worker count changed after bootstrap")
            ranks = tuple(self.transfer_topo.handshake_target_ranks(remote_tp_size))
            if not ranks or len(set(ranks)) != len(ranks):
                raise ValueError("Empty or repeated Mooncake PCP handshake ranks")
            worker_addrs: list[str] = []
            for tp_rank in ranks:
                for pcp_rank in range(remote_pcp_size):
                    peers = agents[tp_rank * remote_pcp_size + pcp_rank]
                    if len(peers) == self.pp_size:
                        worker_addrs.append(peers[self.pp_rank])
                    else:
                        worker_addrs.extend(peers[pp] for pp in sorted(peers))
        except (KeyError, ValueError) as exc:
            self._handle_failed_recv(pull_metas, list(pull_metas), str(exc))
            return
        count = len(worker_addrs)
        for pull_meta in pull_metas.values():
            pull_meta.pull_tasks_count = count

        # The loop keeps weak references. Each batch also tracks its own
        # peers because multiple batches can be in flight on one worker.
        pending = count

        def pull_done(task: asyncio.Task) -> None:
            nonlocal pending
            self._qwen4_pcp_pull_tasks.discard(task)
            pending -= 1
            if not task.cancelled() and (exc := task.exception()) is not None:
                logger.error("Mooncake PCP pull %s failed", task.get_name(), exc_info=exc)
            # Core may return normally after ZMQ ContextTerminated without
            # settling the remaining requests. Check counters on every exit.
            if pending:
                return

            # Core settles partial replies on a private copy of the mapping.
            # Only after all peers exit can we identify missing settlements
            # without counting a successful reply twice. Report one failure
            # per unfinished request through Core's normal invalidation path.
            unfinished = {
                key: meta for key, meta in pull_metas.items() if meta.pull_tasks_count > 0
            }
            if unfinished:
                for meta in unfinished.values():
                    meta.pull_tasks_count = 1
                self._handle_failed_recv(
                    unfinished, list(unfinished), "Mooncake PCP pull interrupted"
                )

        for worker_addr in worker_addrs:
            task = asyncio.create_task(
                self.receive_kv_from_single_worker(worker_addr, pull_metas),
                name=f"{remote_engine_id}@{worker_addr}",
            )
            self._qwen4_pcp_pull_tasks.add(task)
            task.add_done_callback(pull_done)

    @wraps(orig_build_pull)
    def build_pull_metadata(self, pull_metas, *, include_layout: bool):
        base_meta = orig_build_pull(self, pull_metas, include_layout=include_layout)
        head_size = int(getattr(self, "_qwen4_gdn_head_size", 1))
        head_rank = int(getattr(self, "pcp_rank", 0)) if head_size > 1 else 0
        remote_pcp_size = int(getattr(self, "pcp_size", 1))
        layouts = (
            getattr(self, "_qwen4_gdn_layouts", {}) if include_layout else {}
        )
        if isinstance(base_meta, Qwen4PCPMooncakeXferMetadata):
            base_meta.qwen4_gdn_head_size = head_size
            base_meta.qwen4_gdn_head_rank = head_rank
            base_meta.remote_pcp_size = remote_pcp_size
            base_meta.qwen4_gdn_layouts_v2 = layouts
            return base_meta
        fields = {
            name: getattr(base_meta, name)
            for name in base_xfer_meta.__struct_fields__
        }
        return Qwen4PCPMooncakeXferMetadata(
            **fields,
            qwen4_gdn_head_size=head_size,
            qwen4_gdn_head_rank=head_rank,
            remote_pcp_size=remote_pcp_size,
            qwen4_gdn_layouts_v2=layouts,
        )

    @wraps(orig_send_kv_to_decode)
    async def send_kv_to_decode(self, identity, sock, meta):
        remote_pcp_size = max(
            int(getattr(meta, "remote_pcp_size", 1)),
            int(getattr(meta, "qwen4_gdn_head_size", 1)),
        )
        token = _REMOTE_PCP_SIZE.set(remote_pcp_size)
        try:
            return await orig_send_kv_to_decode(self, identity, sock, meta)
        finally:
            _REMOTE_PCP_SIZE.reset(token)

    @wraps(orig_resolve_need_send)
    def resolve_need_send(self, send_meta, remote_tp_ranks, remote_pp_size=1):
        orig_resolve_need_send(self, send_meta, remote_tp_ranks, remote_pp_size)
        remote_pcp_size = _REMOTE_PCP_SIZE.get()
        if remote_pcp_size > 1:
            send_meta.need_send *= remote_pcp_size

    @wraps(orig_peer_layout_key)
    def peer_layout_key(self, meta):
        return (
            *orig_peer_layout_key(self, meta),
            int(getattr(meta, "remote_pcp_size", 1)),
            int(getattr(meta, "qwen4_gdn_head_size", 1)),
            int(getattr(meta, "qwen4_gdn_head_rank", 0)),
        )

    @wraps(orig_prepare_regions)
    def prepare_transfer_regions(self, meta):
        source_size = int(getattr(self, "_qwen4_gdn_head_size", 1))
        dest_size = int(getattr(meta, "qwen4_gdn_head_size", 1))
        sharded = source_size != 1 or dest_size != 1
        if not sharded:
            # Replicated and prefix-scan PCP still transfer complete GDN
            # pages, even though both head partition counts are one.
            pcp = max(getattr(self, "pcp_size", 1), getattr(meta, "remote_pcp_size", 1))
            has_gdn = getattr(self, "_qwen4_gdn_layouts", None) or getattr(
                meta, "qwen4_gdn_layouts_v2", None
            )
            if pcp <= 1 or not has_gdn:
                return orig_prepare_regions(self, meta)

        # A full layout supersedes any earlier ACK for the same peer/id.
        # Only a successful validation may enable subsequent compact pulls.
        if meta.layout_id:
            self._layout_by_peer.pop(self._peer_layout_key(meta), None)
        try:
            _validate_pcp_pages(meta)
            if not sharded:
                _validate_unsharded_gdn_layouts(self, meta)
        except ValueError as exc:
            return [], [], str(exc)
        if not sharded:
            return orig_prepare_regions(self, meta)

        cache_key = (
            meta.remote_hostname,
            meta.remote_port,
            meta.remote_tp_size,
            meta.remote_tp_rank,
            meta.remote_pp_size,
            tuple(meta.kv_caches_base_addr),
            tuple(meta.block_lens),
            tuple(meta.kv_block_lens),
            tuple(meta.registered_layer_names),
            tuple(meta.registered_layer_indices),
            tuple(meta.registered_group_indices),
            tuple(tuple(g) for g in meta.registered_shared_group_ids),
            tuple(meta.registered_row_offsets),
            source_size,
            dest_size,
            int(getattr(meta, "qwen4_gdn_head_rank", 0)),
            _gdn_layouts_cache_key(getattr(self, "_qwen4_gdn_layouts", None)),
            _gdn_layouts_cache_key(getattr(meta, "qwen4_gdn_layouts_v2", None)),
        )
        cached = self._prepared_transfer_regions.get(cache_key)
        if cached is not None:
            if cached[2] is None:
                self._remember_peer_layout(meta, cached)
            return cached

        def finish(local, remote, err):
            prepared = (local, remote, err)
            self._prepared_transfer_regions[cache_key] = prepared
            return prepared

        shared_groups = self.region_shared_groups
        if len(shared_groups) != len(self.registered_layer_names):
            shared_groups = None
        local_rows = self.region_row_offsets
        if len(local_rows) != len(self.registered_layer_names):
            local_rows = None
        local_regions = self._get_transfer_regions(
            self.kv_caches_base_addr,
            self.block_len_per_layer,
            self.kv_block_len_per_layer,
            self.registered_layer_names,
            self.registered_layer_indices,
            self.registered_group_indices,
            shared_groups,
            local_rows,
        )
        remote_shared_groups = [
            tuple(groups) for groups in meta.registered_shared_group_ids
        ]
        remote_shared = (
            remote_shared_groups
            if len(remote_shared_groups) == len(meta.registered_layer_names)
            else None
        )
        remote_rows = (
            meta.registered_row_offsets
            if len(meta.registered_row_offsets) == len(meta.registered_layer_names)
            else None
        )
        remote_regions = self._get_transfer_regions(
            meta.kv_caches_base_addr,
            meta.block_lens,
            meta.kv_block_lens,
            meta.registered_layer_names,
            meta.registered_layer_indices,
            meta.registered_group_indices,
            remote_shared,
            remote_rows,
        )
        local_regions, remote_regions, align_err = mc_mod._align_transfer_regions(
            local_regions,
            remote_regions,
            allow_partial_layers=meta.remote_pp_size != self.pp_size,
        )
        if align_err is not None:
            return finish([], [], align_err)
        try:
            local_regions, remote_regions = _build_qwen4_head_transfer_regions(
                self, meta, local_regions, remote_regions
            )
        except ValueError as exc:
            return finish([], [], str(exc))
        prepared = (local_regions, remote_regions, None)
        self._prepared_transfer_regions[cache_key] = prepared
        self._remember_peer_layout(meta, prepared)
        return prepared

    worker_cls.__init__ = worker_init
    worker_cls.register_worker_with_bootstrap = register_worker_with_bootstrap
    worker_cls.record_send_reqs = record_send_reqs
    worker_cls.register_kv_caches = register_kv_caches
    worker_cls._connect_to_prefiller_bootstrap = connect_to_prefiller_bootstrap
    worker_cls.receive_kv = receive_kv
    worker_cls._build_pull_metadata = build_pull_metadata
    worker_cls._peer_layout_key = peer_layout_key
    worker_cls._prepare_transfer_regions = prepare_transfer_regions
    worker_cls._qwen4_head_transfer_regions = _build_qwen4_head_transfer_regions
    worker_cls.send_kv_to_decode = send_kv_to_decode
    worker_cls.resolve_need_send = resolve_need_send

    setattr(mc_mod, _PATCH_MARKER, True)
    return True
