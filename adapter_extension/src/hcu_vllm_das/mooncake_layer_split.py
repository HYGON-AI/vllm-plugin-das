# SPDX-License-Identifier: Apache-2.0
"""Opt-in V41 PCP Mooncake connector; Core remains installed and unmodified.

TP and PP retain their real meaning. A versioned bootstrap advertises PCP
owners separately. Every PCP worker acknowledges every pull (including workers
with no payload), so Core's worker completion aggregation can release P blocks.
Only persistent owner pages are sent; scratch, row padding and wire buffers
never appear in a transfer descriptor.
"""
from __future__ import annotations

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import asyncio
import copy
import secrets
import threading
import time
from collections import Counter as Counter  # Re-exported for standalone Mooncake tooling.
from dataclasses import dataclass, fields, replace
from enum import Enum, auto
from types import SimpleNamespace

import httpx
import msgspec
import numpy as np
import torch
import zmq
from fastapi import HTTPException
from pydantic import BaseModel

from hcu_adapter.infra.native_namespace import bind_native
from vllm import envs
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as core
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    EngineEntry, MooncakeBootstrapServer,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.network_utils import get_ip, make_zmq_path
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from . import mooncake_write_grant as fence
from .layer_split_config import layer_split_enabled
from .mooncake_first_token import (
    FIRST_TOKEN_KEY,
    FIRST_TOKEN_VERSION,
    PRODUCER_ENGINE_ID,
    ROUTER_RELEASE_BEFORE_ALLOC,
    SEEDED_TRANSFER_PREFIX,
    enabled as first_token_enabled,
    handoff_params,
    seed_token,
)
from .dsa_cache_layout import DraftCacheGroup, _is_compressor_pool, _owner, _specs, _swa
from .mooncake_prefill_handoff import (
    PrefillHandoff, PrefillHandoffPublisher, PrefillHandoffReceiver,
)
from .dsv41.mooncake_l3 import (
    OwnerBuffers, PrefixLayout, SchedulerStore, StoreOptions, WorkerStore, open_l3_store,
)

PROTOCOL = 'hcu-v41-pcp-owners-v4'
CONNECTOR = 'HcuLayerSplitMooncakeConnector'
MODULE = 'hcu_vllm_das.mooncake_layer_split'
OWNER_QUERY_PATH = '/hcu/pcp-owners/v4/query'
DRAFT_CONTEXT_KEY = 'hcu_dspark_context'
MAX_EARLY_RELEASES = 8192
MAX_DEFERRED_PULLS = 8192
MAX_RESERVED_PULLS = 2 * MAX_DEFERRED_PULLS


@dataclass
class _PullBatch:
    meta: core.MooncakeXferMetadata
    outstanding: dict[str, core.SendBlockMeta]
    grant: fence.Grant | None = None
    stopping: bool = False


class _PullReadiness:
    """Wake Core on either publication or rejection; only publication exposes KV."""

    def __init__(self, ready, waiting):
        self._waiting = waiting
        self._event = ready
        self._published = ready.is_set()

    def wait(self):
        return self._event.wait()

    def is_set(self):
        return self._published

    def set(self):
        self._published = True
        self._waiting.discard(self)
        self._event.set()

    def reject(self):
        self._waiting.discard(self)
        self._event.set()


def draft_context_enabled(config):
    transfer = config.kv_transfer_config
    if (transfer is None or transfer.kv_connector != CONNECTOR
            or transfer.kv_connector_module_path != MODULE):
        return False
    enabled = transfer.get_from_extra_config(DRAFT_CONTEXT_KEY, False)
    if type(enabled) is not bool:
        raise ValueError(f'{DRAFT_CONTEXT_KEY} must be a boolean')
    return enabled


def validate_config(config):
    p = config.parallel_config
    transfer = config.kv_transfer_config
    if transfer is None or transfer.kv_role not in ('kv_producer', 'kv_consumer'):
        raise ValueError('PCP Mooncake requires an explicit producer or consumer role')
    if p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1 or p.decode_context_parallel_size != 1:
        raise ValueError('PCP Mooncake currently requires TP/PP/DCP=1')
    if not config.model_config.use_mla:
        raise ValueError('PCP Mooncake requires V41 MLA')
    ids = tuple(getattr(config.model_config.hf_config, 'kv_source_layer_ids', ()) or ())
    if not ids or ids != tuple(sorted(set(ids))):
        raise ValueError('PCP Mooncake requires ordered V41 KV source layers')
    spec = config.speculative_config
    draft_context = draft_context_enabled(config)
    l3 = StoreOptions.from_transfer(transfer)
    if l3 and (transfer.kv_role != 'kv_producer' or not layer_split_enabled(config)
               or not config.cache_config.enable_prefix_caching
               or not config.cache_config.swa_bounded_replay
               or transfer.kv_load_failure_policy != 'recompute'):
        raise ValueError('Mooncake L3 requires a LayerSplit producer with prefix caching, '
                         'SWA bounded replay, and recompute-on-load-error')
    if spec is not None and not draft_context:
        raise ValueError('PCP Mooncake speculation requires explicit DSpark context transfer')
    if draft_context:
        draft = getattr(spec, 'draft_model_config', None)
        if (getattr(spec, 'method', None) != 'dspark'
                or spec.num_speculative_tokens < 1
                or spec.enable_adaptive_verification
                or spec.rejection_sample_method == 'synthetic'
                or draft is None
                or draft.hf_config.model_type not in ('deepseek_v41', 'deepseek_v41_text')
                or not uses_gpu_model_runner(config)
                or config.scheduler_config.disable_hybrid_kv_cache_manager
                or (not l3 and transfer.kv_load_failure_policy != 'fail')):
            raise ValueError('PCP Mooncake draft context requires V41 DSpark, V2, '
                             'hybrid KV and the role-specific load failure policy')
    if transfer.kv_role == 'kv_producer':
        if p.data_parallel_size != 1:
            raise ValueError('PCP Mooncake producer requires DP=1')
        if draft_context and (not layer_split_enabled(config) or not draft.enforce_eager):
            raise ValueError('PCP Mooncake draft producer requires eager Layer Split')
    elif p.prefill_context_parallel_size != 1 or layer_split_enabled(config):
        raise ValueError('PCP Mooncake consumer requires PCP=1 and layer split off')
    return ids


def transfer_owner(name, ids, width, split, *, is_draft=False):
    owner = _owner(name, ids, width, is_draft=is_draft) if split else None
    # Target SWA follows the planner's cyclic owner. Rank 0 represents
    # replicated compressor state, DSpark draft pages, and split-off caches.
    return 0 if owner is None else owner


def describe_caches(kv_config, caches):
    """Keep a descriptor for each named page, even when storages alias.

    The span is the actual dense row, not spec.page_size_bytes (padding),
    block_stride (other layers), or storage.nbytes (all groups plus scratch).
    """
    regions, manifest = [], {}
    tensors = {n: t for t in kv_config.kv_cache_tensors for n in t.layers}
    for group_id, group in enumerate(kv_config.transfer_groups):
        for name, spec in _specs(group):
            cache = caches[name]
            count = kv_config.num_blocks_of(tensors[name])
            if cache.ndim < 2 or cache.shape[0] != count or not cache[0].is_contiguous():
                raise ValueError(f'PCP Mooncake requires dense per-block views: {name}')
            size = cache[0].nbytes
            stride = cache.stride(0) * cache.element_size()
            offset = cache.data_ptr() - cache.untyped_storage().data_ptr()
            if not 0 < size <= stride or offset + (cache.shape[0] - 1) * stride + size > cache.untyped_storage().nbytes():
                raise ValueError(f'PCP Mooncake invalid page bounds: {name}')
            regions.append(core.TransferRegion(name, extract_layer_index(name),
                cache.data_ptr(), stride, size, group_id, (), -1))
            manifest[name] = dict(group=group_id, kind=type(spec).__name__,
                block_size=spec.block_size, tokens_per_state=getattr(spec, 'tokens_per_state', 1),
                shape=list(cache.shape[1:]), dtype=str(cache.dtype), bytes=size,
                sliding_window=getattr(_swa(group), 'sliding_window', None),
                bounded_replay=getattr(_swa(group), 'bounded_replay', False))
            if isinstance(group, DraftCacheGroup):
                manifest[name].update(is_draft=True,
                                      extra_retained_tokens=_swa(group).extra_retained_tokens)
    if not regions:
        raise ValueError('PCP Mooncake has no transferable cache pages')
    return regions, manifest


def validate_manifest(manifest):
    groups = {}
    for entry in manifest.values():
        group = entry.get('group')
        if type(group) is not int or group < 0:
            raise ValueError('Invalid KV manifest group index')
        semantics = tuple(entry.get(k) for k in
            ('kind', 'block_size', 'sliding_window', 'bounded_replay', 'is_draft'))
        if group in groups and groups[group] != semantics:
            raise ValueError('Inconsistent semantics within KV manifest group')
        groups[group] = semantics
    if not groups or set(groups) != set(range(len(groups))):
        raise ValueError('KV manifest groups must be dense and nonempty')


def semantic_manifest(manifest):
    validate_manifest(manifest)
    return {n: {k: v for k, v in entry.items() if k != 'group'}
            for n, entry in manifest.items()}


class PeerRegions(list):
    """Keep the complete group count through Core's abbreviated-layout cache."""
    def __init__(self, regions, group_count):
        super().__init__(regions)
        self.group_count = group_count


class OwnerRegistration(BaseModel):
    protocol: str
    engine_id: str
    pcp_rank: int
    pcp_size: int
    split: bool
    source_ids: list[int]
    addr: str
    manifest: dict[str, dict]
    sends: list[str]


class OwnerBootstrap(MooncakeBootstrapServer):
    def _register_routes(self):
        self.app.post('/register')(self.register_worker)
        self.app.get('/query', response_model=dict[int, EngineEntry])(self.query)
        self.app.get(OWNER_QUERY_PATH)(self.query_owners)

    async def register_worker(self, payload: OwnerRegistration):
        data = payload.model_dump()
        try:
            validate_manifest(payload.manifest)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if (payload.protocol != PROTOCOL or payload.pcp_size < 1
                or not 0 <= payload.pcp_rank < payload.pcp_size):
            raise HTTPException(400, 'Invalid PCP owner protocol/rank')
        expected = sorted(name for name in payload.manifest if transfer_owner(
            name, tuple(payload.source_ids), payload.pcp_size, payload.split,
            is_draft=payload.manifest[name].get('is_draft', False)) == payload.pcp_rank)
        if sorted(payload.sends) != expected or len(set(payload.sends)) != len(payload.sends):
            raise HTTPException(400, 'Invalid PCP owner coverage')
        if self.workers:
            first = next(iter(self.workers.values()))
            for key in ('protocol', 'engine_id', 'pcp_size', 'split', 'source_ids', 'manifest'):
                if first[key] != data[key]:
                    raise HTTPException(400, f'PCP workers disagree on {key}')
        old = self.workers.get(payload.pcp_rank)
        if old is not None and old != data:
            raise HTTPException(409, 'PCP rank already registered with different state')
        if any(row['addr'] == payload.addr and rank != payload.pcp_rank for rank, row in self.workers.items()):
            raise HTTPException(400, 'PCP worker addresses must be distinct')
        self.workers[payload.pcp_rank] = data
        return {'status': 'ok'}

    def _require_all_owners(self):
        if not self.workers or len(self.workers) != next(iter(self.workers.values()))['pcp_size']:
            raise HTTPException(503, 'Waiting for all PCP owners')

    async def query(self) -> dict[int, EngineEntry]:
        # Router discovery uses the actual DP=TP=PP=1 producer topology.
        # PCP ranks are not TP ranks: the consumer discovers every owner via
        # the versioned endpoint below, never this routing-only leader address.
        self._require_all_owners()
        leader = self.workers[0]
        return {0: EngineEntry(engine_id=leader['engine_id'],
                               worker_addr={0: {0: leader['addr']}})}

    async def query_owners(self):
        self._require_all_owners()
        return {'protocol': PROTOCOL,
                'workers': [self.workers[rank] for rank in sorted(self.workers)]}


def validate_peers(data, manifest):
    if data.get('protocol') != PROTOCOL:
        raise ValueError('Peer is not an owner-aware PCP Mooncake endpoint')
    rows = data.get('workers', [])
    if not rows:
        raise ValueError('Empty PCP peer set')
    first = rows[0]
    if first['protocol'] != PROTOCOL:
        raise ValueError('Peer workers do not implement the destination grant protocol')
    width = first['pcp_size']
    if len(rows) != width or {row['pcp_rank'] for row in rows} != set(range(width)):
        raise ValueError('Incomplete PCP peer set')
    addresses, covered = set(), []
    for row in rows:
        for key in ('protocol', 'engine_id', 'pcp_size', 'split', 'source_ids', 'manifest'):
            if row[key] != first[key]:
                raise ValueError(f'PCP peers disagree on {key}')
        if semantic_manifest(row['manifest']) != semantic_manifest(manifest):
            raise ValueError('P/D KV schemas differ (layers/groups/ring capacity/dtype); no bytes transferred')
        expected = sorted(name for name in manifest if transfer_owner(
            name, tuple(row['source_ids']), width, row['split'],
            is_draft=manifest[name].get('is_draft', False)) == row['pcp_rank'])
        if sorted(row['sends']) != expected:
            raise ValueError('Missing or duplicate PCP layer owner')
        addresses.add(row['addr'])
        covered.extend(row['sends'])
    if len(addresses) != width or sorted(covered) != sorted(manifest):
        raise ValueError('PCP coverage is not exactly once per layer')
    return first['engine_id'], [row['addr'] for row in sorted(rows, key=lambda row: row['pcp_rank'])]


class _GrantState(Enum):
    ACTIVE = auto()
    UNREGISTER_UNCONFIRMED = auto()
    SUSPENDED = auto()
    CLOSED = auto()


def _sender_wait_slots(transfer):
    if transfer.kv_role != "kv_producer":
        return None
    slots = transfer.get_from_extra_config("hcu_sender_wait_slots", None)
    if slots is not None and (type(slots) is not int or not 1 <= slots <= 512):
        raise ValueError("hcu_sender_wait_slots must be an integer between 1 and 512")
    return slots


class OwnerSendBlockMeta(core.SendBlockMeta):
    """Per-send HCU lifetime state stays local to the owner worker."""


class OwnerPullReqMeta(core.PullReqMeta):
    """Retain the registration that was current when the pull was enqueued."""


class OwnerWorker(core.MooncakeConnectorWorker):
    _record_owner_sends = bind_native(
        core.MooncakeConnectorWorker.record_send_reqs, {"SendBlockMeta": OwnerSendBlockMeta})

    @property
    def pcp_rank(self):
        # The base connector sees a private PCP1 config during initialization.
        return self._owner_pcp_rank

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        self.source_ids = validate_config(vllm_config)
        self._draft_context = draft_context_enabled(vllm_config)
        self._draft_groups = draft_transfer_groups(kv_cache_config, self._draft_context)
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self._owner_pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.split = layer_split_enabled(vllm_config)
        self._owner_bootstrap = None
        self._owner_peers = {}
        self._l3_store: WorkerStore | None = None
        self._prefill_handoff = None
        self._seeded_registration = None
        # Shared by seeded and legacy transfers until P registers the allocation.
        self._early_seeded_releases = {}
        self._waiting_for_publication = set()
        self._reserved_pull_count = 0
        self._grants = fence.Grants()
        self._grant_recoveries = set()
        self._registration = fence.Registration()
        self._grant_state = _GrantState.ACTIVE
        # Core's bootstrap election sees TP=0 on every PCP worker. Point a
        # private config copy at our explicitly elected rank-0 bootstrap.
        private = copy.copy(vllm_config)
        private.kv_transfer_config = copy.copy(vllm_config.kv_transfer_config)
        private.kv_transfer_config.kv_connector_extra_config = dict(
            vllm_config.kv_transfer_config.kv_connector_extra_config)
        self._bootstrap_host, self._bootstrap_port = core.get_mooncake_bootstrap_addr(vllm_config)
        private.kv_transfer_config.kv_connector_extra_config['bootstrap_server_address'] = (
            f'{self._bootstrap_host}:{self._bootstrap_port}')
        # Queue readers detach transfers. Bound the unpublished reservations
        # themselves, independently of reader count and concurrent DMA writes.
        self._max_deferred_pulls = _sender_wait_slots(private.kv_transfer_config) or MAX_DEFERRED_PULLS
        super().__init__(private, engine_id, kv_cache_config)
        send_workers = getattr(self, 'num_sender_workers', 1)
        self._write_slots = asyncio.Semaphore(send_workers)
        if self.is_kv_producer:
            core.logger.info("AXKV rank=%d wait_slots=%d send_workers=%d",
                             self.pcp_rank, self._max_deferred_pulls, send_workers)
        if self._physical_blocks_per_logical_kv_block != 1:
            raise ValueError('PCP Mooncake does not support kernel block splitting')
        if self.is_kv_producer and self.pcp_rank == 0:
            if vllm_config.kv_transfer_config.get_from_extra_config('bootstrap_server_address', None):
                raise ValueError('External PCP bootstrap deployment is not supported')
            self._owner_bootstrap = OwnerBootstrap('0.0.0.0', self._bootstrap_port)
            self._owner_bootstrap.start()

    def _publication_condition(self):
        # Also initialize workers constructed before a live code update.
        gate = getattr(self, '_publication_gate', None)
        if gate is None:
            gate = self.__dict__.setdefault('_publication_gate', threading.Condition())
        return gate

    def shutdown(self):
        if getattr(self, '_shutdown_complete', False):
            return
        deadline = time.monotonic() + min(90, envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT)
        gate = self._publication_condition()
        with gate:
            self._publications_closed = True
        if registration := getattr(self, '_registration', None):
            # Keep sender/receiver loops alive until their completion callbacks
            # release every write grant. On timeout leave storage registered.
            self._grant_state = _GrantState.CLOSED
            active = registration.stop_admission()
            loop = getattr(self, 'sender_loop', None)
            if active and loop is not None and loop.is_running():
                loop.call_soon_threadsafe(self._stop_pending_pulls, registration)
            receiver_loop = getattr(self, 'receiver_loop', None)
            if active and receiver_loop is not None and receiver_loop.is_running():
                receiver_loop.call_soon_threadsafe(registration.cancel_receivers)
            registration.drain(timeout=max(0, deadline - time.monotonic()))
        # A publication can precede the first pull and own no write grant.
        # Keep Core's loop alive through the last Future completion callback.
        with gate:
            self._drain_publications(gate, deadline)
        handoff = getattr(self, '_prefill_handoff', None)
        if handoff is not None:
            self._prefill_handoff = None
            asyncio.run_coroutine_threadsafe(handoff.close(), self.sender_loop).result()
        self.close_l3_store()
        if getattr(self, '_owner_bootstrap', None) is not None:
            self._owner_bootstrap.shutdown()
            self._owner_bootstrap = None
        if hasattr(self, 'async_zmq_ctx'):
            super().shutdown()
            # Core uses wait=False. Retain the registered storage until all
            # synchronous writes in the sender pool have actually returned.
            if hasattr(self, '_sender_executor'):
                self._sender_executor.shutdown(wait=True)
        self._shutdown_complete = True

    def _stop_pending_pulls(self, registration):
        # Sender loop only. Wake publication waiters without exposing KV.
        for ready in tuple(self._waiting_for_publication):
            ready.reject()
        for grant in self._grants.live.values():
            if grant.registration is registration:
                grant.interrupt_preparation()

    def close_l3_store(self):
        l3 = getattr(self, '_l3_store', None)
        if l3 is not None:
            self._l3_store = None
            l3.close()

    def _drain_publications(self, gate, deadline):
        # Called with admission blocked. Never wait on the sender loop itself.
        while getattr(self, '_tra170_publications', None):
            self._check_sender()
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            remaining = deadline - time.monotonic()
            if remaining <= 0 or loop is self.sender_loop:
                raise RuntimeError('Mooncake KV publications not drained; keeping KV storage registered')
            gate.wait(remaining)
        if getattr(self, '_tra170_send_error', None) is not None:
            self._check_sender()

    def _close_registration(self):
        gate = self._publication_condition()
        with gate:
            self._check_sender(unregister=True)
            if getattr(self, '_draining_publications', False):
                raise RuntimeError('Mooncake KV publication drain already in progress')
            self._draining_publications = True
            try:
                timeout = min(90, envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT)
                self._drain_publications(gate, time.monotonic() + timeout)
                self._registration.close()
            finally:
                # On success registration.open stays false until restore. On
                # failure the caller can finish outstanding work and retry.
                self._draining_publications = False

    def unregister_kv_caches(self):
        self._close_registration()
        # Core leaves _kv_unregistered false on a batch failure. A subsequent
        # no-op restore cannot prove that every address is still registered.
        # Teardown after shutdown or failed setup must not become resumable.
        if self._grant_state is not _GrantState.CLOSED:
            self._grant_state = _GrantState.UNREGISTER_UNCONFIRMED
        self.close_l3_store()
        super().unregister_kv_caches()
        # Core skips ranks without local regions. D still needs their ACKs,
        # so grant suspension cannot be inferred from _kv_unregistered.
        if self._grant_state is _GrantState.UNREGISTER_UNCONFIRMED:
            self._grant_state = _GrantState.SUSPENDED

    def restore_kv_caches(self):
        if self._grant_state is _GrantState.UNREGISTER_UNCONFIRMED:
            raise RuntimeError(
                'Mooncake KV unregistration failed or is incomplete; '
                'retry unregister_kv_caches() successfully before restoring write grants')
        if self._grant_state is _GrantState.CLOSED:
            raise RuntimeError('Cannot restore Mooncake write grants without a valid KV cache registration')
        super().restore_kv_caches()
        if self._grant_state is _GrantState.SUSPENDED:
            # Leave pre-sleep and mid-sleep tickets bound to the closed generation.
            with self._publication_condition():
                self._registration = fence.Registration(resumed=True)
                self._grant_state = _GrantState.ACTIVE

    def register_kv_caches(self, kv_caches):
        self._close_registration()
        self._grant_state = _GrantState.CLOSED
        replacing = hasattr(self, '_manifest')
        all_regions, self._manifest = describe_caches(self.kv_cache_config, kv_caches)
        if getattr(self, '_l3_layout', None) is not None:
            self._l3_regions = all_regions
        self._regions = [r for r in all_regions if not self.is_kv_producer or transfer_owner(
            r.layer_name, self.source_ids, self.pcp_size, self.split,
            is_draft=self._manifest[r.layer_name].get('is_draft', False)) == self.pcp_rank]
        self.device_kv_caches = kv_caches
        storages = {kv_caches[r.layer_name].untyped_storage().data_ptr():
                    kv_caches[r.layer_name].untyped_storage().nbytes() for r in self._regions}
        self.seen_base_addresses, self._kv_data_lens = list(storages), list(storages.values())
        if storages:
            self.transfer_backend.register_regions(
                self._memory_regions(self.seen_base_addresses, self._kv_data_lens))
        self._kv_unregistered = False
        self._kv_layout_id = secrets.randbits(63) | 1
        self._prepared_transfer_regions.clear()
        self._layout_by_peer.clear()
        self._acked_layout_peers.clear()
        self.kv_caches_base_addr = [r.base_addr for r in self._regions]
        self.block_len_per_layer = [r.block_len for r in self._regions]
        self.kv_block_len_per_layer = [r.kv_block_len for r in self._regions]
        self.registered_layer_names = [r.layer_name for r in self._regions]
        self.registered_layer_indices = [r.layer_index for r in self._regions]
        self.registered_group_indices = [r.group_index for r in self._regions]
        self.region_shared_groups = [() for _ in self._regions]
        self.region_row_offsets = [-1 for _ in self._regions]
        self.opaque_packed_storages = set()
        core.logger.info('PCP Mooncake rank %d/%d split=%s sends %s',
            self.pcp_rank, self.pcp_size, self.split, self.registered_layer_names)
        if self._draft_context:
            core.logger.info('DSpark Mooncake groups producer=%s rank=%d draft=%s main=%s',
                self.is_kv_producer, self.pcp_rank, tuple(self._draft_groups),
                tuple(i for i in range(len(self.kv_cache_config.transfer_groups))
                      if i not in self._draft_groups))
        with self._publication_condition():
            self._registration = fence.Registration(resumed=replacing)
            self._grant_state = _GrantState.ACTIVE
        if self.is_kv_consumer:
            return
        ready = threading.Event()
        future = asyncio.run_coroutine_threadsafe(self._mooncake_sender_listener(ready), self.sender_loop)
        deadline = time.monotonic() + 4 * core._BOOTSTRAP_MAX_ATTEMPTS * envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT + 120
        while not ready.wait(1):
            if future.done():
                future.result()
                raise RuntimeError('PCP Mooncake listener exited before ready')
            if time.monotonic() > deadline:
                future.cancel()
                raise TimeoutError('PCP Mooncake registration timed out')

    async def register_worker_with_bootstrap(self):
        payload = OwnerRegistration(protocol=PROTOCOL, engine_id=self.engine_id,
            pcp_rank=self.pcp_rank, pcp_size=self.pcp_size, split=self.split,
            source_ids=list(self.source_ids), manifest=self._manifest,
            sends=self.registered_layer_names,
            addr=make_zmq_path('tcp', self.hostname, self.side_channel_port)).model_dump()
        url = make_zmq_path('http', self._bootstrap_host, self._bootstrap_port) + '/register'
        async with httpx.AsyncClient(timeout=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT) as client:
            for attempt in range(core._BOOTSTRAP_MAX_ATTEMPTS):
                try:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    return
                except (httpx.ConnectError, httpx.TimeoutException):
                    if attempt + 1 == core._BOOTSTRAP_MAX_ATTEMPTS:
                        raise
                    await asyncio.sleep(min(2 ** attempt, 10))

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr):
        try:
            async with httpx.AsyncClient(timeout=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT) as client:
                response = await client.get(remote_bootstrap_addr + OWNER_QUERY_PATH)
                response.raise_for_status()
                engine_id, peers = validate_peers(response.json(), self._manifest)
                self._owner_peers[engine_id] = peers
                self._remote_agents[engine_id] = {}  # Core's discovery-ready marker.
        except Exception:
            core.logger.exception('PCP Mooncake bootstrap/schema validation failed')
        finally:
            self._pending_bootstrap_queries.pop(remote_bootstrap_addr).set()

    def receive_kv(self, remote_engine_id, pull_metas):
        peers = self._owner_peers[remote_engine_id]
        valid = pull_metas.copy()
        for req_id, meta in pull_metas.items():
            try:
                self._validate_destination_ids(meta.local_block_ids)
            except ValueError as exc:
                self._handle_failed_recv(valid, (req_id,), str(exc))
                continue
            meta.pull_tasks_count = len(peers)
        # Each owner can drop settled entries while sharing Core's per-request
        # failure flag and completion counter with the other owners.
        if valid:
            for peer in peers:
                asyncio.create_task(self.receive_kv_from_single_worker(peer, valid.copy()))

    async def receive_kv_from_single_worker(self, worker_addr, pull_metas):
        await fence.receive(self, worker_addr, pull_metas)

    def _complete_pull_task(self, pull_meta):
        super()._complete_pull_task(pull_meta)
        if (self._draft_context and not pull_meta.failed and pull_meta.pull_tasks_count == 0
                and pull_meta.local_block_ids):
            sizes = {i: len(pull_meta.local_block_ids[i]) for i in self._draft_groups}
            draft_bytes = sum(sizes[entry['group']] * entry['bytes']
                             for entry in self._manifest.values() if entry.get('is_draft'))
            core.logger.info('DSpark Mooncake received req=%s transfer=%s draft_pages=%s bytes=%d',
                pull_meta.d_req_id, pull_meta.transfer_id, sizes, draft_bytes)

    def _check_publication_admission(self, registration):
        if (getattr(self, '_publications_closed', False) or getattr(self, '_draining_publications', False)
                or registration is not self._registration or not registration.open):
            raise RuntimeError('Mooncake publication admission closed')

    def start_load_kv(self, metadata):
        registration = self._registration
        self._check_publication_admission(registration)
        self._check_sender()
        if self.is_kv_consumer:
            for pulls in metadata.reqs_to_recv.values():
                for req_id, pull in pulls.items():
                    if type(pull) is core.PullReqMeta:
                        pull = OwnerPullReqMeta(**{f.name: getattr(pull, f.name) for f in fields(pull)})
                        pulls[req_id] = pull
                    pull.hcu_registration = registration
        l3 = getattr(self, '_l3_store', None)
        if l3 is not None and (metadata.hcu_l3_loads or metadata.hcu_l3_saves):
            ready = torch.cuda.Event()
            ready.record()
            l3.submit(metadata.hcu_l3_loads, metadata.hcu_l3_saves, ready)
        handoff = getattr(self, '_prefill_handoff', None)
        retired = getattr(metadata, 'hcu_pd_retired_step', 0)
        if handoff is not None and retired:
            fallback = {}
            steps = metadata.hcu_pd_ready_steps
            if steps:
                normal = copy.copy(metadata)
                normal.reqs_to_send = {}
                for req_id, table in metadata.reqs_to_send.items():
                    step = steps.get(req_id)
                    if step is None:
                        normal.reqs_to_send[req_id] = table
                    else:
                        fallback.setdefault(step, {})[req_id] = table
                metadata = normal
            # A queued message can recover even if the earlier step's fence
            # is absent. This event is ordered after all previously issued writes.
            written = None
            if fallback:
                written = torch.cuda.Event()
                written.record()
            self.sender_loop.call_soon_threadsafe(
                handoff.retire, retired,
                [PrefillHandoff(step, tables) for step, tables in fallback.items()],
                written, registration)
        if not self.is_kv_producer or not (metadata.reqs_to_send or metadata.reqs_not_processed):
            return super().start_load_kv(metadata)
        loop = getattr(self, 'sender_loop', None)
        running = callable(getattr(loop, 'is_running', None)) and loop.is_running()
        written = None
        if any(ids for _, ids in metadata.reqs_to_send.values()):
            # Publishing before the next forward must still wait for stores
            # from the completed request on every owner. This also covers
            # the draft stores enqueued by sample_tokens on rank 0.
            written = torch.cuda.Event()
            written.record()
            if not running or not callable(getattr(written, 'query', None)):
                written.synchronize()
                written = None
        if not running:
            if isinstance(loop, asyncio.AbstractEventLoop):
                raise RuntimeError('Mooncake sender loop stopped, worker restart required')
            return super().start_load_kv(metadata)
        # Include initial empty registrations and cancellations in the same FIFO.
        self._start_load_kv_async_fence(metadata, written, registration)

    def _check_sender(self, *, unregister=False):
        error = getattr(self, '_tra170_send_error', None)
        if error is not None:
            # No safe expiry time exists for pages whose last write is unknown.
            raise RuntimeError('Mooncake sender failed, worker restart required') from error
        if hasattr(self, '_tra170_send_lock') and not self.sender_loop.is_running():
            # Only teardown can tolerate the loop that Core deliberately
            # stopped. The caller still closes the registration under its lock.
            if (unregister and getattr(self, '_shutdown_complete', False)
                    and not self._tra170_publications):
                return
            raise RuntimeError('Mooncake sender loop stopped, worker restart required')

    def get_finished(self):
        self._check_sender()
        # v0.36 drains completed requests without waiting on the sender loop.
        # Lease expiry runs separately in the upstream worker.
        try:
            return super().get_finished()
        except Exception as exc:
            # A partial drain cannot be retried without losing completion IDs.
            if getattr(self, '_tra170_send_error', None) is None:
                self._tra170_send_error = exc
            raise RuntimeError('Mooncake completion drain failed, worker restart required') from exc

    def _send_done(self, future):
        try:
            future.result()
        except BaseException as exc:
            # Also covers cancellation before the coroutine first runs.
            if getattr(self, '_tra170_send_error', None) is None:
                self._tra170_send_error = exc
        finally:
            gate = self._publication_condition()
            with gate:
                self._tra170_publications.pop(future, None)
                gate.notify_all()

    def _start_load_kv_async_fence(self, metadata, written, registration=None):
        # Serialize admission with suspend and shutdown, including immediate completion.
        with self._publication_condition():
            if registration is None:
                registration = self._registration
            self._check_publication_admission(registration)
            if not hasattr(self, '_tra170_send_lock'):
                self._tra170_send_lock = asyncio.Lock()
                self._tra170_publications = {}
            timeout = min(90, envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT)
            publish = self._record_send_reqs_ordered(metadata, written, time.monotonic() + timeout, registration)
            try:
                future = asyncio.run_coroutine_threadsafe(publish, self.sender_loop)
            except BaseException as exc:
                publish.close()
                self._tra170_send_error = exc
                raise
            registrations = frozenset(tid for tid, ids in metadata.reqs_to_send.values() if not ids)
            if any(tid.startswith(SEEDED_TRANSFER_PREFIX) for tid in registrations):
                # Early pulls must wait for the allocation submitted to the FIFO.
                self._seeded_registration = future
            self._tra170_publications[future] = registrations
            future.add_done_callback(self._send_done)

    async def _record_send_reqs_ordered(self, metadata, written, deadline, registration):
        async with self._tra170_send_lock:
            self._check_sender()
            try:
                if written is not None:
                    while not written.query():
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Mooncake KV write fence timed out')
                        await asyncio.sleep(0.0005)
                self._check_sender()
                # Shutdown may close write admission while draining this FIFO.
                # The original storage must still be registered until we finish.
                if registration is not self._registration:
                    raise RuntimeError('Mooncake KV registration changed during publication')
                await self.record_send_reqs(metadata)
            except BaseException as exc:
                # Latch before releasing the lock, not just in the Future callback.
                self._tra170_send_error = exc
                raise

    def bind_prefill_handoff(self, endpoints):
        if self._prefill_handoff is None:
            handoff = self._prefill_handoff = PrefillHandoffReceiver(
                self._publish_prefill_handoff, lambda: self._registration)
            self.sender_loop.call_soon_threadsafe(
                handoff.start, self.async_zmq_ctx, endpoints[self.pcp_rank])

    def record_prefill_fence(self, step):
        registration = self._registration
        written = torch.cuda.Event()
        written.record()
        self.sender_loop.call_soon_threadsafe(self._prefill_handoff.record_fence, step, written, registration)

    async def _publish_prefill_handoff(self, handoff, registration=None):
        self._check_sender()
        if registration is None:
            registration = self._registration
        # The device fence can finish before the allocation reaches the sender
        # FIFO. A late empty registration would recreate an already consumed
        # transfer. Snapshot pending submissions and wait only for matching IDs.
        pending = getattr(self, '_tra170_publications', {}).copy()
        if pending:
            transfers = {tid for tid, _ in handoff.tables.values()}
            for future, registrations in pending.items():
                if not registrations.isdisjoint(transfers):
                    await asyncio.shield(asyncio.wrap_future(future))
            self._check_sender()
        # Fast handoffs bypass the FIFO. Pin the original registration only
        # while updating Core, never while waiting for the allocation.
        if registration is not self._registration or not registration.acquire():
            for req_id, (tid, _) in handoff.tables.items():
                if not self._retire_replaced_handoff(tid, req_id, registration):
                    self._discard_unpublished(self.reqs_need_send.get(tid), req_id, registration)
            return
        try:
            metadata = core.MooncakeConnectorMetadata()
            metadata.reqs_to_send = handoff.tables
            await self.record_send_reqs(metadata, handoff=True)
        finally:
            registration.release()
        core.logger.debug('PCP Mooncake processed handoff step=%d owner=%d requests=%s',
                          handoff.step, self.pcp_rank, list(handoff.tables))

    def _discard_unpublished(self, send, req_id, registration):
        # The GPU fence has completed. A fallback may postdate the allocation
        # and itself be stale, but must never retire a newer replacement.
        owner = getattr(send, 'hcu_registration', None)
        if (owner is not None and owner.generation <= registration.generation
                and send.p_req_id == req_id and not send.ready.is_set()):
            send.hcu_handoff_discarded = True
            self._request_release(send)

    def _replace_allocation(self, send):
        # Core allocates only for an unused key. A detached allocation is
        # owned by its pending GPU fence and/or pull, never by the new ID.
        del self.reqs_need_send[send.transfer_id]
        if not send.p_req_id:
            # Anonymous waiters have no P pages or GPU fence to retire.
            self._request_release(send)
            return
        send.hcu_replaced = True
        if not send.ready.is_set() and not getattr(send, 'hcu_handoff_discarded', False):
            if not hasattr(self, '_replaced_handoffs'):
                self._replaced_handoffs = {}
            key = (send.transfer_id, send.p_req_id)
            self._replaced_handoffs.setdefault(key, {})[send.hcu_registration] = send
        self._request_release(send)

    def _retire_replaced_handoff(self, tid, req_id, registration):
        pending = getattr(self, '_replaced_handoffs', None)
        if not pending or not (owners := pending.get((tid, req_id))):
            return False
        owner = registration
        if owner not in owners:
            # A fallback fence can be recorded after wake. Only use it for
            # an older request if it cannot name the live allocation.
            current = self.reqs_need_send.get(tid)
            if (current is not None and current.p_req_id == req_id
                    and getattr(current, 'hcu_registration', None) is registration):
                return False
            owner = next((r for r in owners if r.generation < registration.generation), None)
            if owner is None:
                return False
        send = owners.pop(owner)
        if not owners:
            del pending[tid, req_id]
        self._discard_unpublished(send, req_id, registration)
        return True

    def _finish_requested_release(self, send):
        # All callers run on the sender loop. Both the GPU fence and any
        # reserved pull must finish before the scheduler can reuse the pages.
        if (getattr(send, 'hcu_release_requested', False)
                and (send.ready.is_set() or getattr(send, 'hcu_handoff_discarded', False))
                and not send.sending
                and not getattr(send, 'hcu_pull_pending', False)):
            if self.reqs_need_send.get(send.transfer_id) is send:
                del self.reqs_need_send[send.transfer_id]
            elif not getattr(send, 'hcu_replaced', False):
                return
            self.finished_sending_reqs.add(send.p_req_id)

    def _sync_early_releases(self, registration):
        # Sender-loop only. Timers from the previous generation must neither
        # release a new allocation nor remove a new intent for the same ID.
        if getattr(self, '_intent_registration', None) is not registration:
            for timer in self._early_seeded_releases.values():
                timer.cancel()
            self._early_seeded_releases.clear()
            self._intent_registration = registration

    def _remember_early_release(self, tid, registration=None):
        # Sender-loop only. A gateway may have lost P's response before the
        # scheduler even allocated the request. No KV or Core waiter is needed.
        self._sync_early_releases(registration if registration is not None else self._registration)
        intents = self._early_seeded_releases
        if tid in intents:
            return True
        if len(intents) >= MAX_EARLY_RELEASES:
            return False
        intents[tid] = asyncio.get_running_loop().call_later(
            envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT, intents.pop, tid, None)
        return True

    async def record_send_reqs(self, metadata, *, handoff=False):
        registration = self._registration
        self._sync_early_releases(registration)
        cancelled = metadata.reqs_not_processed
        if cancelled:
            metadata = copy.copy(metadata)
            metadata.reqs_not_processed = set()
        # Without IPC or the original GPU fence, the allocation is the only
        # record of ownership. Filter before Core installs any pages or sets
        # ready. Copy only on mismatch so valid siblings still publish.
        tables = metadata.reqs_to_send
        for req_id, (tid, blocks) in tables.items():
            send = self.reqs_need_send.get(tid)
            stale = getattr(send, 'hcu_registration', registration) is not registration
            if not blocks:
                if stale:
                    self._replace_allocation(send)
                elif send is not None and not send.p_req_id:
                    # Claim an anonymous early D placeholder on allocation so a
                    # waiter timing out cannot remove it.
                    send.p_req_id = req_id
                continue
            replaced = self._retire_replaced_handoff(tid, req_id, registration)
            if replaced or stale or (send is not None and send.p_req_id and send.p_req_id != req_id):
                if metadata.reqs_to_send is tables:
                    metadata = copy.copy(metadata)
                    metadata.reqs_to_send = tables.copy()
                del metadata.reqs_to_send[req_id]
                if not replaced:
                    self._discard_unpublished(send, req_id, registration)
            elif handoff and send is None:
                # Never recreate a detached request from its late fallback.
                self.reqs_need_send[tid] = OwnerSendBlockMeta(req_id, tid, [], asyncio.Event())
        await self._record_owner_sends(metadata)
        # A request can be aborted before its first allocation reaches this
        # worker. Settle the rest of the batch even if that ID never existed.
        for transfer_id in cancelled:
            if timer := self._early_seeded_releases.pop(transfer_id, None):
                timer.cancel()
            send = self.reqs_need_send.get(transfer_id)
            if send is not None:
                assert not send.ready.is_set()
                if getattr(send, 'hcu_pull_pending', False):
                    # Core needs the entry until it reports this pull to D.
                    send.p_req_id = ''
                    self._request_release(send)
                else:
                    del self.reqs_need_send[transfer_id]
        for transfer_id, blocks in metadata.reqs_to_send.values():
            # Tag empty allocations too. A late handoff must not release a
            # replacement that reused the same request and transfer IDs.
            send = self.reqs_need_send.get(transfer_id)
            if send is None:  # Cancelled in the same batch.
                continue
            if not hasattr(send, 'hcu_registration'):
                send.hcu_registration = registration
            if timer := self._early_seeded_releases.pop(transfer_id, None):
                timer.cancel()
                send.hcu_release_requested = True
            if blocks:
                self._finish_requested_release(send)

    def _request_release(self, send):
        send.hcu_release_requested = True
        if isinstance(send.ready, _PullReadiness):
            send.ready.reject()
        self._finish_requested_release(send)

    def _reserve_payloads(self, meta):
        outstanding = {}
        for req, (tid, _) in meta.req_blocks.items():
            send = self.reqs_need_send.get(tid)
            if send is None:
                # A legacy pull can precede P's allocation.
                send = OwnerSendBlockMeta('', tid, [], asyncio.Event())
                send.hcu_registration = self._registration
                self.reqs_need_send[tid] = send
            if not send.ready.is_set():
                # A previous pull may have been interrupted before publication.
                event = asyncio.Event() if isinstance(send.ready, _PullReadiness) else send.ready
                send.ready = _PullReadiness(event, self._waiting_for_publication)
            send.hcu_pull_pending = True
            outstanding[req] = send

        return outstanding

    def _settle_payload(self, batch, req):
        send = batch.outstanding.pop(req)
        del batch.meta.req_blocks[req]
        if batch.grant is not None and req not in batch.grant.writers:
            self._reserved_pull_count -= 1
        self._waiting_for_publication.discard(send.ready)
        send.hcu_pull_pending = False
        tid = send.transfer_id
        if not send.p_req_id and self.reqs_need_send.get(tid) is send:
            del self.reqs_need_send[tid]
        else:
            self._finish_requested_release(send)

    def _can_write(self, batch, send):
        registration = self._registration
        if (not registration.open or getattr(send, 'hcu_registration', registration) is not registration
                or (batch.grant and batch.grant.cancelled)):
            return False
        return (not batch.stopping
                and self.reqs_need_send.get(send.transfer_id) is send
                and not getattr(send, 'hcu_release_requested', False) and send.ready.is_set())

    async def _write_ready(self, batch, ids, regions):
        # Nothing queued for this semaphore owns transport descriptors or a
        # source read reference. Recheck every reservation after acquisition.
        async with self._write_slots:
            self._check_sender()
            ready, rejected = [], []
            for req in ids:
                send = batch.outstanding[req]
                if not self._can_write(batch, send):
                    rejected.append(req)
                else:
                    send.sending += 1
                    ready.append((req, send))
            ok = []
            uncertain_legacy = set()
            error = 'Prefill transfer unavailable' if rejected else None
            try:
                if ready:
                    spans = {}
                    try:
                        src, dst, lens, bad, why = await self._build_transfer_params(
                            ready, batch.meta, *regions, descriptor_spans=spans)
                    except Exception as exc:
                        # The grant protocol requires an explicit cancellation
                        # handshake on descriptor errors. Keep its error path.
                        if batch.grant is not None:
                            raise
                        return ([], rejected + [req for req, _ in ready],
                                f'KV descriptor build failed: {exc}')
                    rejected.extend(bad)
                    bad = set(bad)
                    error = why or error
                    # Descriptor construction yields the loop. A release, replacement
                    # or cancellation can invalidate just part of the batch. Recheck
                    # each reservation without yielding again before submission.
                    stale = set()
                    for req, send in ready:
                        if req not in bad:
                            if self._can_write(batch, send):
                                ok.append(req)
                            else:
                                stale.add(req)
                                rejected.append(req)
                    if stale:
                        error = error or 'Prefill transfer unavailable'
                        # Each request owns one contiguous range in all three arrays.
                        # Keep the normal path copy-free and omit stale siblings.
                        kept = [spans[req] for req in ok if req in spans]
                        src, dst, lens = ([ptr for span in kept for ptr in values[span]]
                                          for values in (src, dst, lens))
                    if src:
                        owners = spans.keys() - stale
                        remote = f'{batch.meta.remote_hostname}:{batch.meta.remote_port}'
                        self._check_sender()
                        if batch.grant:
                            batch.grant.writers = owners
                        try:
                            rc = await self.sender_loop.run_in_executor(
                                self._sender_executor, self._send_blocks, remote, src, dst, lens)
                        except BaseException as exc:
                            # A cancelled executor Future does not stop DMA. Grants
                            # already track writers. Legacy pulls need the same pin.
                            if batch.grant is None:
                                self._tra170_send_error = exc
                                uncertain_legacy = owners
                            raise
                        if rc:
                            if batch.grant is None:
                                rejected.extend(req for req in ok if req in owners)
                            ok = [req for req in ok if req not in owners]
                            error = error or str(rc)
                        elif batch.grant:
                            batch.grant.writers.clear()
                    successful = set(ok)
                    for req, send in ready:
                        if req in successful and self.reqs_need_send.get(send.transfer_id) is send:
                            del self.reqs_need_send[send.transfer_id]
                            self.finished_sending_reqs.add(send.p_req_id)
            finally:
                for req, send in ready:
                    if req in uncertain_legacy or (batch.grant is not None and req in batch.grant.writers):
                        # A partial transport failure has no proven local drain either.
                        # Keep the native read reference and block replacement pulls.
                        send.hcu_release_requested = True
                    else:
                        send.sending -= 1
            return ok, rejected, error

    async def _send_payloads(self, identity, sock, batch):
        meta = batch.meta
        status = core.MooncakeXferResponseStatus
        waits = {}
        try:
            if meta.layout_id and not meta.kv_caches_base_addr:
                regions = self._lookup_peer_layout(meta)
                if regions is None:
                    response = core.MooncakeXferResponse(status=status.LAYOUT_MISS)
                    await sock.send_multipart((identity, self._encoder.encode(response)))
                    return
            else:
                local, remote, error = self._prepare_transfer_regions(meta)
                if not error:
                    error = core._validate_asymmetric_region_lengths(
                        local_regions=local, remote_regions=remote, local_tp_size=1, remote_tp_size=1,
                        producer_cache_replicated=self._producer_cache_is_replicated(), total_num_kv_heads=None)
                if error:
                    response = core.MooncakeXferResponse(status=status.ERROR, err_msg=error)
                    await sock.send_multipart((identity, self._encoder.encode(response)))
                    return
                regions = local, remote

            waits = {req: asyncio.create_task(send.ready.wait())
                     for req, send in batch.outstanding.items() if not send.ready.is_set()}
            while batch.outstanding and not batch.stopping:
                ids = [req for req, send in batch.outstanding.items()
                       if req not in waits or waits[req].done() or send.ready.is_set()
                       or self.reqs_need_send.get(send.transfer_id) is not send]
                # COMMIT can acquire its reference before shutdown but reach
                # this loop after the wakeup. Also retire waiting siblings
                # after their batch's in-flight write has returned.
                if batch.grant and not self._registration.open:
                    ids = list(batch.outstanding)
                    ok, rejected, error = [], ids, 'Mooncake source registration closed'
                elif not ids:
                    done, _ = await asyncio.wait(waits.values(), return_when=asyncio.FIRST_COMPLETED,
                                                 timeout=envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT)
                    if done:
                        continue
                    ids = list(batch.outstanding)
                    ok, rejected, error = [], ids, 'Timeout waiting for P side ready'
                else:
                    write = self._write_ready(batch, ids, regions)
                    result = await batch.grant.prepare(write) if batch.grant else await write
                    if result is None:
                        # Shutdown interrupted slot acquisition or descriptor
                        # preparation. Retire all reservations on the next pass.
                        continue
                    ok, rejected, error = result
                for req in ids:
                    if task := waits.pop(req, None):
                        task.cancel()
                    self._settle_payload(batch, req)
                if batch.stopping:
                    return
                uncertain = bool(batch.grant and batch.grant.writers)
                if uncertain:
                    # All remaining unpublished siblings have also missed this transfer.
                    rejected.extend(batch.outstanding)
                if ok or rejected:
                    response = core.MooncakeXferResponse(
                        status=status.CONTINUE if uncertain or batch.outstanding else status.FINISH,
                        ok_reqs=ok or None, err_reqs=rejected or None, err_msg=error, layout_id=meta.layout_id)
                    await sock.send_multipart((identity, self._encoder.encode(response)))
                if uncertain:
                    return
        finally:
            for task in waits.values():
                task.cancel()
            if waits:
                await asyncio.gather(*waits.values(), return_exceptions=True)
            for req in tuple(batch.outstanding):
                self._settle_payload(batch, req)

    async def _send_error(self, identity, sock, exc):
        core.logger.exception('Error processing Mooncake pull')
        response = core.MooncakeXferResponse(status=core.MooncakeXferResponseStatus.ERROR, err_msg=str(exc))
        try:
            await sock.send_multipart((identity, self._encoder.encode(response)))
        except Exception:
            core.logger.exception('Could not send Mooncake pull error response')

    @property
    def sender_worker_queue(self):
        return self._sender_worker_queue

    @sender_worker_queue.setter
    def sender_worker_queue(self, queue):
        # Core creates the queue and puts (identity, bytes) directly into it.
        self._sender_worker_queue = fence.SenderQueue(queue, self)

    async def _grant_message(self, identity, sock, encoded, *, received_registration=...):
        if received_registration is ...:  # Direct delivery without queuing.
            received_registration = self._registration
        command = msgspec.msgpack.decode(encoded, type=fence.Command)
        ticket = command.ticket

        async def respond(frame):
            await sock.send_multipart((identity, self._encoder.encode(frame)))

        if command.engine != self.engine_id:
            await respond(fence.Reply('unknown', ticket))
        elif command.operation == 'open':
            if received_registration is None:
                await respond(fence.Reply('invalid', ''))
                return
            if self._grant_state is _GrantState.CLOSED and ticket != fence.CLEANUP_OFFER:
                await respond(fence.Reply('refused', ''))
                return
            await respond(self._grants.issue(
                command.data, received_registration, cleanup_only=ticket == fence.CLEANUP_OFFER,
                release_id=command.release_id, release_retry=command.release_retry))
        elif command.operation == 'cancel':
            reply = self._grants.cancel(ticket)
            grant = self._grants.live.get(ticket)
            if grant is None or grant.task is None:
                await respond(reply)
                return

            # Even an 'unknown' reply can be provisional while a write runs.
            # Wait on this connection: a retry may outlive the sender. After
            # finish(), only a confirmed write can have cleared its writers.
            transfer = grant.task
            registration = grant.registration

            async def confirm_cancel():
                try:
                    # Let finish() retire the grant first. Cancelling this
                    # waiter must not propagate into the transfer's cleanup.
                    await asyncio.wait((transfer,))
                    await respond(self._grants.cancel(ticket))
                except Exception:
                    core.logger.exception('Mooncake cancel reply failed for grant %s', ticket)

            # Keep the command reader available to other tickets. Release
            # even if the reply task is cancelled before its first step.
            task = asyncio.create_task(confirm_cancel())
            if registration.retain_for_reply():
                task.add_done_callback(lambda _: registration.release())
            return task
        elif command.operation == 'commit':
            grant, reply = self._grants.commit(ticket, command.data)
            if grant is None:
                await respond(reply)
                return
            try:
                meta = self._xfer_meta_decoder.decode(command.data)
                has_pages = any(blocks for _, blocks in meta.req_blocks.values())
                if grant.cleanup_only and has_pages:
                    raise ValueError('Cleanup-only grant cannot address destination pages')
            except Exception:
                await respond(self._grants.finish(ticket, grant))
                return

            async def result(parts):
                await respond(fence.Reply('result', ticket, parts[1]))

            async def retry_releases(req_ids):
                # Leave the origin for the release-only retry. The write
                # portion of this grant may finish before or after that retry.
                grant.release_id = b''
                await respond(fence.Reply('retry_releases', ticket, self._encoder.encode(req_ids)))

            registration = grant.registration if has_pages else None
            if registration is not None and not registration.acquire():
                # Retrying a mixed grant's releases under a fresh ticket would
                # lose their original owner. Settle them here without writes.
                releases, rejected = [], []
                for req, (tid, blocks) in meta.req_blocks.items():
                    if not blocks and self._release_transfer(tid, registration):
                        releases.append(req)
                    else:
                        rejected.append(req)
                closed = self._grants.finish(ticket, grant)
                if releases:
                    response = core.MooncakeXferResponse(
                        status=core.MooncakeXferResponseStatus.FINISH,
                        ok_reqs=releases, err_reqs=rejected, err_msg='Mooncake source registration closed')
                    await respond(fence.Reply('result', ticket, self._encoder.encode(response)))
                else:
                    await respond(closed)
                return

            async def transfer():
                wire = SimpleNamespace(send_multipart=result, retry_releases=retry_releases)
                try:
                    await self._dispatch_pull(identity, wire, meta, grant)
                except Exception:
                    core.logger.exception('Mooncake pull failed for grant %s', ticket)
                else:
                    if not grant.writers:
                        return
                # Prompt D to cancel this ticket without claiming that writes
                # have drained. Only finish() can retire a writer-free grant.
                await respond(fence.Reply('unknown', ticket))

            task = grant.task = asyncio.create_task(transfer())

            def finish(task):
                self._grants.finish(ticket, grant)
                if registration is not None and not grant.writers:
                    registration.release()
                if not task.cancelled() and (exc := task.exception()) is not None:
                    core.logger.error('Mooncake grant transfer failed: %s', exc)

            task.add_done_callback(finish)
            return task
        else:
            await respond(fence.Reply('invalid', ticket))

    async def _sender_worker(self, sock):
        # Only this envelope can enter the network write path. An old pull
        # cannot carry live addresses straight into Core.
        active = set()
        queue = self.sender_worker_queue
        def finished(task):
            active.discard(task)
            queue.task_done()
        try:
            while True:
                identity, encoded, received_registration = await queue.get()
                task = None
                try:
                    task = await self._grant_message(
                        identity, sock, encoded, received_registration=received_registration)
                    if task is not None:
                        active.add(task)
                        task.add_done_callback(finished)
                except Exception as exc:
                    await self._send_error(identity, sock, exc)
                finally:
                    del encoded, received_registration
                    if task is None:
                        queue.task_done()
        finally:
            for task in active:
                task.cancel()
            drain = asyncio.gather(*active, return_exceptions=True)
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError:
                    continue

    async def _stop_batches(self, batches):
        for task, batch in batches.items():
            batch.stopping = True
            if not any(send.sending for send in batch.outstanding.values()):
                task.cancel()
            for send in batch.outstanding.values():
                if isinstance(send.ready, _PullReadiness):
                    send.ready.reject()
        # A second cancellation must not propagate through gather into a
        # still-running synchronous copy. Core owns its sending counter.
        drained = asyncio.gather(*batches, return_exceptions=True)
        while not drained.done():
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                continue

    async def send_kv_to_decode(self, identity, sock, meta):
        await self._dispatch_pull(identity, sock, meta, None)

    def _release_transfer(self, tid, registration):
        send = self.reqs_need_send.get(tid)
        if registration is not None:
            # A first release after wake can still target the outstanding
            # pre-sleep allocation. Only a newer owner is out of reach.
            owner = getattr(send, 'hcu_registration', self._registration)
            if owner.generation > registration.generation:
                return True
            if owner is not registration and send is not None and not send.p_req_id:
                # A pre-sleep placeholder has no allocation to retire. It
                # must not seed an early release for a future allocation.
                return True
        if send is None or not send.p_req_id:
            # An anonymous Core waiter is not a P allocation. Keep the
            # intent independently so a payload timeout cannot erase it.
            if registration is not None and registration is not self._registration:
                return True
            if not self._remember_early_release(tid, registration):
                return False
        if send is not None:
            self._request_release(send)
        return True

    def _classify_pull(self, pending, release_ids, registration=None):
        # Keep temporary references to page tables out of the suspended sender.
        self._sync_early_releases(self._registration)
        released, rejected, retry = [], [], []
        pulls = set()
        for req, (tid, blocks) in pending.items():
            send = self.reqs_need_send.get(tid)
            if not blocks:
                if self._release_transfer(tid, registration):
                    released.append(req)
                else:
                    retry.append(req)
            elif (tid in pulls or tid in release_ids or tid in self._early_seeded_releases
                  or (send is None and tid.startswith(SEEDED_TRANSFER_PREFIX))
                  or getattr(send, 'hcu_registration', self._registration) is not self._registration
                  or getattr(send, 'hcu_release_requested', False) or getattr(send, 'hcu_pull_pending', False)):
                rejected.append(req)
            else:
                pulls.add(tid)
        return released, rejected, retry

    async def _dispatch_pull(self, identity, sock, meta, grant):
        self._check_sender()
        status = core.MooncakeXferResponseStatus
        if (meta.remote_tp_size, meta.remote_tp_rank, meta.remote_pp_size) != (1, 0, 1):
            response = core.MooncakeXferResponse(status=status.ERROR, err_msg='Expected TP/PP=1 on D')
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return

        pending = meta.req_blocks if grant is not None else dict(meta.req_blocks)
        registration = self._seeded_registration
        if (registration is not None and not registration.done()
                and any(tid.startswith(SEEDED_TRANSFER_PREFIX) and tid not in self.reqs_need_send
                        for tid, _ in pending.values())):
            # A seeded pull may still be waiting before it owns a publication
            # slot. Interrupt only this waiter, not the shared registration.
            if grant is None:
                await asyncio.shield(asyncio.wrap_future(registration))
            elif grant.registration.open:
                await grant.prepare(asyncio.shield(asyncio.wrap_future(registration)))

        # Empty notifications and payloads share ownership of the same pages.
        # Never submit a second Core send for that transfer: even an empty
        # page list counts as a successful send in Core and can retire it.
        release_ids = {tid for tid, blocks in pending.values() if not blocks}
        while pending:
            released, rejected, retry = self._classify_pull(
                pending, release_ids, grant.registration if grant is not None else None)
            if grant is None:
                rejected.extend(retry)
                retry = []
            if not released and not rejected and not retry:
                # Preserve ready siblings when the unpublished queue is full.
                limit = getattr(self, '_max_deferred_pulls', MAX_DEFERRED_PULLS)
                wait_slots = max(0, limit - len(self._waiting_for_publication))
                if len(pending) > wait_slots:
                    waiting = [req for req, (tid, _) in pending.items()
                               if tid not in self.reqs_need_send or not self.reqs_need_send[tid].ready.is_set()]
                    rejected = waiting[wait_slots:]
                if grant is not None:
                    capacity = MAX_RESERVED_PULLS - self._reserved_pull_count
                    if not rejected and len(pending) > capacity:
                        rejected = list(pending)[capacity:]
                if not rejected:
                    break
            for req in released + rejected + retry:
                del pending[req]
            if retry:
                await sock.retry_releases(retry)
            if released or rejected:
                response = core.MooncakeXferResponse(
                    status=status.CONTINUE if pending else status.FINISH,
                    ok_reqs=released or None, err_reqs=rejected or None,
                    err_msg='Prefill transfer is unavailable' if rejected else None)
                await sock.send_multipart((identity, self._encoder.encode(response)))
            # The allocation may have changed while sending the response.
        else:
            return

        meta = copy.copy(meta)
        meta.req_blocks = pending
        outstanding = self._reserve_payloads(meta)
        if grant is not None:
            self._reserved_pull_count += len(outstanding)
        self._waiting_for_publication.update(send.ready for send in outstanding.values()
                                             if not send.ready.is_set())
        batch = _PullBatch(meta, outstanding, grant)
        task = asyncio.create_task(self._send_payloads(identity, sock, batch))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await self._stop_batches({task: batch})
            for req in tuple(outstanding):
                self._settle_payload(batch, req)
            raise

    def get_transfer_results(self):
        results = super().get_transfer_results()
        l3 = getattr(self, '_l3_store', None)
        return l3.collect(results) if l3 is not None else results

    def _send_blocks(self, remote_session, src_ptrs, dst_ptrs, lengths):
        try:
            return super()._send_blocks(
                remote_session, *(np.ascontiguousarray(column, dtype=np.uint64)
                                  for column in (src_ptrs, dst_ptrs, lengths)))
        except Exception:
            # Let Core settle its in-flight counters and reply to D when
            # the synchronous transfer raises instead of returning a status.
            core.logger.exception('PCP Mooncake transfer to %s failed', remote_session)
            self.xfer_stats.record_failed_transfer()
            return 'Mooncake transfer engine raised an exception'

    def _validate_destination_ids(self, block_ids):
        # Core uses [] for a release notification with no destination pages.
        if len(block_ids) == 0:
            return
        groups = self.kv_cache_config.transfer_groups
        if len(block_ids) != len(groups):
            raise ValueError('Destination KV group count mismatch')
        for group, ids in zip(groups, block_ids):
            count = self._cache_page_count(group.layer_names[0])
            if any(type(i) is not int or not 0 <= i < count for i in ids):
                raise ValueError('Destination KV block ID exceeds its pool')
        for index in self._draft_groups:
            if not block_ids[index] or 0 in block_ids[index]:
                raise ValueError('Destination DSpark window contains an empty/null page')

    def _prepare_transfer_regions(self, meta):
        if meta.remote_tp_size != 1 or meta.remote_pp_size != 1:
            return [], [], 'PCP Mooncake requires TP/PP=1 on D'
        remote = self._get_transfer_regions(meta.kv_caches_base_addr, meta.block_lens,
            meta.kv_block_lens, meta.registered_layer_names, meta.registered_layer_indices,
            meta.registered_group_indices, [tuple(x) for x in meta.registered_shared_group_ids],
            meta.registered_row_offsets)
        by_name = {r.layer_name: r for r in remote}
        if len(by_name) != len(remote) or set(by_name) != set(self._manifest):
            return [], [], 'D layout must identify every transferable layer exactly once'
        for region in remote:
            entry = self._manifest[region.layer_name]
            if (region.group_index < 0 or region.kv_block_len != entry['bytes']
                    or region.shared_group_ids or region.block_len < region.kv_block_len):
                return [], [], 'D page length/group mismatch'
        remote_manifest = {n: dict(self._manifest[n], group=r.group_index)
                           for n, r in by_name.items()}
        try:
            validate_manifest(remote_manifest)
        except ValueError as exc:
            return [], [], str(exc)
        aligned = PeerRegions([by_name[r.layer_name] for r in self._regions],
                              len({r.group_index for r in remote}))
        prepared = (self._regions, aligned, None)
        # No row promotion/coalescing across layers: P's groups alias scratch.
        self._remember_peer_layout(meta, prepared)
        return prepared

    async def _build_transfer_params(self, ready_reqs, agent_meta, local_regions, remote_regions,
                                     *, descriptor_spans=None):
        """Project named layers into matched virtual groups for native transfer.

        Validates pool bounds and builds coalesced or strided RDMA descriptors
        with NumPy (offloaded to ``_sender_executor`` when available) to avoid
        starving the main GPU forward thread on the Python GIL. No shared worker
        state is mutated while concurrent async transfers are active.
        """
        if len(local_regions) != len(remote_regions) or not isinstance(remote_regions, PeerRegions):
            return [], [], [], [r for r, _ in ready_reqs], 'Region count mismatch'
        if not ready_reqs:
            return [], [], [], [], None

        transfer_groups = self.kv_cache_config.transfer_groups
        local_group_count = len(transfer_groups)
        remote_group_count = remote_regions.group_count
        names_match = all(a.layer_name == b.layer_name for a, b in zip(local_regions, remote_regions))
        page_counts = {r.layer_name: self._cache_page_count(r.layer_name) for r in local_regions}

        region_specs = []
        local_group_limits = {}
        draft_pairs = []
        for local_r, remote_r in zip(local_regions, remote_regions):
            limit = page_counts[local_r.layer_name]
            prev = local_group_limits.get(local_r.group_index)
            local_group_limits[local_r.group_index] = limit if prev is None or limit < prev else prev
            if local_r.group_index in self._draft_groups:
                draft_pairs.append((local_r.group_index, remote_r.group_index))
            should_transfer, src_off, dst_off, xfer_len = self._get_sender_transfer_plan(
                local_kv_block_len=local_r.kv_block_len,
                remote_kv_block_len=remote_r.kv_block_len,
                remote_tp_rank=agent_meta.remote_tp_rank,
                remote_tp_size=agent_meta.remote_tp_size,
            )
            if not should_transfer:
                continue
            assert src_off + xfer_len <= local_r.kv_block_len, (
                'Computed source transfer region exceeds local KV block size.'
            )
            assert dst_off + xfer_len <= remote_r.kv_block_len, (
                'Destination transfer region exceeds remote KV block size.'
            )
            can_coalesce = core._can_coalesce_block_transfers(
                local_region_block_len=local_r.block_len,
                remote_region_block_len=remote_r.block_len,
                src_region_offset=src_off,
                dst_region_offset=dst_off,
                transfer_len=xfer_len,
            )
            is_mamba = isinstance(transfer_groups[local_r.group_index].kv_cache_specs[local_r.layer_name], MambaSpec)
            region_specs.append((
                local_r.group_index, remote_r.group_index, is_mamba,
                local_r.base_addr + src_off, local_r.block_len,
                remote_r.base_addr + dst_off, remote_r.block_len,
                xfer_len, can_coalesce,
            ))

        # Only the sender event loop may inspect reservations. The executor
        # receives block tables, never mutable request/worker state.
        req_items, rejected = [], []
        for req_id, send in ready_reqs:
            if self.reqs_need_send.get(send.transfer_id) is not send:
                rejected.append(req_id)
                continue
            remote_ids = agent_meta.req_blocks[req_id][1]
            if remote_ids and getattr(send, 'hcu_release_requested', False):
                rejected.append(req_id)
                continue
            req_items.append((req_id, send.local_block_ids, remote_ids))
        executor = getattr(self, '_sender_executor', None)
        spans = {}
        args = (
            req_items, local_group_count, remote_group_count, names_match,
            local_group_limits, tuple(draft_pairs), tuple(region_specs), spans,
        )
        if executor is not None:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(executor, _build_owner_transfer_params_sync, *args)
        else:
            result = _build_owner_transfer_params_sync(*args)
        if descriptor_spans is not None:
            descriptor_spans.update(spans)
        src, dst, sizes, failures, error = result
        if rejected and not error:
            error = 'Invalid pool block table'
        return src, dst, sizes, rejected + failures, error

    def _cache_page_count(self, name):
        tensors = self.kv_cache_config.kv_cache_tensors
        key = (id(tensors), len(tensors))
        cache = getattr(self, '_tra170_page_counts', None)
        if cache is None or cache[0] != key:
            counts = {}
            for t in tensors:
                num_blocks = self.kv_cache_config.num_blocks_of(t)
                for layer in t.layers:
                    counts[layer] = num_blocks
            self._tra170_page_counts = (key, counts)
        else:
            counts = cache[1]
        count = counts.get(name)
        if count is not None:
            return count
        for t in tensors:
            if name in t.layers:
                return self.kv_cache_config.num_blocks_of(t)
        raise StopIteration


def _as_int64_block_array(ids, max_exclusive=None):
    """Validate strict Python int lists and convert to int64 array; None if invalid."""
    if not ids:
        return np.empty(0, dtype=np.int64)
    if not (set(map(type, ids)) <= {int}):
        return None
    try:
        arr = np.asarray(ids, dtype=np.int64)
    except OverflowError:
        return None
    if int(arr.min()) < 0:
        return None
    if max_exclusive is not None and int(arr.max()) >= max_exclusive:
        return None
    return arr


def _build_owner_transfer_params_sync(
    req_items,
    local_group_count,
    remote_group_count,
    names_match,
    local_group_limits,
    draft_pairs,
    region_specs,
    spans=None,
):
    src_ptrs = []
    dst_ptrs = []
    lengths = []
    rejected = []
    errors = []
    null_id = core.NULL_BLOCK_ID

    for req_id, local_ids, remote_ids in req_items:
        if len(remote_ids) == 0:
            continue
        if (len(local_ids) != local_group_count
                or len(remote_ids) != remote_group_count
                or not names_match):
            rejected.append(req_id)
            continue

        if any(
            not remote_ids[r_g]
            or len(local_ids[l_g]) < len(remote_ids[r_g])
            or 0 in local_ids[l_g]
            or 0 in remote_ids[r_g]
            for l_g, r_g in draft_pairs
        ):
            rejected.append(req_id)
            continue

        remote_arrs = {}
        bad = False
        for g_idx, ids in enumerate(remote_ids):
            arr = _as_int64_block_array(ids)
            if arr is None:
                bad = True
                break
            remote_arrs[g_idx] = arr
        if bad:
            rejected.append(req_id)
            continue

        local_arrs = {}
        for g_idx, limit in local_group_limits.items():
            arr = _as_int64_block_array(local_ids[g_idx], limit)
            if arr is None:
                bad = True
                break
            local_arrs[g_idx] = arr
        if bad:
            rejected.append(req_id)
            continue

        if all(len(g) == 0 for g in remote_ids):
            continue

        # Pre-check P vs D length for every region before emitting descriptors.
        pair_arrays = {}
        underflow = False
        any_nonempty = False
        for l_g, r_g, is_mamba, *_ in region_specs:
            key = (l_g, r_g, is_mamba)
            if key in pair_arrays:
                continue
            l_arr = local_arrs[l_g]
            r_arr = remote_arrs[r_g]
            if is_mamba:
                if l_arr.size:
                    l_arr = l_arr[l_arr != null_id]
                if r_arr.size:
                    r_arr = r_arr[r_arr != null_id]
            n_local = l_arr.size
            n_remote = r_arr.size
            if n_local > 0:
                any_nonempty = True
            if n_local < n_remote:
                underflow = True
                break
            if n_local > n_remote:
                l_arr = l_arr[-n_remote:] if n_remote > 0 else l_arr[:0]
            pair_arrays[key] = (l_arr, r_arr, None)

        if underflow:
            errors.append(req_id)
            continue
        if not any_nonempty:
            continue

        before = len(src_ptrs)
        for (l_g, r_g, is_mamba, src_addr, src_stride,
             dst_addr, dst_stride, xfer_len, can_coalesce) in region_specs:
            key = (l_g, r_g, is_mamba)
            l_arr, r_arr, slices = pair_arrays[key]
            n_blocks = l_arr.size
            if n_blocks == 0:
                continue
            if can_coalesce:
                if slices is None:
                    brk = np.where((np.diff(l_arr) != 1) | (np.diff(r_arr) != 1))[0] + 1
                    starts = np.r_[0, brk]
                    counts = np.r_[brk, n_blocks] - starts
                    slices = (l_arr[starts], r_arr[starts], counts)
                    pair_arrays[key] = (l_arr, r_arr, slices)
                l_starts, r_starts, counts = slices
                src_ptrs.extend((src_addr + l_starts * src_stride).tolist())
                dst_ptrs.extend((dst_addr + r_starts * dst_stride).tolist())
                lengths.extend((counts * xfer_len).tolist())
            else:
                src_ptrs.extend((src_addr + l_arr * src_stride).tolist())
                dst_ptrs.extend((dst_addr + r_arr * dst_stride).tolist())
                lengths.extend([xfer_len] * n_blocks)
        if spans is not None and len(src_ptrs) > before:
            spans[req_id] = slice(before, len(src_ptrs))

    err_msg = None
    if errors:
        err_msg = 'P num blocks less than D'
    elif rejected:
        err_msg = 'Invalid pool block table'
    return src_ptrs, dst_ptrs, lengths, rejected + errors, err_msg


def draft_transfer_groups(cache_config, enabled):
    draft_groups = {}
    for group_index, group in enumerate(cache_config.transfer_groups):
        if not isinstance(group, DraftCacheGroup):
            continue
        params = _swa(group)
        first = next(iter(group.kv_cache_specs.values()))
        if (not enabled or params is None or params.bounded_replay
                or not isinstance(first, MLAAttentionSpec) or first.tokens_per_state != 1
                or any(spec != first for _, spec in _specs(group))):
            raise ValueError('Mooncake DSpark needs a separate native draft SWA group')
        draft_groups[group_index] = group
    if enabled and not draft_groups:
        raise ValueError('Mooncake DSpark draft SWA group missing from transfer layout')
    return draft_groups


class OwnerScheduler(core.MooncakeConnectorScheduler):
    """Transfer the context ending immediately before D's next input.

    Legacy handoffs transfer N-1 prompt tokens for recurrent state. When P
    returns the first output token, it transfers all N prompt tokens and D
    consumes the first output token as its next input.
    """
    def __init__(self, vllm_config, engine_id, kv_cache_config):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self.engine_id = engine_id
        self._l3_store = None
        self._has_compressor_state = any(
            _is_compressor_pool(group) for group in kv_cache_config.transfer_groups)
        self._draft_context = draft_context_enabled(vllm_config)
        self._draft_groups = draft_transfer_groups(kv_cache_config, self._draft_context)
        self._handoff_publisher = None
        self._handoff_step = self._handoff_retired_step = 0
        self._handoff_ready_steps = {}
        parallel = vllm_config.parallel_config
        if (self.is_kv_producer and layer_split_enabled(vllm_config)
                and uses_gpu_model_runner(vllm_config)
                and vllm_config.scheduler_config.async_scheduling
                and parallel.distributed_executor_backend == 'mp' and parallel.nnodes == 1):
            try:
                self._handoff_publisher = PrefillHandoffPublisher(
                    parallel.prefill_context_parallel_size)
            except (OSError, zmq.ZMQError):
                core.logger.exception('Local KV handoff unavailable. Using queued handoffs')

    def publish_prefill_handoffs(self, step, eligible):
        tables = {}
        for req_id, (request, blocks) in self._reqs_need_send.items():
            if req_id in eligible and blocks:
                tables[req_id] = request.kv_transfer_params['transfer_id'], blocks
                self._handoff_ready_steps[req_id] = step
        self._handoff_retired_step = step
        if tables:
            core.logger.debug('PCP Mooncake confirmed step=%d requests=%s', step, list(tables))
            self._handoff_publisher.send(PrefillHandoff(step, tables))

    def _select_draft_window(self, raw, selected, request, boundary, *, cached_pages=None):
        """Pick the draft SWA pages covering the live tail of the handoff.

        ``boundary`` is the number of context tokens whose draft KV exists, so
        both sides derive the same logical page range from the same value: the
        producer uses its truncated prompt length and the consumer uses the
        prompt length, never ``num_external_tokens``, which shrinks by the
        local prefix hit.

        ``cached_pages`` is the leading count of pages the consumer already
        owns through its prefix cache. Those pages keep the draft KV from the
        request that filled them, so the transfer covers only the unhashed
        tail; Core then tail-aligns the producer window to that length.
        """
        for i, spec in self._draft_groups.items():
            # Match SlidingWindowManager's live tail using positions before
            # discarding null blocks. P and D block IDs are never interchangeable.
            start = max(0, boundary - spec.sliding_window_reach) // spec.block_size
            end = (boundary + spec.block_size - 1) // spec.block_size
            if cached_pages is not None:
                start = max(start, cached_pages[i])
            if boundary <= 0 or end <= start:
                raise ValueError('Mooncake DSpark transfer window is fully cached')
            pages = raw[i][start:end]
            if len(pages) != end - start or not pages or 0 in pages:
                raise ValueError('Mooncake DSpark transfer window is missing live pages')
            selected[i] = pages
            core.logger.info('DSpark Mooncake window producer=%s transfer=%s group=%d '
                'context_tokens=%d logical_pages=[%d,%d) block_size=%d',
                self.is_kv_producer, request.kv_transfer_params['transfer_id'], i,
                boundary, start, end, spec.block_size)

    def _cached_draft_pages(self, blocks):
        """Count the leading draft pages this consumer already holds.

        Core hands the consumer only the unhashed tail, so everything before it
        came from the prefix cache. Without prefix caching that count is zero.
        """
        raw = self.kv_cache_config.select_transfer_block_ids(blocks.get_block_ids())
        unhashed = self.kv_cache_config.select_transfer_block_ids(
            blocks.get_unhashed_block_ids_all_groups())
        return {i: len(raw[i]) - len(unhashed[i]) for i in self._draft_groups}

    @staticmethod
    def _first_token_handoff(request):
        params = request.kv_transfer_params
        if not params or FIRST_TOKEN_KEY not in params:
            return None
        if first_token_enabled():
            return handoff_params(params)
        # Legacy dispatch still needs to release producer blocks on D rejection.
        marker = params[FIRST_TOKEN_KEY]
        if (params.get('do_remote_prefill') is True and isinstance(marker, dict)
                and marker.get('version') == FIRST_TOKEN_VERSION
                and marker.get('release_only') is True):
            return marker
        return None

    def uses_prefill_handoff(self, request):
        params = request.kv_transfer_params or {}
        return params.get('_p_side_truncated', False) or (
            params.get('do_remote_decode', False)
            and self._first_token_handoff(request) is not None)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        l3 = getattr(self, '_l3_store', None)
        if l3 is not None:
            l3.load_after_alloc(request, blocks, num_external_tokens)
        if self._draft_context and self.is_kv_consumer and num_external_tokens > 0:
            pending = self._reqs_need_recv.get(request.request_id)
            if pending is not None:
                raw = self.kv_cache_config.select_transfer_block_ids(blocks.get_block_ids())
                boundary = request.num_prompt_tokens
                if self._first_token_handoff(request) is None:
                    boundary -= 1
                self._select_draft_window(
                    raw, pending[1], request, boundary,
                    cached_pages=self._cached_draft_pages(blocks))

    def on_new_request(self, request):
        params = request.kv_transfer_params
        handoff = self._first_token_handoff(request)
        if handoff is not None:
            if params.get('do_remote_prefill') and self.is_kv_consumer:
                if handoff.get('release_only') or request.abort_immediately:
                    request.abort_immediately = True
                elif not request.output_token_ids:
                    request.append_output_token_ids(seed_token(params, request.num_prompt_tokens))
            # P must compute all N prompt tokens. D already has y1 in its
            # output history and should admit the original prompt at length N.
            return
        super().on_new_request(request)

    def request_finished(self, request, block_ids):
        params = request.kv_transfer_params
        handoff = self._first_token_handoff(request)
        if (handoff and self.is_kv_consumer and params.get('do_remote_prefill')
                and not handoff.get('release_only') and params.get('transfer_id')):
            # Core clears do_remote_prefill on allocation. Until then the Router
            # still owns cleanup for a seeded stream, even if its SSE error is lost.
            extra = request.sampling_params.extra_args or {}
            if extra.get(ROUTER_RELEASE_BEFORE_ALLOC) == params['transfer_id']:
                params['do_remote_prefill'] = False
        if (self._has_compressor_state and params
                and params.get('_p_side_truncated')
                and params.get('do_remote_decode') and params.get('transfer_id')
                and request.status == core.RequestStatus.FINISHED_STOPPED):
            # P samples at N-1 only to finish its internal handoff. That token
            # is discarded: D recomputes N-1 and applies the user's stopping
            # rules. An EOS/stop here must not strand D waiting for these pages.
            # Abort/error and untruncated requests keep Core's cleanup below.
            assert not self.is_kv_consumer
            delay_free_blocks = any(block_ids)
            if delay_free_blocks:
                self._reqs_need_send[request.request_id] = (
                    request, self.get_sw_clipped_blocks(block_ids))
            result = delay_free_blocks, None
        else:
            result = super().request_finished(request, block_ids)
        if (params and params.get('do_remote_decode')
                and (self._draft_context or handoff is not None) and self.is_kv_producer):
            if self._draft_context and (params.get('_p_side_truncated') or handoff is not None):
                pending = self._reqs_need_send.get(request.request_id)
                if result[0] and pending is not None:
                    raw = self.kv_cache_config.select_transfer_block_ids(block_ids)
                    self._select_draft_window(raw, pending[1], request, request.num_prompt_tokens)
            stopped = request.status == core.RequestStatus.FINISHED_STOPPED
            if (handoff is not None
                    and (stopped or request.status == core.RequestStatus.FINISHED_LENGTH_CAPPED)
                    and request.num_computed_tokens >= request.num_prompt_tokens
                    and len(request.output_token_ids) == 1):
                result = result[0], {FIRST_TOKEN_KEY: {
                    'version': FIRST_TOKEN_VERSION,
                    'token_id': request.output_token_ids[0],
                    'prompt_tokens': request.num_prompt_tokens,
                    'terminal': stopped,
                    PRODUCER_ENGINE_ID: self.engine_id,
                }}
        l3 = getattr(self, '_l3_store', None)
        if l3 is not None:
            save = request.status in (core.RequestStatus.FINISHED_STOPPED,
                                      core.RequestStatus.FINISHED_LENGTH_CAPPED)
            lease = l3.finish_request(request, block_ids, result[0], save=save)
            return lease or result[0], result[1]
        return result

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params
        if (params and params.get('do_remote_prefill')
                and self._first_token_handoff(request) is not None and self.is_kv_consumer):
            remaining = max(0, request.num_prompt_tokens - num_computed_tokens)
            return remaining, remaining > 0
        l3 = getattr(self, '_l3_store', None)
        if l3 is not None:
            return l3.lookup(request, num_computed_tokens)
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def build_connector_meta(self, scheduler_output):
        metadata = super().build_connector_meta(scheduler_output)
        # Core slots its wire objects. Owner-only state must stay local to our connector.
        for pulls in metadata.reqs_to_recv.values():
            for req_id, pull in pulls.items():
                pulls[req_id] = OwnerPullReqMeta(**{f.name: getattr(pull, f.name) for f in fields(pull)})
        if getattr(self, '_handoff_publisher', None) is not None:
            if scheduler_output.total_num_scheduled_tokens:
                self._handoff_step += 1
                metadata.hcu_pd_step = self._handoff_step
            metadata.hcu_pd_endpoints = self._handoff_publisher.endpoints
            metadata.hcu_pd_retired_step = self._handoff_retired_step
            metadata.hcu_pd_ready_steps, self._handoff_ready_steps = self._handoff_ready_steps, {}
        l3 = getattr(self, '_l3_store', None)
        if l3 is not None:
            l3.record_scheduled_forward(scheduler_output)
            l3.add_metadata(metadata)
        return metadata

    def _prefill_backoff(self):
        # Both sides use Core's request-aware cut, including prompt scoring,
        # hash truncation, checkpoint alignment and reported remote length.
        # A recurrent compressor or DSpark needs at least one local token.
        return max(super()._prefill_backoff(), int(self._draft_context or self._has_compressor_state))


class HcuLayerSplitMooncakeConnector(core.MooncakeConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        source_ids = validate_config(vllm_config)
        transfer = vllm_config.kv_transfer_config
        # The owner protocol supplies its own scheduler and worker. Initialize
        # Core's polling and hybrid-hit capabilities without starting a second
        # transport or accepting a layerwise session with no per-layer hooks.
        self._layerwise = core._use_layerwise(transfer)
        if self._layerwise:
            raise ValueError('PCP Mooncake requires transfer_mode=request')
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        self.engine_id = transfer.engine_id
        self._pulls_mamba_state = transfer.kv_role == 'kv_consumer' and any(
            issubclass(group.manager_cls, core.MambaManager)
            for group in kv_cache_config.transfer_groups
        )
        self._l3_options = StoreOptions.from_transfer(transfer)
        self._l3_layout = None
        if self._l3_options is not None:
            self._l3_layout = PrefixLayout.from_cache_config(
                self._l3_options.namespace, kv_cache_config, source_ids,
                vllm_config.parallel_config.prefill_context_parallel_size)
        self.connector_scheduler = self.connector_worker = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = OwnerScheduler(
                vllm_config, self.engine_id, kv_cache_config)
            if self._l3_layout is not None:
                _, hash_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
                self.connector_scheduler._l3_store = SchedulerStore(
                    self._l3_layout, hash_size, open_l3_store(self._l3_options.config_path, get_ip()),
                    keep_prompt_rows=vllm_config.aux_output_config.enable_return_routed_experts)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = OwnerWorker(vllm_config, self.engine_id, kv_cache_config)
            self.connector_worker._l3_layout = self._l3_layout
        else:
            raise ValueError(f'Unknown connector role {role}')

    def bind_connector_metadata(self, connector_metadata):
        self._early_transfer_metadata = None
        super().bind_connector_metadata(connector_metadata)
        worker = self.connector_worker
        if worker is None or not worker.is_kv_producer:
            return
        endpoints = getattr(connector_metadata, 'hcu_pd_endpoints', None)
        if endpoints is not None:
            worker.bind_prefill_handoff(endpoints)
        has_pd_send = any(blocks or tid.startswith(SEEDED_TRANSFER_PREFIX)
                          for tid, blocks in connector_metadata.reqs_to_send.values())
        if (has_pd_send or getattr(connector_metadata, 'hcu_l3_loads', None)
                or getattr(connector_metadata, 'hcu_l3_saves', None)):
            # Start Store jobs and publish completed P/D tables before MRV2
            # launches the next forward. The worker orders both paths after
            # preceding cache stores.
            worker.start_load_kv(connector_metadata)
            self._early_transfer_metadata = connector_metadata

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._connector_metadata
        if metadata is not None and metadata is getattr(self, '_early_transfer_metadata', None):
            return
        return super().start_load_kv(forward_context, **kwargs)

    def clear_connector_metadata(self):
        super().clear_connector_metadata()
        self._early_transfer_metadata = None

    def wait_for_save(self):
        # MRV2 finalizes after the DSpark proposer has issued its KV stores.
        step = getattr(self._connector_metadata, 'hcu_pd_step', 0)
        if step:
            self.connector_worker.record_prefill_fence(step)

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        if self._l3_layout is not None:
            from mooncake.store import ReplicateConfig

            worker = self.connector_worker
            store = open_l3_store(self._l3_options.config_path, get_ip())
            try:
                owner = OwnerBuffers.register(store, self._l3_layout, worker.pcp_rank,
                                              worker._l3_regions, kv_caches)
                worker._l3_store = WorkerStore(store, owner, ReplicateConfig())
            except BaseException:
                store.close()
                raise

    def get_loaded_kv_cache_group_ids(self, request):
        if self._l3_layout is not None:
            # Core replays the SWA tail when these IDs omit the replay groups.
            return tuple(self._l3_layout.block_sizes)
        return super().get_loaded_kv_cache_group_ids(request)

    def record_l3_forward(self, scheduler_output, mode):
        store = self.connector_worker._l3_store
        if store is not None:
            store.record_forward(scheduler_output, mode)

    def update_connector_output(self, connector_output):
        super().update_connector_output(connector_output)
        if self._l3_layout is not None:
            self.connector_scheduler._l3_store.update_load_results(connector_output)

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config):
        return (StoreOptions.from_transfer(kv_transfer_config) is None
                and super().supports_sleep_mode(kv_transfer_config))

    def shutdown(self):
        if self.connector_scheduler is not None:
            publisher = self.connector_scheduler._handoff_publisher
            if publisher is not None:
                self.connector_scheduler._handoff_publisher = None
                publisher.close()
            store = self.connector_scheduler._l3_store
            if store is not None:
                self.connector_scheduler._l3_store = None
                store.close()
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        super().shutdown()
