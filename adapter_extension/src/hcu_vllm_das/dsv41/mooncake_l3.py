# SPDX-License-Identifier: Apache-2.0
"""Plan Mooncake objects for the persistent portions of LayerSplit KV.

Object keys describe logical prefix pages. Physical block IDs and GPU addresses
belong to a particular request and can differ when that prefix is restored.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from itertools import chain

logger = logging.getLogger(__name__)

MAX_LOOKUP_BOUNDARIES = 128
MAX_WINDOW_PROBE_BOUNDARIES = 512
INITIAL_MAIN_PROBE_BOUNDARIES = 3
REPLAY_MODES = ('full', 'trimmed')


def _existing_keys(store, keys):
    status = store.batch_is_exist(keys)
    if not isinstance(status, (tuple, list)) or len(status) != len(keys):
        return None
    return {key for key, present in zip(keys, status) if present == 1}


def _replay_key(key, mode):
    return f'{key}:{mode}' if mode is not None else key


@dataclass(frozen=True)
class StoreOptions:
    config_path: str
    namespace: str

    @classmethod
    def from_transfer(cls, transfer):
        value = transfer.get_from_extra_config('hcu_l3_store', None)
        if value is None:
            return None
        if (not isinstance(value, dict) or set(value) != {'config_path', 'namespace'}
                or any(type(item) is not str or not item.strip() for item in value.values())):
            raise ValueError('hcu_l3_store requires nonempty config_path and namespace strings')
        return cls(**value)


def open_l3_store(config_path, local_hostname):
    """Connect a requester to an external Mooncake Store using vLLM's SDK setup."""
    from mooncake.store import MooncakeDistributedStore
    from vllm.distributed.mooncake_store import MooncakeStoreConfig, setup_mooncake_store

    config = MooncakeStoreConfig.from_file(config_path)
    if config.mode != 'standalone-store' or config.protocol != 'rdma':
        raise ValueError('DSV41 Mooncake L3 requires a standalone RDMA Store')
    store = MooncakeDistributedStore()
    try:
        setup_mooncake_store(store, config, local_hostname)
    except BaseException:
        with suppress(Exception):
            store.close()
        raise
    return store


@dataclass(frozen=True)
class PageComponent:
    group_id: int
    block_size: int
    owner_rank: int
    layer_names: tuple[str, ...]
    window_tokens: int = 0
    replicated: bool = False
    bounded_replay: bool = False
    replay_write_window: int = 0

    def first_page(self, start: int, stop: int) -> int:
        if self.window_tokens:
            # Bounded replay keeps no SWA pages in the local prefix cache.
            start = max(0 if self.bounded_replay else start, stop - self.window_tokens)
        return start // self.block_size


@dataclass(frozen=True)
class StorePage:
    component: PageComponent
    index: int
    key: str


class PrefixLayout:
    @classmethod
    def from_cache_config(cls, namespace, kv_cache_config, source_ids, pcp_size):
        from vllm.model_executor.models.utils import extract_layer_index
        from ..dsa_cache_layout import DraftCacheGroup, _is_compressor_pool, _owner, _specs, _swa

        layers_by_owner = defaultdict(list)
        replay_write_windows = {}
        layout_identity = {}
        replay_cut = source_ids[-1]
        for group_id in kv_cache_config.transfer_group_ids:
            group = kv_cache_config.kv_cache_groups[group_id]
            if not (group.prefix_cacheable or group.prefix_replay_tokens):
                continue
            for name, spec in _specs(group):
                window = getattr(_swa(group), 'sliding_window', 0) or 0
                bounded_replay = _swa(group) is not None and group.prefix_replay_tokens > 0
                replicated = isinstance(group, DraftCacheGroup) and window > 0
                rank = 0 if replicated else _owner(name, source_ids, pcp_size)
                if (rank is None or not (group.prefix_cacheable or bounded_replay)
                        or (window and not name.endswith('.swa_cache'))
                        or (isinstance(group, DraftCacheGroup) and not replicated)
                        or spec.block_size != group.block_size):
                    raise ValueError(f'Unsupported Mooncake L3 prefix component: {name}')
                retained = group.sliding_window_reach if window else 0
                key = (group_id, spec.block_size, rank, retained, replicated, bounded_replay)
                layers_by_owner[key].append(name)
                # The cut layer writes every row. Later target layers may only
                # write the last window, even when ROCm keeps prefix_cacheable.
                if window and not isinstance(group, DraftCacheGroup) and extract_layer_index(name) > replay_cut:
                    replay_write_windows[key] = window
                layout_identity[name] = [type(spec).__name__, asdict(spec), group.manager_cls.__name__,
                                         asdict(group.manager_config.params), replicated]
        # dSpark context uses the target auxiliary outputs from the same
        # replay batch. The draft's attention window can be different.
        target_replay_window = min(replay_write_windows.values(), default=0)
        components = []
        for key, layers in layers_by_owner.items():
            group, size, rank, retained, replicated, bounded_replay = key
            components.append(PageComponent(
                group, size, rank, tuple(sorted(layers)), retained, replicated, bounded_replay,
                replay_write_window=(target_replay_window if replicated
                                     else replay_write_windows.get(key, 0)),
            ))
        has_compressor_state = any(
            _is_compressor_pool(group) for group in kv_cache_config.kv_cache_groups
        )
        return cls(namespace, pcp_size, components, layout_identity,
                   has_compressor_state=has_compressor_state)

    def __init__(self, namespace, pcp_size, components, layout_identity, *,
                 has_compressor_state=False):
        self.components = tuple(sorted(components, key=lambda component: (
            component.group_id, component.owner_rank)))
        if not namespace or not self.components or pcp_size < 1:
            raise ValueError('Mooncake L3 requires a namespace and a PCP cache layout')
        component_ids = set()
        block_sizes = {}
        for component in self.components:
            component_id = (component.group_id, component.owner_rank)
            if (component_id in component_ids or component.group_id < 0
                    or not 0 <= component.owner_rank < pcp_size
                    or not component.layer_names or component.block_size < 1):
                raise ValueError('Invalid Mooncake L3 page component')
            component_ids.add(component_id)
            size = block_sizes.setdefault(component.group_id, component.block_size)
            if size != component.block_size:
                raise ValueError('Owners disagree on the logical block size')
        self.block_sizes = block_sizes
        self.main = tuple(c for c in self.components if not c.window_tokens)
        self.windows = tuple(c for c in self.components if c.window_tokens)
        self.replay_component = next((c for c in self.windows if c.replay_write_window), None)
        self.local_window_span = max((c.window_tokens for c in self.windows
                                      if c.replay_write_window and not c.bounded_replay), default=0)
        self.has_compressor_state = has_compressor_state
        self.alignment = math.lcm(*block_sizes.values(), 2 if has_compressor_state else 1)
        schema = [namespace, pcp_size, layout_identity, [
            [c.group_id, c.block_size, c.owner_rank, c.layer_names, c.window_tokens, c.replicated]
            for c in self.components
        ]]
        digest = hashlib.sha256(json.dumps(schema, sort_keys=True, default=str).encode()).hexdigest()
        # Older versions shared pages across different worker replay modes.
        self.key_prefix = f'hcu-dsv41-l3-v5:{digest}'

    def _page_key(self, component, index, block_hashes, hash_block_size, boundary, mode=None):
        prefix = f'{self.key_prefix}:{hash_block_size}:{component.group_id}:{component.owner_rank}'
        if component.replay_write_window:
            snapshot = block_hashes[boundary // hash_block_size - 1].hex()
            return _replay_key(f'{prefix}:window:{snapshot}:{index}', mode)
        last_token = (index + 1) * component.block_size - 1
        hash_index, offset = divmod(last_token, hash_block_size)
        block_hash = block_hashes[hash_index].hex()
        return f'{prefix}:{offset}:{block_hash}'

    def pages(self, block_hashes: list[bytes], hash_block_size: int,
              start: int, stop: int, mode: str | None = None) -> list[StorePage]:
        """Return prefix pages and the SWA window needed at an aligned boundary."""
        if (hash_block_size < 1 or start < 0 or stop < start
                or start % self.alignment or stop % self.alignment
                or stop % hash_block_size or stop > len(block_hashes) * hash_block_size):
            raise ValueError('Unaligned Mooncake L3 prefix range')
        return [
            StorePage(component, index,
                      self._page_key(component, index, block_hashes, hash_block_size, stop, mode))
            for component in self.components
            for index in range(component.first_page(start, stop), stop // component.block_size)
        ]

    def _main_hit(self, store, block_hashes, hash_block_size, start, stop, alignment):
        scanned, batch = start, 1
        while self.main and scanned < stop:
            end = min(stop, (scanned // alignment + batch) * alignment)
            pages = [
                (index * component.block_size,
                 self._page_key(component, index, block_hashes, hash_block_size, end))
                for component in self.main
                for index in range(scanned // component.block_size, end // component.block_size)
            ]
            present = _existing_keys(store, [key for _, key in pages])
            if present is None:
                return None
            missing = min((position for position, key in pages if key not in present), default=end)
            if missing < end:
                return max(start, missing - missing % alignment)
            scanned, batch = end, min(batch * 2, MAX_LOOKUP_BOUNDARIES)
        return stop

    def _main_ceiling(self, store, block_hashes, hash_block_size, checked, stop, alignment):
        # Once the short contiguous probe hits, sample one required main page
        # at exponentially increasing positions. A miss limits the prefix,
        # while a hit here still needs the normal contiguous verification.
        component = self.main[0]
        candidates = []
        distance = 2 * alignment
        while checked + distance < stop:
            candidates.append(checked + distance)
            distance *= 2
        candidates.append(stop)
        keys = [self._page_key(component, boundary // component.block_size - 1,
                               block_hashes, hash_block_size, boundary) for boundary in candidates]
        present = _existing_keys(store, keys)
        if present is None:
            return None
        return next((boundary - alignment for boundary, key in zip(candidates, keys)
                     if key not in present), stop)

    def _window_hit(self, store, block_hashes, hash_block_size, start, stop, alignment):
        # The last page of a replay component is present in every valid
        # snapshot. Probe only that key until a candidate exists. As a real
        # window page, it needs no independent publication or eviction policy.
        anchor = self.replay_component or self.windows[0]
        modes = REPLAY_MODES if self.replay_component else (None,)
        # Prefix-cacheable windows can have GPU-resident pages below start.
        # A replay-dependent window must be restored from a single snapshot.
        minimum = start + max(1, self.local_window_span if start else 0)
        batch = 1
        while stop >= minimum:
            boundaries = range(stop, max(minimum - 1, stop - batch * alignment), -alignment)
            candidates = [
                (boundary, mode, self._page_key(anchor, boundary // anchor.block_size - 1,
                                               block_hashes, hash_block_size, boundary, mode))
                for boundary in boundaries for mode in modes
            ]
            anchors = _existing_keys(store, [key for _, _, key in candidates])
            if anchors is None:
                break
            required = [
                (boundary, mode, [
                    self._page_key(component, index, block_hashes, hash_block_size, boundary, mode)
                    for component in self.windows
                    for index in range(component.first_page(start, boundary),
                                       boundary // component.block_size)
                ])
                for boundary, mode, key in candidates if key in anchors
            ]
            keys = list(dict.fromkeys(key for _, _, window in required for key in window
                                      if key not in anchors))
            present = _existing_keys(store, keys) if keys else set()
            if present is None:
                break
            present.update(anchors)
            for boundary, mode, window in required:
                if all(key in present for key in window):
                    return boundary, mode
            stop = boundaries[-1] - alignment
            batch = min(batch * 2, MAX_WINDOW_PROBE_BOUNDARIES)
        return start, None

    def longest_hit(self, store, block_hashes: list[bytes], hash_block_size: int,
                    start: int, limit: int) -> tuple[int, str | None]:
        alignment = math.lcm(self.alignment, hash_block_size)
        stop = min(limit, len(block_hashes) * hash_block_size)
        stop -= stop % alignment
        if start % self.alignment or stop <= start:
            return start, None
        if not self.windows:
            hit = self._main_hit(store, block_hashes, hash_block_size, start, stop, alignment)
            return (start if hit is None else hit), None

        # Reject cold prefixes or find the end of a short shared prefix
        # before probing window keys out to the full prompt.
        probe_end = min(stop, (start // alignment + INITIAL_MAIN_PROBE_BOUNDARIES) * alignment)
        checked = self._main_hit(store, block_hashes, hash_block_size, start, probe_end, alignment)
        if checked is None or checked <= start:
            return start, None
        if checked < probe_end:
            stop = checked
        elif self.main and stop > checked + alignment:
            stop = self._main_ceiling(store, block_hashes, hash_block_size, checked, stop, alignment)
            if stop is None:
                return start, None
        hit, mode = self._window_hit(store, block_hashes, hash_block_size, start, stop, alignment)
        if hit <= start:
            return start, None
        if hit <= checked:
            return hit, mode
        main_hit = self._main_hit(store, block_hashes, hash_block_size, checked, hit, alignment)
        if main_hit is None:
            return start, None
        if main_hit == hit:
            return hit, mode
        return self._window_hit(store, block_hashes, hash_block_size, start, main_hit, alignment)


class OwnerBuffers:
    """Bind an owner's actual GPU rows to the logical pages in a Store plan.

    The caller owns memory registration and must retain the blocks until each
    transfer completes. A short read is a failed restore even if a key existed.
    """

    def __init__(self, rank, regions, block_counts):
        self.rank = rank
        self.regions = {region.layer_name: region for region in regions}
        self.block_counts = block_counts

    @classmethod
    def register(cls, store, layout, rank, regions, kv_caches):
        """Register GPU allocations once per storage for this owner's L3 pages."""
        names = {name for component in layout.components if component.owner_rank == rank or component.replicated
                 for name in component.layer_names}
        owned = {region.layer_name: region for region in regions if region.layer_name in names}
        if owned.keys() != names:
            raise ValueError('Mooncake L3 owner is missing a persistent KV region')
        allocations = {}
        counts = {}
        for name in sorted(names):
            cache = kv_caches[name]
            storage = cache.untyped_storage()
            allocations[storage.data_ptr()] = storage.nbytes()
            counts[name] = cache.shape[0]
        for address, size in allocations.items():
            if store.register_buffer(address, size) != 0:
                raise RuntimeError('Mooncake L3 could not register the GPU KV allocation')
        return cls(rank, owned.values(), counts)

    def _transfer_buffers(self, pages, block_ids, *, load):
        keys, addresses, sizes = [], [], []
        for page in pages:
            component = page.component
            if component.owner_rank != self.rank and not (load and component.replicated):
                continue
            ids = block_ids[component.group_id]
            if page.index >= len(ids):
                raise ValueError('Mooncake L3 page is missing its allocated block')
            block_id = ids[page.index]
            regions = [self.regions[name] for name in component.layer_names]
            for region in regions:
                if not 0 < block_id < self.block_counts[region.layer_name]:
                    raise ValueError('Mooncake L3 cannot transfer a null or out-of-range block')
            keys.append(page.key)
            addresses.append([region.base_addr + block_id * region.block_len for region in regions])
            sizes.append([region.kv_block_len for region in regions])
        return keys, addresses, sizes

    def load(self, store, pages, block_ids):
        keys, addresses, sizes = self._transfer_buffers(pages, block_ids, load=True)
        if not keys:
            return True
        result = store.batch_get_into_multi_buffers(keys, addresses, sizes)
        return isinstance(result, (list, tuple)) and list(result) == [sum(row) for row in sizes]

    def save(self, store, pages, block_ids, replicate_config):
        keys, addresses, sizes = self._transfer_buffers(pages, block_ids, load=False)
        if not keys:
            return True
        result = store.batch_put_from_multi_buffers(keys, addresses, sizes, replicate_config)
        return isinstance(result, (list, tuple)) and list(result) == [0] * len(keys)


@dataclass(frozen=True)
class TransferJob:
    pages: list[StorePage]
    block_ids: tuple[list[int], ...]
    wait_for_pd: bool = False
    snapshot_end: int = 0

    def for_replay_mode(self, mode):
        pages = []
        for page in self.pages:
            if not page.component.replay_write_window:
                pages.append(page)
            elif mode is not None:
                pages.append(replace(page, key=_replay_key(page.key, mode)))
        return replace(self, pages=pages)


class SchedulerStore:
    def __init__(self, layout, hash_block_size, store, *, keep_prompt_rows=False):
        self.layout = layout
        self.hash_block_size = hash_block_size
        self.store = store
        self.keep_prompt_rows = keep_prompt_rows
        self.last_forward = {}
        self.hits = {}
        self.failed = set()
        self.pending_loads: dict[str, int | None] = {}
        self.loads = {}
        self.saves = {}

    def lookup(self, request, local_tokens):
        req_id = request.request_id
        self.hits.pop(req_id, None)
        if request.skip_reading_external_kv or req_id in self.failed:
            return 0, False
        prompt_end = request.num_prompt_tokens
        limit = prompt_end - 1
        # A CR2 ring is not persisted. Starting at N-1 would close a pair
        # with its first raw row missing from the new request's ring.
        if (not self.layout.has_compressor_state
                and prompt_end % self.layout.alignment == 0
                and prompt_end % self.hash_block_size == 0
                and all(not component.window_tokens
                        or component.first_page(0, prompt_end - 1)
                        == component.first_page(0, prompt_end)
                        for component in self.layout.components)):
            limit = prompt_end
        try:
            hit, mode = self.layout.longest_hit(self.store, request.block_hashes,
                                                self.hash_block_size, local_tokens, limit)
        except Exception:
            logger.warning('Mooncake L3 lookup failed for %s', req_id, exc_info=True)
            return 0, False
        computed = min(hit, prompt_end - 1)
        if computed <= local_tokens:
            return 0, False
        self.hits[req_id] = (local_tokens, computed, hit, mode)
        return computed - local_tokens, True

    def load_after_alloc(self, request, blocks, num_external_tokens):
        match = self.hits.pop(request.request_id, None)
        if match is None or num_external_tokens <= 0:
            return
        start, computed, hit, mode = match
        # A scheduler-side cap may shorten a match. The window at a different
        # boundary was not validated; let the async failure path recompute.
        pages = (self.layout.pages(request.block_hashes, self.hash_block_size, start, hit, mode)
                 if start + num_external_tokens == computed else [])
        self.pending_loads[request.request_id] = num_external_tokens
        self.loads[request.request_id] = TransferJob(pages, blocks.get_block_ids())

    def save_finished(self, request, block_ids, wait_for_pd):
        forward = self.last_forward.pop(request.request_id, None)
        computed = request.num_computed_tokens - getattr(request, 'num_in_flight_tokens', 0)
        stop = min(computed, request.num_prompt_tokens,
                   len(request.block_hashes) * self.hash_block_size)
        stop -= stop % math.lcm(self.layout.alignment, self.hash_block_size)
        if stop <= 0:
            return False
        params = getattr(request, 'sampling_params', None)
        keeps_rows = (self.keep_prompt_rows
                     or getattr(params, 'prompt_logprobs', None) is not None
                     or getattr(params, 'prompt_logprob_token_ids', None) is not None)
        # Even identical replay modes can inherit different late-layer history
        # from earlier chunks. Only a fresh, complete forward can publish a
        # reusable window. Workers still have to confirm its actual mode.
        publishes_window = (self.layout.replay_component is not None and not keeps_rows
                            and forward == (0, stop) and stop == computed)
        pages = []
        for page in self.layout.pages(request.block_hashes, self.hash_block_size, 0, stop):
            component = page.component
            ids = block_ids[component.group_id]
            if page.index >= len(ids) or ids[page.index] == 0:
                continue
            window = component.replay_write_window
            if window:
                if (not publishes_window
                        or component.first_page(0, stop) * component.block_size < stop - window):
                    continue
            pages.append(page)
        if not pages:
            return False
        self.saves[request.request_id] = TransferJob(
            pages, block_ids, wait_for_pd, snapshot_end=stop if publishes_window else 0)
        return True

    def update_load_results(self, results):
        failed = results.failed_recving or ()
        self.failed.update(req_id for req_id in failed
                           if self.pending_loads.get(req_id) is not None)
        for req_id in results.finished_recving or ():
            tokens = self.pending_loads.pop(req_id, None)
            if tokens is not None and req_id not in self.failed:
                logger.info('Mooncake L3 restored %d prefix tokens for %s', tokens, req_id)

    def finish_request(self, request, block_ids, wait_for_pd, *, save):
        """Keep blocks leased through a pending read or a finished request's save."""
        request_id = request.request_id
        self.hits.pop(request_id, None)
        self.failed.discard(request_id)
        if request_id in self.pending_loads:
            # Retain the lease but drop restore-reporting state.
            self.pending_loads[request_id] = None
            self.last_forward.pop(request_id, None)
            return True
        if save:
            return self.save_finished(request, block_ids, wait_for_pd)
        self.last_forward.pop(request_id, None)
        return False

    def record_scheduled_forward(self, output):
        for request_id in output.preempted_req_ids or ():
            self.last_forward.pop(request_id, None)
        cached = output.scheduled_cached_reqs
        for request_id, start in chain(
            ((req.req_id, req.num_computed_tokens) for req in output.scheduled_new_reqs),
            zip(cached.req_ids, cached.num_computed_tokens),
        ):
            self.last_forward[request_id] = (start, start + output.num_scheduled_tokens[request_id])

    def add_metadata(self, metadata):
        metadata.hcu_l3_loads, self.loads = self.loads, {}
        metadata.hcu_l3_saves, self.saves = self.saves, {}

    def close(self):
        self.store.close()


class WorkerStore:
    """Keep cached pages pinned until both the Store and P/D have finished."""

    def __init__(self, store, owner, replicate_config):
        self.store = store
        self.owner = owner
        self.replicate_config = replicate_config
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dsv41-l3')
        self.loads = {}
        self.saves = {}
        self.pd_finished = set()
        self.replay_modes = {}

    def record_forward(self, output, replay_mode):
        for request_id in chain(output.finished_req_ids, output.preempted_req_ids or (),
                                output.num_scheduled_tokens):
            self.replay_modes.pop(request_id, None)
        if replay_mode is None:
            return
        for req in output.scheduled_new_reqs:
            if req.num_computed_tokens == 0 and req.replay_start == 0:
                self.replay_modes[req.req_id] = (output.num_scheduled_tokens[req.req_id], replay_mode)

    def _transfer(self, request_id, job, ready, load):
        try:
            if not job.pages:
                return False
            ready.synchronize()
            if load:
                success = self.owner.load(self.store, job.pages, job.block_ids)
            else:
                success = self.owner.save(self.store, job.pages, job.block_ids,
                                          self.replicate_config)
            if not success:
                logger.warning('Mooncake L3 %s incomplete for %s', 'load' if load else 'save',
                               request_id)
            return success
        except Exception:
            logger.warning('Mooncake L3 %s failed for %s', 'load' if load else 'save',
                           request_id, exc_info=True)
            return False

    def submit(self, loads, saves, ready):
        for request_id, job in loads.items():
            self.loads[request_id] = self.executor.submit(self._transfer, request_id, job, ready, True)
        for request_id, job in saves.items():
            end, mode = self.replay_modes.pop(request_id, (0, None))
            if job.snapshot_end:
                job = job.for_replay_mode(mode if end == job.snapshot_end else None)
            future = self.executor.submit(self._transfer, request_id, job, ready, False)
            self.saves[request_id] = (future, job.wait_for_pd)

    def collect(self, results):
        for request_id, future in list(self.loads.items()):
            if future.done():
                results.finished_recving.add(request_id)
                if not future.result():
                    results.failed_recving.add(request_id)
                del self.loads[request_id]
        for request_id, (future, wait_for_pd) in list(self.saves.items()):
            if request_id in results.finished_sending:
                self.pd_finished.add(request_id)
                results.finished_sending.remove(request_id)
            if future.done():
                if not wait_for_pd or request_id in self.pd_finished:
                    results.finished_sending.add(request_id)
                    self.pd_finished.discard(request_id)
                del self.saves[request_id]
        return results

    def close(self):
        self.executor.shutdown(wait=True)
        self.store.close()
