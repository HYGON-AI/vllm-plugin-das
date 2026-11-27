# SPDX-License-Identifier: Apache-2.0
"""[T] Persistent request rows and batch indirection, matching upstream runtime.

Residency is [resident_groups, state_rows, pages], int32, with block 0 meaning
HOST. Host slots use -1 for absent and permit slot 0. Exporting an upstream
null-zero source table requires an explicit extra null page in its host backing.
"""
from dataclasses import dataclass
import heapq
from itertools import count

_GENERATIONS = count(1)

import torch

from ..device_adapter import integer_tensor, _positive, DeviceTensorPolicy


@dataclass(frozen=True)
class RuntimeSnapshot:
    request_ids: tuple[str, ...]
    request_state_indices: torch.Tensor
    residency: torch.Tensor
    host_block_ids: torch.Tensor
    host_row_ids: torch.Tensor
    block_size: int
    state_generations: torch.Tensor | None = None

    def validate(self):
        for name in ('request_state_indices', 'residency', 'host_block_ids', 'host_row_ids'):
            integer_tensor(getattr(self, name), name)
        g, states, pages = self.residency.shape
        if (g < 1 or self.block_size < 1 or self.host_block_ids.shape != (states, pages)
                or self.host_row_ids.shape != (states, pages * self.block_size)
                or self.request_state_indices.shape != (len(self.request_ids),)
                or len(set(self.request_ids)) != len(self.request_ids)):
            raise ValueError('inconsistent runtime snapshot geometry')
        if self.state_generations is not None:
            integer_tensor(self.state_generations, 'state generations')
            if self.state_generations.shape != (states,) or bool((self.state_generations < 0).any()):
                raise ValueError('invalid state generations')
        indices = self.request_state_indices
        if bool(((indices < 0) | (indices >= states)).any()) or indices.unique().numel() != indices.numel():
            raise ValueError('invalid or aliased request state indices')
        if bool((self.residency < 0).any()) or bool((self.host_block_ids < -1).any()):
            raise ValueError('invalid runtime block IDs')
        owned = self.host_block_ids[self.host_block_ids >= 0]
        if owned.unique().numel() != owned.numel():
            raise ValueError('host slot has multiple logical owners')
        offsets = torch.arange(self.block_size)
        expected = self.host_block_ids.long()[..., None] * self.block_size + offsets
        expected[self.host_block_ids < 0] = -1
        if not torch.equal(expected.flatten(1), self.host_row_ids):
            raise ValueError('host rows disagree with host slots')
        return self


class RuntimeState:
    def __init__(self, *, num_resident_groups, max_num_reqs, max_pages, block_size):
        groups = _positive(num_resident_groups, 'groups')
        self.capacity = _positive(max_num_reqs, 'state rows')
        self.max_pages = _positive(max_pages, 'pages', zero=True)
        self.block_size = _positive(block_size, 'block size')
        self.residency = torch.zeros(groups, self.capacity, max_pages, dtype=torch.int32)
        self.host_block_ids = torch.full((self.capacity, max_pages), -1, dtype=torch.int64)
        self.host_row_ids = torch.full((self.capacity, max_pages * block_size), -1, dtype=torch.int64)
        self.request_state_indices = torch.full((self.capacity,), -1, dtype=torch.int32)
        self.state_generations = torch.zeros(self.capacity, dtype=torch.int64)
        self.rows = {}
        self._free = list(range(self.capacity))

    def admit(self, rid):
        if not isinstance(rid, str) or not rid:
            raise ValueError('invalid request ID')
        if rid not in self.rows:
            if not self._free:
                raise ValueError('runtime state rows exhausted')
            self.rows[rid] = heapq.heappop(self._free)
            self.state_generations[self.rows[rid]] = next(_GENERATIONS)
        return self.rows[rid]

    def free(self, rid):
        row = self.rows.pop(rid, None)
        if row is not None:
            self.residency[:, row].zero_()
            self.host_block_ids[row].fill_(-1)
            self.host_row_ids[row].fill_(-1)
            self.request_state_indices[self.request_state_indices == row] = -1
            heapq.heappush(self._free, row)

    def bind_requests(self, request_ids):
        ids = tuple(request_ids)
        if len(set(ids)) != len(ids) or len(ids) > self.capacity or any(r not in self.rows for r in ids):
            raise ValueError('invalid runtime batch request IDs')
        self.request_state_indices.fill_(-1)
        self.request_state_indices[:len(ids)] = torch.tensor([self.rows[r] for r in ids], dtype=torch.int32)
        return self.request_state_indices

    def update(self, updates, request_ids):
        """Apply all updates atomically; batch rows are distinct from state rows."""
        ids = tuple(request_ids)
        if len(set(ids)) != len(ids) or any(r not in self.rows for r in ids):
            raise ValueError('invalid update request IDs')
        writes = []
        for rid, update in updates.items():
            if rid not in ids or len(update.block_ids) != self.residency.shape[0]:
                raise ValueError('update request/group mismatch')
            if len(set(update.pages)) != len(update.pages):
                raise ValueError('duplicate update pages')
            if any(not isinstance(p, int) or not 0 <= p < self.max_pages for p in update.pages):
                raise ValueError('update page out of range')
            for group, blocks in enumerate(update.block_ids):
                if len(blocks) != len(update.pages) or any(not isinstance(b, int) or not 0 <= b <= 2**31-1 for b in blocks):
                    raise ValueError('invalid residency block IDs')
                writes.append((group, self.rows[rid], update.pages, blocks))
        for group, row, pages, blocks in writes:
            self.residency[group, row, pages] = torch.tensor(blocks, dtype=torch.int32)

    def sync(self, coordinator):
        """Snapshot coordinator ownership after acknowledgements, never before."""
        ids = tuple(sorted(coordinator.planners))
        if (len(ids) > self.capacity or coordinator.num_resident_groups != self.residency.shape[0]
                or coordinator.block_size != self.block_size
                or any(len(p.tracker.pages) > self.max_pages for p in coordinator.planners.values())):
            raise ValueError('coordinator exceeds runtime geometry')
        for rid in tuple(self.rows):
            if rid not in coordinator.planners:
                self.free(rid)
        for rid in ids:
            row = self.admit(rid)
            planner = coordinator.planners[rid]
            slots = [coordinator.manager.host.page_to_slot[rid, p] for p in sorted(planner.tracker.pages)]
            self.host_block_ids[row].fill_(-1)
            self.host_block_ids[row, :len(slots)] = torch.tensor(slots)
            encoded = self.host_block_ids[row, :, None] * self.block_size + torch.arange(self.block_size)
            encoded[self.host_block_ids[row] < 0] = -1
            self.host_row_ids[row].copy_(encoded.flatten())
        self.update({rid: coordinator.planners[rid].residency_update() for rid in ids}, ids)
        self.bind_requests(ids)
        return self

    def snapshot(self, request_ids=None):
        ids = tuple(sorted(self.rows)) if request_ids is None else tuple(request_ids)
        self.bind_requests(ids)
        return RuntimeSnapshot(ids, self.request_state_indices[:len(ids)].clone(),
            self.residency.clone(), self.host_block_ids.clone(), self.host_row_ids.clone(), self.block_size,
            self.state_generations.clone()).validate()

    def source_block_table(self, request_ids):
        """Upstream null-zero table, paired ONLY with host_rows_with_null()."""
        self.bind_requests(request_ids)
        return self.host_block_ids[[self.rows[r] for r in request_ids]] + 1

    def host_rows_with_null(self, host_rows):
        DeviceTensorPolicy.require_cpu(host_rows, 'host rows')
        if host_rows.ndim != 2:
            raise ValueError('host rows must be two-dimensional')
        return torch.cat((torch.zeros(self.block_size, host_rows.shape[1], dtype=host_rows.dtype), host_rows))


class HotIndexGroup:
    """[T] Shared leader/follower hot state and compact swap plans on CPU.

    [D] UNTESTED ON DEVICE. Device invocation remains behind DeviceTensorPolicy;
    the standalone Triton operators provide the device implementations.
    """
    def __init__(self, *, num_groups, state_rows, region_stride, max_query_rows, top_k):
        g=_positive(num_groups,'groups'); s=_positive(state_rows,'state rows')
        r=_positive(region_stride,'region stride'); n=_positive(max_query_rows,'query rows')
        k=_positive(top_k,'top-k')
        if r>32767: raise ValueError('hot slots exceed int16 LRU range')
        self.device_global_indices=torch.full((g,s,r),-1,dtype=torch.int32)
        self.lru_slots=torch.arange(r,dtype=torch.int16).repeat(g,s,1)
        self.stats=torch.zeros(g,2,dtype=torch.uint64)
        self.outputs=torch.full((g,n,k),-1,dtype=torch.int32)
        self.attention_indices=torch.full_like(self.outputs,-1)
        self.swap_host_rows=torch.full_like(self.outputs,-1)
        self.swap_hot_rows=torch.full_like(self.outputs,-1)
        self.swap_counts=torch.zeros(g,n,dtype=torch.int32)
        self.valid_counts=torch.zeros_like(self.swap_counts)
        self._owners = {}
        self._bound = False

    def bind(self, snapshot):
        """Reset stale tags on free/reuse, including readmission of the same ID."""
        snapshot.validate()
        if snapshot.residency.shape[0] != self.device_global_indices.shape[0]:
            raise ValueError('hot group count disagrees with runtime snapshot')
        owners = {}
        for rid, row in zip(snapshot.request_ids, snapshot.request_state_indices.tolist()):
            if row >= self.device_global_indices.shape[1]:
                raise ValueError('hot state-row capacity exceeded')
            generation = int(snapshot.state_generations[row]) if snapshot.state_generations is not None else None
            owners[row] = rid, generation
        for row in self._owners.keys() | owners.keys():
            if self._owners.get(row) != owners.get(row):
                self.device_global_indices[:, row].fill_(-1)
                self.lru_slots[:, row] = torch.arange(self.lru_slots.shape[-1],dtype=torch.int16)
        self._owners = owners
        self._bound = True
        return snapshot.request_state_indices

    def resolve(self, group, host_cache, hot_view, hot_block_table, logical_indices,
                request_state_indices, req_id_per_token, source_block_table, *,
                source_block_size, resident_block_table=None, resident_block_size=0,
                num_valid_rows=None):
        from ..triton import get_impl
        if not self._bound:
            raise ValueError('bind runtime snapshot before resolving hot rows')
        DeviceTensorPolicy.require_cpu(logical_indices,'logical indices')
        DeviceTensorPolicy.require_cpu(hot_view.cache,'hot cache')
        if not 0<=group<self.outputs.shape[0] or logical_indices.shape[1]!=self.outputs.shape[2]:
            raise ValueError('hot group/top-k mismatch')
        n=logical_indices.shape[0]
        if n>self.outputs.shape[1]: raise ValueError('hot query capacity exceeded')
        out=self.outputs[group,:n]; att=self.attention_indices[group,:n]
        get_impl('resolve_residency')(host_cache,hot_view.cache,hot_block_table,logical_indices,out,
            self.device_global_indices[group],self.lru_slots[group],request_state_indices,
            self.device_global_indices.shape[-1],self.device_global_indices.shape[-1],self.stats[group],
            att,hot_view.attention_block_stride,req_id_per_token,source_block_table,source_block_size,
            self.valid_counts[group,:n],self.swap_host_rows[group,:n],self.swap_hot_rows[group,:n],
            self.swap_counts[group,:n],resident_block_table,resident_block_size,num_valid_rows)
        return att,self.valid_counts[group,:n]

    def gather(self, group, host_cache, hot_view, num_query_rows):
        from ..triton import get_impl
        get_impl('gather_compact')(host_cache,hot_view.cache,self.swap_host_rows[group,:num_query_rows],
            self.swap_hot_rows[group,:num_query_rows],self.swap_counts[group,:num_query_rows])
        return hot_view.attention_cache

    def invalidate(self, request_state_indices, req_id_per_token, written_slots):
        from ..triton import get_impl
        get_impl('invalidate_written_slots')(self.device_global_indices,request_state_indices,
            req_id_per_token,written_slots,self.device_global_indices.shape[1],self.device_global_indices.shape[2])
