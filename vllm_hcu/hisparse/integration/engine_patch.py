# SPDX-License-Identifier: Apache-2.0
"""Connector-invoked glue for the installed wheel's SchedulerOutput contract.

The wheel metadata callback cannot cancel a running forward. begin_step returns
an explicit decision for a plugin caller to obey; no scheduler fields are edited.
Missing real indexer input fails closed. This module installs no monkeypatches.
"""
from dataclasses import replace

from ..decode_step import residency_enabled
from ..engine_glue import EngineSubmission
from ..engine_hooks import SchedulerEngineHooks, request_id
from ..submission import Deferred


def resident_group_binding(config):
    """Project hybrid wheel block tables onto non-draft sparse MLA groups."""
    indices=[]; layers={}; sizes=set()
    def mla(spec):
        return (getattr(spec,'cache_dtype_str',None) == 'fp8_ds_mla'
                or any(c.__name__ in ('MLAAttentionSpec','SlidingWindowMLASpec') for c in type(spec).__mro__))
    for index,group in enumerate(getattr(config,'kv_cache_groups',())):
        spec=group.kv_cache_spec
        per_layer=getattr(spec,'kv_cache_specs',None)
        if per_layer is not None:
            # Worker specs retain dtype; indexer caches are MLA specs too.
            selected=[n for n in group.layer_names
                      if getattr(per_layer.get(n),'cache_dtype_str',None)=='fp8_ds_mla'
                      or (mla(per_layer.get(n)) and '.indexer.' not in n
                          and not getattr(group,'is_eagle_group',False))]
        elif mla(spec):
            # Scheduler merges uniform specs, erasing per-layer dtype/geometry.
            # The native sparse target registration ends in .attn; draft's
            # self_attn and indexer.k_cache are separate cache registrations.
            selected=[n for n in group.layer_names if '.indexer.' not in n
                      and (not getattr(group,'is_eagle_group',False) or n.endswith('.attn'))]
        else:
            selected=[]
        if not selected: continue
        target=len(indices);indices.append(index)
        for name in selected:
            layers[name]=target
            sizes.add((per_layer[name] if per_layer is not None else spec).block_size)
    if not indices:
        import logging
        logging.getLogger(__name__).warning('HiSparse no MLA binding: %s', [(i,[(n,type(getattr(g.kv_cache_spec,"kv_cache_specs",{}).get(n,g.kv_cache_spec)).__name__,getattr(getattr(g.kv_cache_spec,"kv_cache_specs",{}).get(n,g.kv_cache_spec),"cache_dtype_str",None)) for n in g.layer_names]) for i,g in enumerate(getattr(config,'kv_cache_groups',()))])
        return None
    if len(sizes)!=1: raise ValueError('sparse MLA groups require the same scheduler page size')
    return tuple(indices),layers,sizes.pop()


class EngineIntegration(SchedulerEngineHooks):
    def __init__(self, coordinator, *, lifecycle=None):
        super().__init__(coordinator, lifecycle=lifecycle)
        self.block_ids = {}
        self._next_input = None
        self._required = {}
        self.runtime_state = None
        self.engine_group_indices = None

    def on_new_request(self, request):
        if residency_enabled():
            # Admission is allocation's responsibility, as in the wheel API.
            request_id(request)

    def admit(self, request, blocks=None, num_external_tokens=0):
        if not residency_enabled():
            return
        # Preserve the explicitly initialized synthetic M1-M5 protocol.
        if hasattr(request, 'hisparse_num_pages'):
            return super().admit(request, blocks, num_external_tokens)
        if num_external_tokens < 0:
            raise ValueError('external token count must be non-negative')
        rid = request_id(request)
        if blocks is not None:
            self.block_ids[rid] = self._snapshot(blocks.get_block_ids())
        # Allocated but uncomputed lookahead blocks are not initialized KV.
        tokens = request.num_computed_tokens + num_external_tokens
        count = (tokens + self.coordinator.block_size - 1) // self.coordinator.block_size
        old = self.coordinator.planners.get(rid)
        self.coordinator.register_request(rid, max(count, len(old.tracker.pages) if old else 0))
        if blocks is not None and num_external_tokens == 0:
            from .manager_patch import bind_resident_blocks
            bind_resident_blocks(self.coordinator, rid, self.block_ids[rid])
        self.lifecycle.statuses[rid] = 'active'

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.admit(request, blocks, num_external_tokens)

    def _snapshot(self, groups):
        if self.engine_group_indices is not None and groups is not None:
            if max(self.engine_group_indices) >= len(groups):
                raise ValueError('hybrid block table omits a selected MLA group')
            groups=tuple(groups[i] for i in self.engine_group_indices)
        if groups is None or len(groups) != self.coordinator.num_resident_groups:
            raise ValueError('block IDs require one list per resident group')
        result = tuple(tuple(group) for group in groups)
        if any(not isinstance(b, int) or isinstance(b, bool) or b < 0 for group in result for b in group):
            raise ValueError('invalid block IDs')
        return result

    def set_step_input(self, submission: EngineSubmission):
        """Submit the actual indexer/tail result explicitly; never synthesize top-k."""
        if not residency_enabled():
            return
        if not isinstance(submission, EngineSubmission):
            raise TypeError('step input must be EngineSubmission')
        from ..device_adapter import DeviceTensorPolicy
        for name in ('batch_topk_indices', 'req_id_per_token', 'block_table', 'seq_lens'):
            tensor = getattr(submission, name)
            if tensor is not None:
                DeviceTensorPolicy.require_cpu(tensor, name)
        if self._next_input is not None:
            raise RuntimeError('a step input is already pending')
        self._next_input = submission

    def _defer(self, reason, request_ids, metadata=None):
        if metadata is None:
            from ..connector_meta import HiSparseConnectorMetadata
            metadata = HiSparseConnectorMetadata.empty()
            metadata.blocked_pages = {rid: () for rid in request_ids}
        # Native GPU top-k is produced DURING the layer forward. Missing it at
        # schedule time is not an outstanding transfer. The synchronous paged
        # kernel boundary owns the readiness barrier for this explicit mode.
        import os
        if reason == 'topk_unavailable' and os.environ.get('VLLM_HCU_HISPARSE_DEVICE') == '1':
            from ..engine_glue import EngineStep
            if any(self.coordinator.planners[rid].pending for rid in request_ids):
                reason='transfers_pending'
            else:
                metadata.blocked_pages={}
                metadata.late_topk=True
                self.last_result=EngineStep(True,metadata,EngineSubmission(),kind='late_topk')
                return self.last_result
        self.last_result = Deferred(reason, tuple(sorted(request_ids)), metadata)
        self.blocked_steps += 1
        return self.last_result

    def begin_step(self, scheduler_output):
        if not residency_enabled():
            return self.lifecycle.submit(scheduler_output)
        active = self.lifecycle.active
        finished = set(scheduler_output.finished_req_ids)
        preempted = set(scheduler_output.preempted_req_ids or ()) - finished
        if active is not None and not active.finished and not (finished or preempted):
            return self._defer('step_running', scheduler_output.num_scheduled_tokens)
        # Consume only the wheel fields used by this adapter. Cached block lists
        # are deltas, except resumed requests replace their old tables.
        snapshots = dict(self.block_ids)
        counts = {}
        for new in scheduler_output.scheduled_new_reqs:
            snapshots[new.req_id] = self._snapshot(new.block_ids)
            counts[new.req_id] = new.num_computed_tokens
        cached = scheduler_output.scheduled_cached_reqs
        n = len(cached.req_ids)
        if len(cached.new_block_ids) != n or len(cached.num_computed_tokens) != n:
            raise ValueError('cached request vectors have inconsistent lengths')
        for rid, delta, computed in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens):
            if rid in counts:
                raise ValueError('request is both new and cached')
            if delta is not None:
                delta = self._snapshot(delta)
                if rid in cached.resumed_req_ids:
                    snapshots[rid] = delta
                else:
                    previous = snapshots.get(rid, ((),) * self.coordinator.num_resident_groups)
                    snapshots[rid] = tuple(a + b for a, b in zip(previous, delta))
            counts[rid] = computed
        if any(not isinstance(n, int) or n < 0 for n in counts.values()):
            raise ValueError('invalid computed token count')
        stopping = finished | preempted
        for rid in stopping:
            self._required.pop(rid, None)
        for rid, computed in counts.items():
            if rid in stopping:
                continue
            old = self.coordinator.planners.get(rid)
            count = (computed + self.coordinator.block_size - 1) // self.coordinator.block_size
            self.coordinator.register_request(rid, max(count, len(old.tracker.pages) if old else 0))
            self.lifecycle.statuses[rid] = 'active'
        self.block_ids = {rid: ids for rid, ids in snapshots.items() if rid not in stopping}
        submission = self._next_input
        if submission is None:
            submission = getattr(scheduler_output, 'hisparse_lifecycle', None)
        if submission is None:
            indices = getattr(scheduler_output, 'hisparse_step_topk_indices', None)
            if indices is not None:
                submission = EngineSubmission(topk_indices=indices,
                    written_tail_pages=getattr(scheduler_output, 'hisparse_written_tail_pages', None) or {})
        scheduled = {r for r, n in scheduler_output.num_scheduled_tokens.items() if n > 0}
        if submission is None and scheduled:
            metadata = None
            if stopping:
                stopped = self.lifecycle.submit(EngineSubmission(finished_requests=tuple(finished),
                                                                preempted_requests=tuple(preempted)))
                self.lifecycle.finish()
                metadata = stopped.metadata
                metadata.blocked_pages = dict(metadata.blocked_pages, **{rid: () for rid in scheduled})
            return self._defer('topk_unavailable', scheduled, metadata)
        submission = submission or EngineSubmission()
        selected = (set(submission.request_ids) if submission.batch_topk_indices is not None
                    else set(submission.topk_indices)) | set(submission.prefill_seq_lens or {})
        if selected != scheduled:
            raise ValueError('explicit step request IDs disagree with scheduled requests')
        if selected & stopping:
            raise ValueError('a stopped request cannot also be scheduled')
        if any(self.coordinator.planners[rid].pending for rid in selected):
            # Keep pending requirements and commands; a second plan must not
            # replace them with a different working set while transfers run.
            self._next_input = None
            metadata = None
            if stopping:
                stopped = self.lifecycle.submit(EngineSubmission(finished_requests=tuple(finished),
                                                                preempted_requests=tuple(preempted)))
                self.lifecycle.finish()
                metadata = stopped.metadata
                metadata.blocked_pages = dict(metadata.blocked_pages, **{rid: () for rid in selected})
            return self._defer('transfers_pending', selected, metadata)
        for rid in selected:
            planner = self.coordinator.planners[rid]
            owner, pages = self._required.get(rid, (None, ()))
            if owner is planner:
                from ..residency import PageState
                previous = {p for p in pages if planner.tracker.pages[p].state is not PageState.RESIDENT}
                if submission.batch_topk_indices is not None:
                    row = submission.request_ids.index(rid)
                    indices = submission.batch_topk_indices[submission.req_id_per_token == row]
                else:
                    indices = submission.topk_indices.get(rid, ())
                required = set(planner.needed_pages(indices))
                required.update(submission.written_tail_pages.get(rid, ()))
                if submission.prefill_seq_lens is not None:
                    count = (submission.prefill_seq_lens[rid] + self.coordinator.block_size - 1) // self.coordinator.block_size
                    required.update(range(count))
                if previous - required:
                    self._next_input = None
                    return self._defer('blocked_pages', (rid,))
        submission = replace(submission,
            finished_requests=tuple(sorted(set(submission.finished_requests) | finished)),
            preempted_requests=tuple(sorted((set(submission.preempted_requests) | preempted) - finished)))
        self.last_result = self.lifecycle.submit(submission)
        self._next_input = None
        for rid in selected:
            pages = self.last_result.metadata.blocked_pages.get(rid)
            if pages:
                self._required[rid] = self.coordinator.planners[rid], pages
            else:
                self._required.pop(rid, None)
        self.blocked_steps += int(not self.last_result.can_schedule)
        return self.last_result

    def publish_runtime(self, metadata):
        if not residency_enabled():
            return metadata
        from .runtime_state import RuntimeState
        c = self.coordinator
        rows = max(1, len(c.planners))
        pages = max((len(p.tracker.pages) for p in c.planners.values()), default=0)
        if (self.runtime_state is None or self.runtime_state.capacity < rows
                or self.runtime_state.max_pages < pages):
            self.runtime_state = RuntimeState(num_resident_groups=c.num_resident_groups,
                max_num_reqs=rows, max_pages=pages, block_size=c.block_size)
        self.runtime_state.sync(c)
        metadata.runtime_state = self.runtime_state.snapshot()
        return metadata

    def prepare(self, scheduler_output):
        if residency_enabled() and hasattr(scheduler_output, 'scheduled_new_reqs'):
            return self.begin_step(scheduler_output)
        return super().prepare(scheduler_output)

    def finish_step(self, *, failed=False):
        return self.finish(failed=failed)

    def free(self, rid):
        if residency_enabled():
            super().free(rid)
            self.block_ids.pop(rid, None)
            self._required.pop(rid, None)
            if self.runtime_state is not None:
                self.runtime_state.sync(self.coordinator)

    def request_finished(self, request, block_ids):
        if residency_enabled():
            self.free(request_id(request))
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return self.request_finished(request, block_ids)
