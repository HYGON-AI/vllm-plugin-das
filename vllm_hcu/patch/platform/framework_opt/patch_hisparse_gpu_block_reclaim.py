# SPDX-License-Identifier: Apache-2.0
"""Explicit per-scheduler binding; never installed by ordinary residency=1.

V1 CPU-tested bridge. V2/async/graph driver integration is deliberately refused
until its worker table publication and forward gating contracts are supplied.
"""
import functools
import importlib
import inspect

from ._common import PatchCompatibilityError, load_exact_module, require_callable, require_class

TARGET_MODULE = 'vllm.v1.core.sched.scheduler'
PATCH_ID = 'platform.framework_opt.hisparse_gpu_block_reclaim'
TARGETS = (f'{TARGET_MODULE}.Scheduler.__init__',)
_MARKER = '_hcu_hisparse_reclaim_installed'


def bind_scheduler(scheduler, connector, *, group_indices, publish, required_pages):
    """Install the smallest synchronous scheduler adapters on an owned instance.

    required_pages() supplies the actual top-k + written-tail union, after the
    existing transfer-only prepare/finish driver has restored it. Neither a
    null sentinel nor the KV-load-error callback may substitute for this gate.
    """
    marker = '_hcu_hisparse_reclaim_binding'
    previous = getattr(scheduler, marker, None)
    if previous is not None:
        if previous is not connector:
            raise PatchCompatibilityError('scheduler already has another reclaimer')
        return False
    if (scheduler.scheduler_config.async_scheduling
            or scheduler.use_v2_model_runner):
        raise PatchCompatibilityError('reclaim scheduler bridge requires synchronous V1 runner')
    model_config = getattr(getattr(scheduler, 'vllm_config', None), 'model_config', None)
    if not getattr(model_config, 'enforce_eager', False):
        raise PatchCompatibilityError('reclaim scheduler bridge requires enforce_eager')
    if not callable(required_pages) or not callable(publish):
        raise PatchCompatibilityError('explicit top-k gate and worker publisher are required')
    schedule = require_callable(scheduler, 'schedule', 'Scheduler.schedule')
    cached = require_callable(scheduler, '_make_cached_request_data', 'Scheduler._make_cached_request_data')
    preempt = require_callable(scheduler, '_preempt_request', 'Scheduler._preempt_request')

    def quiescent():
        return (not getattr(scheduler, 'deferred_frees', ())
                and all(getattr(r, 'num_in_flight_tokens', 0) == 0
                        for r in scheduler.requests.values()))

    # Pool is injected by the existing connector callback, never looked up
    # through a global allocator or a worker-local mirror.
    connector.bind_gpu_block_manager(scheduler.kv_cache_manager,
        group_indices=group_indices, publish=publish, quiescent=quiescent)
    reclaimer = connector.gpu_block_reclaimer

    @functools.wraps(schedule)
    def guarded_schedule(*args, **kwargs):
        reclaimer._boundary()
        reclaimer.drain_completed()
        required = required_pages()
        if required is None:
            raise PatchCompatibilityError('actual top-k is unavailable; run transfer-only preparation')
        for rid, pages in required.items():
            reclaimer.require_resident(rid, pages)
        result = schedule(*args, **kwargs)
        for rid, count in result.num_scheduled_tokens.items():
            if count and rid in reclaimer.coordinator.planners and rid not in required:
                raise PatchCompatibilityError('scheduled request is missing its top-k/tail gate')
        metadata = getattr(result, 'kv_connector_metadata', None)
        if metadata is not None and not metadata.can_schedule:
            raise PatchCompatibilityError('transfer-only step must not reach model forward')
        return result

    @functools.wraps(cached)
    def full_tables(*args, **kwargs):
        data = cached(*args, **kwargs)
        for index, rid in enumerate(data.req_ids):
            if rid in reclaimer.changed_requests:
                # V1 removes these requests from the persistent input batch
                # before replacing their complete tables. Computed tokens and
                # request status are untouched; this is not preemption.
                data.new_block_ids[index] = scheduler.kv_cache_manager.get_block_ids(rid)
                data.resumed_req_ids.add(rid)
        # Retain the dirty set until explicit publication: building metadata
        # is not delivery, and a scheduler output can still be discarded.
        return data

    @functools.wraps(preempt)
    def guarded_preempt(request, *args, **kwargs):
        if request.request_id in reclaimer.coordinator.planners:
            raise PatchCompatibilityError('spill/drain and detach the request before native preemption')
        return preempt(request, *args, **kwargs)

    scheduler.schedule = guarded_schedule
    scheduler._make_cached_request_data = full_tables
    scheduler._preempt_request = guarded_preempt
    setattr(scheduler, marker, connector)
    return True


def bind_capacity_admission(scheduler, connector):
    """Use host reservations for full length; allocate actual GPU tails normally."""
    manager = scheduler.kv_cache_manager
    marker = '_hcu_hisparse_capacity_binding'
    if getattr(manager, marker, None) is connector:
        return False
    if getattr(manager, marker, None) is not None:
        raise PatchCompatibilityError('KV manager already has another capacity binding')
    allocate = require_callable(manager, 'allocate_slots', 'KVCacheManager.allocate_slots')
    signature = inspect.signature(allocate)
    if not {'request', 'full_sequence_must_fit'} <= signature.parameters.keys():
        raise PatchCompatibilityError('KVCacheManager.allocate_slots lacks admission contract')
    reclaimer = connector.gpu_block_reclaimer
    reclaimer._boundary()

    @functools.wraps(allocate)
    def resident_allocate(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        request = call.arguments['request']
        # No prefix/external-import ownership was validated for this bridge.
        if (call.arguments.get('num_new_computed_tokens', 0)
                or call.arguments.get('num_external_computed_tokens', 0)
                or call.arguments.get('num_encoder_tokens', 0)
                or call.arguments.get('num_lookahead_tokens', 0)):
            raise PatchCompatibilityError('reclaim admission excludes prefix/import/encoder/speculation')
        length = max(request.num_tokens, request.num_computed_tokens + call.arguments['num_new_tokens'])
        if length > scheduler.max_model_len:
            return None
        pages = (length + reclaimer.coordinator.block_size - 1) // reclaimer.coordinator.block_size
        previous = reclaimer.host_reservations.get(request.request_id)
        if not reclaimer.reserve_capacity(request.request_id, pages):
            return None
        call.arguments['full_sequence_must_fit'] = False
        try:
            result = allocate(*call.args, **call.kwargs)
        except Exception:
            if previous is None:
                reclaimer.host_reservations.pop(request.request_id, None)
            else:
                reclaimer.host_reservations[request.request_id] = previous
            raise
        if result is None:
            if previous is None:
                reclaimer.host_reservations.pop(request.request_id, None)
            else:
                reclaimer.host_reservations[request.request_id] = previous
        return result

    manager.allocate_slots = resident_allocate
    setattr(manager, marker, connector)
    return True


def apply_to_module(module=None):
    """Arm a lazy constructor hook; ordinary residency remains inert."""
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    cls = require_class(target, 'Scheduler', TARGET_MODULE)
    original = require_callable(cls, '__init__', TARGET_MODULE)

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        from vllm_hcu.hisparse.alignment import enabled
        if enabled(self.vllm_config):
            from vllm_hcu.hisparse.executor import create_reclaim_runtime
            from vllm_hcu.hisparse.alignment import aligned_connector, connector_extra
            extra = connector_extra(self.vllm_config)
            path = extra.get('reclaim_runtime_factory')
            factory = create_reclaim_runtime
            if path:
                module_name, name = path.replace(':', '.').rsplit('.', 1)
                factory = getattr(importlib.import_module(module_name), name)
            self._hcu_hisparse_reclaim_runtime = factory(self, aligned_connector(self.connector)).install()
            return
        from vllm_hcu.hisparse.capacity import reclaim_options
        options = reclaim_options(self.vllm_config)
        if options is None:
            return
        connector = self.connector
        if not callable(getattr(connector, 'bind_gpu_block_manager', None)):
            raise PatchCompatibilityError('configured connector lacks HiSparse reclaim hooks')
        path = options['reclaim_runtime_factory']
        module_name, name = path.replace(':', '.').rsplit('.', 1)
        factory = getattr(importlib.import_module(module_name), name)
        runtime = factory(self, connector)
        # Runtime owns the synchronous worker publication and real top-k gate.
        # A missing transport is an installation failure, never a bypass.
        bind_scheduler(self, connector, group_indices=runtime.group_indices,
                       publish=runtime.publish, required_pages=runtime.required_pages)
        bind_capacity_admission(self, connector)
        self._hcu_hisparse_reclaim_runtime = runtime

    cls.__init__ = initialize
    setattr(target, _MARKER, True)
    return True


apply = apply_to_module
