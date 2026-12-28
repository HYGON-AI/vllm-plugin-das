# SPDX-License-Identifier: Apache-2.0
"""Opt-in V4 Flash DSpark model entries for standalone DP8 decode."""
from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import asyncio
import os
from contextvars import ContextVar
from copy import copy
from functools import wraps

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from . import dsv4_prefill
from .dsv4_prefill import ARCH, _key, _registry, is_flash

ENTRY = "das_hcu_dsv4_decode"
CAPABILITY = "dsv4-decode"
_MODULE = "hcu_vllm_das.models.dsv4_decode"
_MODELS = {
    ARCH: (ARCH, "HcuV4DecodeForCausalLM"),
    "DSparkDraftModel": ("DSparkDeepseekV4ForCausalLM", "HcuV4DraftForCausalLM"),
}
_entries = {}
_dp_route = None
_dp_add = None
_dp_submit = None
_dp_send = None
_dp_abort = None
_dp_pause = None
_dp_resume = None
_dp_wake = None
_dp_sleep = None
_dp_output = None
_dp_throttle = None
_IDLE_PREFILL = "_hcu_dsv4_idle_prefill"
_IDLE_EPOCH = "_hcu_dsv4_idle_epoch"
_IDLE_WINDOW = "_hcu_dsv4_idle_window"


def _uses_decode_scheduler(cfg):
    cls = cfg.scheduler_config.scheduler_cls
    if isinstance(cls, type):
        cls = f"{cls.__module__}.{cls.__qualname__}"
    return cls == "hcu_vllm_das.dsv4_scheduler.DSV4DecodeScheduler"


def _exact_routing_available(client):
    snapshot = getattr(client, "lb_engines", None)
    return snapshot is not None and len(snapshot) == 8 and all(
        usage <= 0.5 for _, _, usage in snapshot)


def _idle_scheduler(engine):
    cfg = engine.vllm_config
    if engine.engine_core.reqs_in_flight or not use_auto(cfg) or cfg.kv_transfer_config is not None:
        return None
    sched = cfg.scheduler_config
    if (not _uses_decode_scheduler(cfg) or not sched.long_prefill_token_threshold_adaptive
            or not sched.enable_chunked_prefill or sched.long_prefill_token_threshold <= 0):
        return None
    return sched


def _step_budget(sched):
    scheduled = getattr(sched, "max_num_scheduled_tokens", None)
    return min(sched.max_num_batched_tokens, scheduled or sched.max_num_batched_tokens)


def _idle_rank_depth(engine, count, shortest, longest, *, allow_partial=False, dispatch=False):
    """Coalescing needs matching step counts. Dispatch can use a common prefix."""
    sched = _idle_scheduler(engine)
    if not count or sched is None:
        return 0
    ranks = len(engine.engine_core.core_engines)
    if count > ranks and count % ranks and not (allow_partial or dispatch):
        return 0
    depth = (count + ranks - 1) // ranks
    if depth > sched.max_num_seqs:
        return 0
    share = _step_budget(sched) // depth
    if share <= 0 or shortest <= 0:
        return 0
    if dispatch:
        # Do not make short prompts wait for peers. Once gathered, a short
        # or near-boundary batch can still use full steps until first decode.
        if longest - shortest <= share:
            return depth
        return 0
    if (shortest <= 2 * sched.long_prefill_token_threshold
            or (shortest - 1) // share != (longest - 1) // share):
        return 0
    return depth


class _IdleBurst:
    """Coalesce registered arrivals before dispatch with one bounded timer per burst.

    With only a few established decoders, admitting a whole DP wave of long
    prompts at once monopolizes every EP rank. Let those decoders finish if
    they can do so within the queueing budget. Later arrivals cannot reset
    the deadline. Don't hold ordinary, small or priority requests for a drain.
    """

    def __init__(self, engine, residents=(), grace=0.0):
        self.engine = engine
        self.ready = asyncio.Event()
        self.count = self.tokens = 0
        self._arrivals = {}
        self.shortest = self.longest = 0
        self.rank_depth = 0
        self.unbalanced = False
        self._waiting_for_peers = False
        self.epoch = None
        self.residents = frozenset(residents)
        loop = asyncio.get_running_loop()
        start = loop.time()
        self.last_arrival = start
        window = 0.600 if self.residents else _idle_burst_ms(engine.vllm_config) / 1000
        self.idle_limit = start + window
        self.deadline = min(start + 0.060, self.idle_limit)
        self.drain_deadline = start + grace
        if self.residents:
            self._timer = loop.call_at(min(self.deadline, self.drain_deadline), self._release)
        else:
            self._timer = loop.call_later(min(0.012, window), self._check)

    def _can_wait_for_peers(self) -> bool:
        if not _exact_routing_available(self.engine.engine_core):
            return False
        return self.longest > 1024 and _idle_rank_depth(
            self.engine, self.count, self.shortest, self.longest, allow_partial=True) > 0

    def _check(self):
        if self.ready.is_set():  # A pause already released this burst.
            return
        # Rendering can deliver the first one or two long requests well
        # before their peers. Don't start a large HT step on that partial
        # wave and leave the other ranks to trickle through LL during decode.
        loop = asyncio.get_running_loop()
        if self._can_wait_for_peers():
            # Tokenization of long prompts can span multiple renderer
            # batches. Scale the quiet period with prompt size, with a
            # hard deadline from the first arrival even under steady load.
            windows = min(5, (self.longest + 8191) // 8192)
            deadline = min(self.idle_limit, self.last_arrival + windows * 0.060)
            if loop.time() < deadline:
                self._waiting_for_peers = True
                self._timer = loop.call_at(deadline, self._check)
                return
        elif self.count > 2:
            self._timer = loop.call_at(self.deadline, self._release)
            return
        self._release()

    def _release(self):
        if self.ready.is_set():  # A pause already released this burst.
            return
        if self.residents and self.count >= 8 and self.tokens >= 8 * 8192 * 2:
            loop = asyncio.get_running_loop()
            remaining = self.drain_deadline - loop.time()
            active = self.engine.engine_core.reqs_in_flight
            if remaining > 0 and not self.residents.isdisjoint(active):
                self._timer = loop.call_later(min(remaining, 0.020), self._release)
                return
        # Snapshot once before any waiter can charge its rank.
        sched = _idle_scheduler(self.engine)
        if not self.count or sched is None:
            self._finish()
            return
        client = self.engine.engine_core
        ranks = len(client.core_engines)
        if not _exact_routing_available(client):
            # Native KV-aware routing may overload a rank even for <=16
            # arrivals. The request count alone cannot establish balance.
            self.unbalanced = True
        else:
            tracked = hasattr(client, "call_utility_all_async")
            self.rank_depth = _idle_rank_depth(
                self.engine, self.count, self.shortest, self.longest, dispatch=tracked)
            # Without a shared window, even a small mixed batch can land
            # on fewer ranks if the KV snapshot changes between ADDs.
            self.unbalanced = not self.rank_depth
        if self.rank_depth and hasattr(client, "call_utility_all_async"):
            self.epoch = getattr(client, "_dsv4_next_epoch", 0) + 1
            client._dsv4_next_epoch = client._dsv4_idle_epoch = self.epoch
            # Send facts, not a predicted step count. The actual scheduler
            # budget may be smaller than the configured batch capacity.
            client._dsv4_idle_window = (max(1, self.count // ranks), self.shortest)
            budget = _step_budget(sched)
            if self.longest * self.rank_depth > budget:
                client._dsv4_renewal = asyncio.create_task(_maintain_idle(self.engine, self.epoch))
        self._finish()

    def _finish(self):
        if self._timer is not None:
            self._timer.cancel()
        if self.engine._dsv4_idle_burst is self:
            self.engine._dsv4_idle_burst = None
        self.ready.set()

    def _after_cancel(self):
        if not self._arrivals:
            self._finish()
            return

        # Rebuild only on early departure. A cancelled prompt must not
        # contribute to either the quiet period or the rank-depth hint.
        if self._timer is not None:
            self._timer.cancel()
        self._waiting_for_peers = False
        arrivals = self._arrivals.values()
        self.shortest = min(n for n, _ in arrivals)
        self.longest = max(n for n, _ in arrivals)
        _, self.last_arrival = next(reversed(arrivals))
        loop = asyncio.get_running_loop()
        if self.residents:
            # Keep the original drain deadline, even if the first ADD left.
            when = min(self.deadline, self.drain_deadline)
            self._timer = loop.call_at(when, self._release)
        else:
            _, first = next(iter(arrivals))
            self.deadline = min(self.idle_limit, first + 0.060)
            self._timer = loop.call_at(min(self.idle_limit, first + 0.012), self._check)

    async def wait(self, tokens, queue):
        self.shortest = min(self.shortest, tokens) if self.count else tokens
        self.longest = max(self.longest, tokens) if self.count else tokens
        self.last_arrival = asyncio.get_running_loop().time()
        self._arrivals[id(queue)] = (tokens, self.last_arrival)
        self.count += 1
        self.tokens += tokens
        if self._waiting_for_peers and not self._can_wait_for_peers():
            # A short or incompatible arrival can invalidate a timer that
            # is already armed for hundreds of ms. Return to the original
            # short window, never start a fresh quiet period on this ADD.
            self._waiting_for_peers = False
            if self._timer is not None:
                self._timer.cancel()
            when = self.deadline if self.count > 2 else self.last_arrival
            self._timer = asyncio.get_running_loop().call_at(
                max(self.last_arrival, when), self._release)
        # Abort produces a terminal output. Wake the caller immediately,
        # leaving that output in the collector for generate() to consume.
        released = asyncio.create_task(self.ready.wait())
        aborted = asyncio.create_task(queue.ready.wait())
        try:
            await asyncio.wait((released, aborted), return_when=asyncio.FIRST_COMPLETED)
        finally:
            released.cancel()
            aborted.cancel()
            self.tokens -= tokens
            self.count -= 1
            del self._arrivals[id(queue)]
            if not self.ready.is_set():
                self._after_cancel()


def _idle_burst_ms(cfg):
    extra = getattr(cfg, "additional_config", None)
    limit = extra.get("dsv4_idle_burst_ms", 600) if isinstance(extra, dict) else 600
    if type(limit) is not int or not 0 <= limit <= 600:
        raise ValueError("Expected dsv4_idle_burst_ms between 0 and 600")
    return limit


def _decode_grace_ms(cfg):
    extra = getattr(cfg, "additional_config", None)
    if not isinstance(extra, dict):
        return 0
    grace = extra.get("dsv4_decode_grace_ms", 0)
    if type(grace) is not int or not 0 <= grace <= 10000:
        raise ValueError("Expected dsv4_decode_grace_ms between 0 and 10000")
    return grace


def _new_burst(engine, tokens):
    active = engine.engine_core.reqs_in_flight
    if not active:
        return _IdleBurst(engine) if _idle_burst_ms(engine.vllm_config) else None
    if len(active) > 8 or tokens <= 8192:
        return None

    # Only a single frontend can account for every live request. Do not
    # split a burst already in prefill, or wait on streaming-input sessions.
    states = engine.output_processor.request_states
    for key in active:
        state = states.get(key)
        if state is None or state.is_prefilling or state.streaming_input:
            return None
        if state.max_tokens_param is None or state.detokenizer is None:
            return None
        if state.max_tokens_param - state.detokenizer.num_output_tokens() > 1024:
            return None
    grace = _decode_grace_ms(engine.vllm_config)
    return _IdleBurst(engine, active, grace / 1000) if grace else None


def _local_kv(cfg):
    # The built-in decode benchmark fills blocks synchronously on this
    # worker. Real transfers and external connector implementations stay out.
    transfer = cfg.kv_transfer_config
    local_fill = (getattr(transfer, "kv_connector", None) == "DecodeBenchConnector"
                  and getattr(transfer, "kv_connector_module_path", None) is None)
    return transfer is None or local_fill


def _supports_local_dp(client):
    cfg = getattr(client, "vllm_config", None)
    if (getattr(client, "client_count", None) != 1
            or not hasattr(client, "reqs_in_flight") or len(client.core_engines) != 8
            or not is_flash(cfg) or not _local_kv(cfg)):
        return False
    try:
        validate(cfg, frontend=True)
    except ValueError:
        return False
    return True


async def _rollback_dispatch(client, rid, *, already_aborted):
    from vllm.v1.engine.async_llm import logger

    # Routing charges the rank before the transport can fail. A concurrent
    # abort may already have sent ABORT and removed the frontend state.
    if rid not in client.reqs_in_flight:
        return
    try:
        if not already_aborted:
            await client.abort_requests_async([rid])
    except Exception:
        logger.warning("Failed to abort after dispatch error", exc_info=True)
    finally:
        # A finished notification may have released the rank during abort.
        rank = client.reqs_in_flight.pop(rid, None)
        if rank is not None:
            client.engine_inflight[rank] -= 1
        if hasattr(client, "streaming_reqs"):
            client.streaming_reqs.discard(rid)


_UTILITY_TIMEOUT = 0.5
_IDLE_LEASE_SECONDS = 3.0


_pending_utilities = ContextVar("dsv4_pending_utilities", default=None)


class _UtilityResults(dict):
    """Track only registrations made by our bounded all-rank RPCs."""

    def __setitem__(self, key, future):
        super().__setitem__(key, future)
        pending = _pending_utilities.get()
        if pending is not None:
            pending[key] = (future, asyncio.current_task())

    def pop(self, key, *default):
        if default or key in self:
            return super().pop(key, *default)
        # v0.33 pops by ID before checking for cancellation. An abandoned
        # send may still deliver a reply. Use its native cancelled-future
        # path without retaining a tombstone per lost message.
        cancelled = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        return cancelled


def _track_utility_results(ensure):
    @wraps(ensure)
    def start(client):
        # The output loop captures the dictionary once, including when
        # AsyncMPClient starts it inside its constructor.
        if (client.resources.output_queue_task is None
                and type(client.utility_results) is dict and _supports_local_dp(client)):
            client.utility_results = _UtilityResults(client.utility_results)
        return ensure(client)

    return start


async def _utility(client, method, *args):
    # Bound only best-effort recovery and metadata RPCs. A real pause(wait)
    # can legitimately outlast this timeout while draining generations.
    # Start a lazy output reader before registering the first RPC so both
    # sides see the same registry and it does not inherit this call's scope.
    if getattr(client, "resources", None) and client.resources.output_queue_task is None:
        client._ensure_output_queue_task()
    pending = {}
    token = _pending_utilities.set(pending)
    try:
        async with asyncio.timeout(_UTILITY_TIMEOUT):
            return await client.call_utility_all_async(method, *args)
    finally:
        _pending_utilities.reset(token)
        # gather can return on one rank's error while siblings still send.
        for key, (future, task) in pending.items():
            if client.utility_results.get(key) is future:
                del client.utility_results[key]
                future.cancel()
                if task is not asyncio.current_task() and not task.done():
                    task.cancel()
        pending.clear()


def _track_dp_step(throttle):
    from .dsv4_scheduler import DSV4DecodeScheduler

    @wraps(throttle)
    def before_schedule(core):
        # v0.33 advances this counter even on ranks executing dummy
        # batches, which bypass Scheduler.schedule() entirely.
        if isinstance(core.scheduler, DSV4DecodeScheduler):
            core.scheduler._dp_step = core.step_counter
        return throttle(core)

    return before_schedule


def _renew_idle(core, epoch):
    core.scheduler.renew_idle(epoch)


async def _maintain_idle(engine, epoch):
    """Renew long waves only while the original prompts are still prefilling."""
    client = engine.engine_core
    try:
        while epoch == client._dsv4_idle_epoch:
            await asyncio.sleep(_IDLE_LEASE_SECONDS / 3)
            if epoch != client._dsv4_idle_epoch or not client.reqs_in_flight:
                return
            states = engine.output_processor.request_states
            if any((state := states.get(rid)) is None or not state.is_prefilling
                   for rid in client.reqs_in_flight):
                _end_idle_wave(client, epoch)
                return
            await _utility(client, "dsv4_renew_idle", epoch)
    except Exception:
        # On a partial renewal expire every rank. An unreachable rank
        # independently falls back when its local deadline passes.
        _end_idle_wave(client, epoch)


def _expire_idle(core, epoch):
    scheduler = core.scheduler
    scheduler._dsv4_expired_epoch = max(getattr(scheduler, "_dsv4_expired_epoch", 0), epoch)


def _end_idle_wave(client, epoch):
    # Close the wave immediately. The notification task owns its epoch
    # until acknowledged or exhausted, independently of later ADDs.
    if epoch != getattr(client, "_dsv4_idle_epoch", None):
        return  # A late failure must not revoke a newer wave.
    client._dsv4_idle_epoch = None
    renewal = getattr(client, "_dsv4_renewal", None)
    if renewal is not None and renewal is not asyncio.current_task():
        renewal.cancel()
    if not client.reqs_in_flight:
        return

    async def notify():
        # The all-rank RPC reports an aggregate failure. Replaying the
        # same epoch is safe because each Core only raises its watermark.
        for attempt in range(3):
            try:
                await _utility(client, "dsv4_expire_idle", epoch)
                return
            except Exception:
                if attempt == 2:
                    from vllm.v1.engine.async_llm import logger
                    logger.warning("Failed to expire DP idle epoch %d after 3 attempts",
                                   epoch, exc_info=True)
                    return
                await asyncio.sleep(0 if attempt == 0 else 0.010)

    tasks = getattr(client, "_dsv4_notifications", None)
    if tasks is None:
        tasks = client._dsv4_notifications = set()
    task = asyncio.create_task(notify())
    tasks.add(task)
    task.add_done_callback(tasks.discard)


def _abort_idle_wave(abort):
    @wraps(abort)
    async def abort_requests(client, request_ids):
        epoch = getattr(client, "_dsv4_idle_epoch", None)
        if epoch and any(rid in client.reqs_in_flight for rid in request_ids):
            _end_idle_wave(client, epoch)
        return await abort(client, request_ids)

    return abort_requests


_REJECT_MODES = ("abort", "wait", "unknown")


def _track_fanout(add):
    """Keep all children and the native parent rollback in one control barrier."""
    @wraps(add)
    async def submit(engine, request_id, prompt, params, *args, **kwargs):
        sampling = getattr(prompt, "sampling_params", None) or params
        if getattr(sampling, "n", 1) == 1 or not _supports_local_dp(engine.engine_core):
            return await add(engine, request_id, prompt, params, *args, **kwargs)

        # Native AsyncLLM registers all children and sends them sequentially
        # in this task. Charge only at the first ADD, after preprocessing.
        client = engine.engine_core
        if not hasattr(client, "_dsv4_fanouts"):
            client._dsv4_fanouts = {}
        task = asyncio.current_task()
        done = client._dsv4_fanouts[task] = asyncio.Event()
        try:
            return await add(engine, request_id, prompt, params, *args, **kwargs)
        finally:
            del client._dsv4_fanouts[task]
            if hasattr(client, "_dsv4_direct_sends"):
                client._dsv4_direct_sends.discard(done)
            done.set()

    return submit


def _send_with_idle_depth(send):
    """Sanitize the reserved field at the last common ADD, including n > 1."""
    @wraps(send)
    async def dispatch(client, request, *, _idle_depth=None, _idle_fallback=False):
        # Parallel sampling submits children directly, outside _add_request.
        # Only a fresh ADD owns a new rank charge, never a streaming update.
        direct = _idle_depth is None and request.request_id not in client.reqs_in_flight
        parent = (getattr(client, "_dsv4_fanouts", {}).get(asyncio.current_task())
                  if direct else None)
        admitted = parent is not None and parent in getattr(client, "_dsv4_direct_sends", ())
        if (direct and not admitted and getattr(client, "_dsv4_pause_mode", None) in _REJECT_MODES
                and not request.abort_immediately):
            from vllm.exceptions import RetryableRequestError
            raise RetryableRequestError("Generation is paused. Please retry after it resumes.")

        params = request.sampling_params
        extra = params.extra_args if params is not None else None
        epoch = getattr(client, "_dsv4_idle_epoch", None)
        if epoch and not _idle_depth:
            _end_idle_wave(client, epoch)
        if _idle_fallback or _idle_depth or (
                extra and (_IDLE_PREFILL in extra or _IDLE_EPOCH in extra or _IDLE_WINDOW in extra)
                and _uses_decode_scheduler(client.vllm_config)):
            # Never mutate caller-owned parameters or the output processor's copy.
            request = copy(request)
            request.sampling_params = copy(params)
            clean = dict(extra or {})
            clean.pop(_IDLE_PREFILL, None)
            clean.pop(_IDLE_EPOCH, None)
            clean.pop(_IDLE_WINDOW, None)
            if _idle_fallback:
                # Native routing may put 3+ prompts on one rank. Omitting
                # the hint alone would enable the ordinary wide-batch budget.
                clean[_IDLE_EPOCH] = 0  # Already expired on every rank.
            elif _idle_depth:
                clean[_IDLE_PREFILL] = _idle_depth
                if epoch:
                    clean[_IDLE_EPOCH] = epoch
                    if window := getattr(client, "_dsv4_idle_window", None):
                        clean[_IDLE_WINDOW] = window
            request.sampling_params.extra_args = clean or None
        # Parallel sampling children and ongoing streaming updates bypass
        # the ordinary pending map. Order their sends before pause/sleep.
        done = None
        if _idle_depth is None and _supports_local_dp(client):
            if not hasattr(client, "_dsv4_direct_sends"):
                client._dsv4_direct_sends = set()
            done = parent if parent is not None else asyncio.Event()
            client._dsv4_direct_sends.add(done)
        try:
            return await send(client, request)
        except BaseException:
            # AsyncLLM aborts the parent on fanout failure, but Core cannot
            # publish a finished notification for an ADD it never received.
            if direct and done is not None:
                await _rollback_dispatch(client, request.request_id, already_aborted=False)
            raise
        finally:
            if done is not None and parent is None:
                client._dsv4_direct_sends.remove(done)
                done.set()

    return dispatch


async def _settle_pending(engine, mode):
    """Order the ADDs already admitted by this frontend before a Core pause."""
    if mode == "keep":
        return
    direct = tuple(getattr(engine.engine_core, "_dsv4_direct_sends", ()))
    pending = getattr(engine, "_dsv4_pending", {})

    # Sleep still accepts new requests. Only wait for the original states,
    # even if a request ID is reused while a send is blocked.
    snapshot = pending.copy()
    if mode == "abort":
        states = engine.output_processor.request_states
        ids = [rid for rid, state in snapshot.items()
               if states.get(rid) is state and rid not in engine.engine_core.reqs_in_flight]
        if ids:
            engine.output_processor.abort_requests(ids, internal=True)
    burst = getattr(engine, "_dsv4_idle_burst", None)
    if burst is not None:
        burst._finish()

    # A timer can have fired before the ADD tasks run. An ADD already
    # charged to a rank must finish its send before Core can abort it.
    for done in direct:
        await done.wait()
    while any(pending.get(rid) is state for rid, state in snapshot.items()):
        changed = getattr(engine, "_dsv4_pending_changed", None)
        if changed is None:
            changed = engine._dsv4_pending_changed = asyncio.Event()
        await changed.wait()


class _DPControl:
    """Serialize only Core control RPCs, never renderer work or normal ADDs."""

    def __init__(self, client):
        self.client = client
        self.lock = asyncio.Lock()
        self.task = None
        self.committed = None
        self.preparing = {}

    def _publish(self):
        # A wait/abort closes admission immediately. A keep cannot open
        # a previously closed gate until Core has actually accepted it.
        self.client._dsv4_pause_mode = next(
            reversed(self.preparing.values()), self.committed)

    async def admission_rpc(self, rpc, mode=None):
        try:
            return await rpc
        except Exception:
            # A lost reply can follow a committed policy change on some or
            # all ranks. Check before releasing the control lock.
            await _sync_admission(self, mode)
            raise

    async def run(self, engine, rpc, *, mode=None, clear=False, pause=False):
        ticket = object()
        if pause and mode in ("abort", "wait"):
            self.preparing[ticket] = mode
            self._publish()

        # Preparation and waiting for the dispatch slot are cancellable.
        # Other callers may reach Core first while the renderer is busy.
        try:
            if clear:
                await engine.renderer.clear_mm_cache_async()
            await self.lock.acquire()
        except BaseException:
            self.preparing.pop(ticket, None)
            self._publish()
            raise

        async def complete():
            try:
                # Aborting an admitted request is irreversible. Do it only
                # once the control task also owns the corresponding RPC.
                if mode is not None:
                    await _settle_pending(engine, mode)
                return await rpc()
            finally:
                self.preparing.pop(ticket, None)
                self._publish()
                self.lock.release()

        # Once dispatched, the RPC and its state update have one owner.
        # Keep a strong reference even if the HTTP request is cancelled.
        task = self.task = asyncio.create_task(complete())
        task.add_done_callback(self._finished)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(self._report_failure)
            raise

    def _finished(self, task):
        if self.task is task:
            self.task = None

    @staticmethod
    def _report_failure(task):
        if not task.cancelled() and (error := task.exception()) is not None:
            from vllm.v1.engine.async_llm import logger
            logger.warning("DP control failed after caller cancellation", exc_info=error)


def _core_admission(core):
    """Read the actual Core policy, including a failed post-pause cleanup."""
    if core.reject_new_requests:
        return "reject"
    return "keep" if core.is_scheduler_paused() else "running"


async def _sync_admission(control, mode):
    from vllm.v1.engine.async_llm import logger

    client = control.client
    for attempt in range(3):
        try:
            policies = await _utility(client, "dsv4_admission_policy")
            break
        except Exception:
            if attempt == 2:
                control.committed = "unknown"
                logger.error("DP admission unknown after 3 failed queries; "
                             "rejecting new requests until recovery", exc_info=True)
                return
            await asyncio.sleep(0 if attempt == 0 else 0.010)
    if (not isinstance(policies, (tuple, list)) or not policies
            or len(policies) != len(client.core_engines)
            or policies[0] not in ("running", "keep", "reject")
            or not all(policy == policies[0] for policy in policies)):
        # No global decision is safe. Require an explicit successful
        # recovery before accepting new requests across a split DP group.
        control.committed = "abort"
        logger.error("DP ranks disagree on admission after control failure")
    elif policies[0] == "reject":
        if control.committed not in ("wait", "abort"):
            control.committed = mode if mode in ("wait", "abort") else "abort"
    elif policies[0] in ("keep", "running"):
        control.committed = "keep" if policies[0] == "keep" else None


def _control(client):
    control = getattr(client, "_dsv4_control", None)
    if control is None:
        control = client._dsv4_control = _DPControl(client)
    return control


def _sleep_bursts(sleep):
    @wraps(sleep)
    async def sleep_engine(engine, level=1, mode="abort"):
        client = engine.engine_core
        if mode not in ("abort", "wait", "keep") or not _supports_local_dp(client):
            return await sleep(engine, level, mode)

        async def rpc():
            await client.sleep_async(level, mode)
            if engine.logger_manager is not None:
                engine.logger_manager.record_sleep_state(1, level)

        return await _control(client).run(engine, rpc, mode=mode, clear=level >= 1)

    return sleep_engine


def _pause_bursts(pause):
    @wraps(pause)
    async def pause_generation(engine, *, mode="abort", clear_cache=True):
        client = engine.engine_core
        if not _supports_local_dp(client) or mode not in ("abort", "wait", "keep"):
            return await pause(engine, mode=mode, clear_cache=clear_cache)

        # Match AsyncLLM 0.33, committing at the RPC boundary, before its
        # optional delay for final outputs. Cancellation there is not a rollback.
        control = _control(client)

        async def rpc():
            await control.admission_rpc(
                client.pause_generation_async(mode=mode, clear_cache=clear_cache), mode)
            control.committed = mode

        await control.run(engine, rpc, mode=mode, clear=clear_cache, pause=True)
        await asyncio.sleep(0.02)

    return pause_generation


def _resume_bursts(resume, *, wake_up=False):
    @wraps(resume)
    async def resume_generation(engine):
        client = engine.engine_core
        if not _supports_local_dp(client):
            return await resume(engine)
        control = _control(client)

        async def rpc():
            result = await control.admission_rpc(resume(engine))
            control.committed = None
            return result

        return await control.run(engine, rpc)

    @wraps(resume)
    async def wake(engine, tags=None):
        client = engine.engine_core
        if not _supports_local_dp(client):
            return await resume(engine, tags)
        control = _control(client)

        async def rpc():
            result = await control.admission_rpc(client.wake_up_async(tags))
            if result is True:
                control.committed = None
                if engine.logger_manager is not None:
                    engine.logger_manager.record_sleep_state(0, 0)
            return result

        return await control.run(engine, rpc)

    return wake if wake_up else resume_generation


def _align_idle_burst(add):
    """Delay only the EngineCore send, keeping AsyncLLM admission and abort visible."""
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import logger

    @wraps(add)
    async def enqueue(engine, request, prompt, parent_req, index, queue):
        client = engine.engine_core
        rid = request.request_id
        processor = engine.output_processor
        if (not _supports_local_dp(client) or parent_req is not None
                or rid in client.reqs_in_flight or processor.has_request(rid)):
            return await add(engine, request, prompt, parent_req, index, queue)

        mode = getattr(client, "_dsv4_pause_mode", None)
        if mode in _REJECT_MODES:
            raise RetryableRequestError("Generation is paused. Please retry after it resumes.")

        # Mirror AsyncLLM._add_request up to its first await. Immediate
        # submissions need the same admission and rollback as delayed ones.
        engine.check_admission(request_id=rid)
        processor.add_request(request, prompt, parent_req, index, queue)
        state = processor.request_states[rid]
        pending = getattr(engine, "_dsv4_pending", None)
        if pending is None:
            pending = engine._dsv4_pending = {}
        pending[rid] = state
        dispatching = sent = False
        burst = None
        try:
            if (mode is None and not request.resumable and request.data_parallel_rank is None
                    and request.prompt_token_ids is not None and len(request.prompt_token_ids)
                    and not request.priority):
                tokens = len(request.prompt_token_ids)
                burst = getattr(engine, "_dsv4_idle_burst", None)
                if burst is None:
                    burst = engine._dsv4_idle_burst = _new_burst(engine, tokens)
                elif burst.residents and tokens <= 8192:
                    burst = None
            if burst is not None:
                await burst.wait(tokens, queue)
                if processor.request_states.get(rid) is not state:
                    return
                if queue.ready.is_set():  # Engine failure while waiting.
                    processor.abort_requests((rid,), internal=True)
                    return

            dispatching = True
            depth = burst.rank_depth if burst is not None and request.sampling_params else 0
            if depth and (burst.epoch != getattr(client, "_dsv4_idle_epoch", None)
                          or not _exact_routing_available(client)):
                # Routing can change between release and any individual ADD.
                # Once skewed, the rest of this wave must stay conservative.
                burst.unbalanced = True
            if burst is not None and burst.unbalanced and request.sampling_params:
                await client.add_request_async(request, _idle_depth=0, _idle_fallback=True)
            else:
                await client.add_request_async(request, _idle_depth=depth)
            sent = True
        except BaseException:
            current = processor.request_states.get(rid)
            if current is state:
                processor.abort_requests((rid,), internal=True)
            if dispatching and (current is None or current is state):
                await _rollback_dispatch(client, rid, already_aborted=current is None)
            raise
        finally:
            # After release, losing even one member invalidates the depth
            # promised to the other ranks, including ADDs already sent.
            if not sent and burst is not None and burst.epoch:
                _end_idle_wave(client, burst.epoch)
            if pending.get(rid) is state:
                del pending[rid]
            if changed := getattr(engine, "_dsv4_pending_changed", None):
                engine._dsv4_pending_changed = None
                changed.set()
        if engine.log_requests:
            logger.info("Added request %s.", rid)

    return enqueue


def _single_client_route(route):
    """Use exact local load between coordinator updates for standalone DP8."""
    from vllm.logger import init_logger

    logger = init_logger("vllm." + __name__)

    @wraps(route)
    def select(client, request):
        if not _supports_local_dp(client):
            return route(client, request)
        snapshot = client.lb_engines
        if (request.data_parallel_rank is not None or request.resumable
                or request.request_id in client.reqs_in_flight
                or not _exact_routing_available(client)):
            return route(client, request)

        logger.info_once("V4 DP8 routing uses single-client in-flight counts")
        # Core takes max(inflight, waiting + running). A delayed snapshot
        # can count finished requests and leave a rank idle after a burst.
        # This synchronous call cannot interleave with the stats coroutine.
        # Let Core handle tie-breaking, affinity and in-flight bookkeeping.
        client.lb_engines = [[0, 0, usage] for _, _, usage in snapshot]
        try:
            return route(client, request)
        finally:
            client.lb_engines = snapshot

    return select


def ll_capacity(max_num_tokens, extra=None):
    # At most 64 requests per rank, each verifying five drafts and one target.
    # The 144 GiB profile can also dispatch 1024-token prefill steps via LL.
    limit = (extra or {}).get("dsv4_ll_capacity", 64 * 6)
    if type(limit) is not int or limit not in (64 * 6, 1024):
        raise ValueError("Expected dsv4_ll_capacity=384 or 1024")
    return min(max_num_tokens, limit)


def use_auto(cfg):
    _idle_burst_ms(cfg)
    _decode_grace_ms(cfg)
    extra = getattr(cfg, "additional_config", None)
    if not isinstance(extra, dict) or "dsv4_all2all_backend" not in extra:
        return False
    if extra["dsv4_all2all_backend"] != "deepep_auto":
        raise ValueError("Expected dsv4_all2all_backend=deepep_auto")
    block_k = extra.get("dsv4_decode_block_k", 256)
    if type(block_k) is not int or block_k not in (256, 512):
        raise ValueError("Expected dsv4_decode_block_k=256 or 512")
    if type(extra.get("dsv4_fp8_dispatch", False)) is not bool:
        raise ValueError("Expected boolean dsv4_fp8_dispatch")
    # LL can remap round-robin IDs, but HT dispatch assumes contiguous experts.
    if cfg.parallel_config.expert_placement_strategy != "linear":
        raise ValueError("V4 DeepEP auto requires expert_placement_strategy=linear")
    if not _local_kv(cfg) or cfg.scheduler_config.max_num_seqs > 64:
        raise ValueError("V4 DeepEP auto requires colocated IFB and at most 64 sequences")
    if not cfg.model_config.enforce_eager:
        compilation = cfg.compilation_config
        mode = compilation.cudagraph_mode
        # MRV2 bounds separate decode graphs by the query count. Mixed
        # graphs can use every capture size, including HT's CPU dispatch.
        if mode and mode.mixed_mode():
            capacity = ll_capacity(cfg.scheduler_config.max_num_batched_tokens, extra)
            sizes = compilation.cudagraph_capture_sizes
            largest = max(sizes) if sizes else compilation.max_cudagraph_capture_size
            if largest and largest > capacity:
                raise ValueError(
                    f"V4 DeepEP auto mixed graph capture exceeds LL capacity {capacity}. "
                    "Use FULL_DECODE_ONLY or reduce mixed capture sizes.")
    return True


def _validate_offload(cfg):
    offload = getattr(cfg, "offload_config", None)
    if offload is None:
        return

    # Match Core's create_offloader priority. Only the effective backend
    # participates, even when both sets of options are populated.
    backend = offload.offload_backend
    if backend == "auto":
        backend = "prefetch" if offload.prefetch.offload_group_size else "uva"
    if backend == "prefetch":
        prefetch = offload.prefetch
        group = prefetch.offload_group_size
        first_layer = group - prefetch.offload_num_in_group
        if not group or first_layer >= cfg.model_config.hf_config.num_hidden_layers:
            return
        params = prefetch.offload_params
        action = "prefetch"
    elif backend == "uva" and offload.uva.cpu_offload_gb > 0:
        # UVAOffloader can fall back to functional_call, replacing the
        # storage recorded by Channel-FP8 after packing.
        params = offload.uva.cpu_offload_params
        action = "offload"
    else:
        return

    # Both Core offloaders match whole segments on decoder-local names.
    for weight in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        name = f"ffn.experts.routed_experts.{weight}"
        if not params or any(f".{part}." in f".{name}." for part in params):
            raise ValueError(f"V4 decode cannot {action} packed expert parameter {name} ({backend})")


def validate(cfg, *, frontend=False):
    p = cfg.parallel_config
    spec = cfg.speculative_config
    if (not is_flash(cfg) or cfg.model_config.quantization != "compressed-tensors"
            or getattr(cfg.model_config.hf_config, "dspark_block_size", None) != 5):
        raise ValueError("Expected DeepSeek V4 Flash DSpark 5")
    if (not uses_gpu_model_runner(cfg) or spec is None or spec.method != "dspark"
            or spec.num_speculative_tokens != 5 or cfg.lora_config
            or cfg.kernel_config.moe_backend != "deep_gemm" or not p.enable_expert_parallel
            or p.enable_eplb or p.enable_dbo or p.all2all_backend != "deepep_low_latency"
            or (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size) != (8, 1, 1, 1, 1)):
        raise ValueError("Expected V4 DSpark MRV2 TP1 DP8 EP8 with DeepEP LL")
    use_auto(cfg)
    _validate_offload(cfg)
    cache = cfg.cache_config
    # EngineCore's ready handshake replaces block_size on the frontend
    # with the smallest KV group block (4 for Flash). Attention still uses
    # 256. Model construction must validate the original requested size.
    block_size = cache.block_size
    if frontend:
        effective = getattr(cache, "effective_attention_block_size", None)
        if effective is not None:
            block_size = effective
    if (cache.enable_prefix_caching or cache.swa_bounded_replay or block_size != 256
            or cache.cache_dtype not in ("fp8", "fp8_ds_mla")):
        raise ValueError("V4 DSpark requires FP8 KV, block 256, no prefix cache or SWA replay")


def is_active():
    return bool(_entries)


def check_health():
    if _dp_route is not None:
        from vllm.v1.engine.core_client import DPLBAsyncMPClient
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.engine.core import DPEngineCoreProc
        if (getattr(DPEngineCoreProc, "dsv4_admission_policy", None) is not _core_admission
                or getattr(DPEngineCoreProc, "dsv4_expire_idle", None) is not _expire_idle
                or DPEngineCoreProc._should_throttle_prefills is not _dp_throttle
                or DPLBAsyncMPClient._ensure_output_queue_task is not _dp_output
                or DPLBAsyncMPClient.get_core_engine_for_request is not _dp_route
                or getattr(DPEngineCoreProc, "dsv4_renew_idle", None) is not _renew_idle
                or AsyncLLM.add_request is not _dp_submit
                or AsyncLLM._add_request is not _dp_add
                or AsyncLLM.pause_generation is not _dp_pause
                or AsyncLLM.resume_generation is not _dp_resume
                or AsyncLLM.wake_up is not _dp_wake
                or AsyncLLM.sleep is not _dp_sleep
                or DPLBAsyncMPClient.abort_requests_async is not _dp_abort
                or DPLBAsyncMPClient.add_request_async is not _dp_send):
            raise ExtensionCommitError("Lost V4 decode DP routing")
    registry = _registry()
    for name, (_, cls) in _MODELS.items():
        owner = registry.models.get(name)
        if owner is None or owner is not _entries.get(name) or _key(owner) != (_MODULE, cls):
            raise ExtensionCommitError(f"Lost V4 decode registration for {name}")


def activate(context):
    global _dp_route, _dp_add, _dp_submit, _dp_send, _dp_abort
    global _dp_pause, _dp_resume, _dp_wake, _dp_sleep, _dp_output, _dp_throttle
    if ENTRY not in context.requested_extensions and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("V4 decode must be explicitly selected")
    if (dsv4_prefill.ENTRY in context.requested_extensions
            or dsv4_prefill.CAPABILITY in context.requested_capabilities):
        raise ValueError("V4 prefill and decode require separate processes")
    if _entries:
        return check_health()
    registry = _registry()
    for name, (native, _) in _MODELS.items():
        if _key(registry.models.get(name)) != ("vllm.models.deepseek_v4", native):
            raise RuntimeError(f"Refusing to replace foreign {name} registration")
    try:
        for name, (_, cls) in _MODELS.items():
            registry.register_model(name, f"{_MODULE}:{cls}")
            _entries[name] = registry.models[name]
        if os.getenv("HCU_VLLM_DSV4_EXACT_DP_LOAD") == "1":
            from vllm.v1.engine.core_client import DPLBAsyncMPClient
            from vllm.v1.engine.async_llm import AsyncLLM
            from vllm.v1.engine.core import DPEngineCoreProc

            if (getattr(DPEngineCoreProc, "dsv4_admission_policy", _core_admission) is not _core_admission
                    or getattr(DPEngineCoreProc, "dsv4_renew_idle", _renew_idle) is not _renew_idle
                    or getattr(DPEngineCoreProc, "dsv4_expire_idle", _expire_idle) is not _expire_idle):
                raise ExtensionCommitError("Refusing to replace a foreign DP utility")
            DPEngineCoreProc.dsv4_admission_policy = _core_admission
            DPEngineCoreProc.dsv4_expire_idle = _expire_idle
            DPEngineCoreProc.dsv4_renew_idle = _renew_idle
            _dp_throttle = _track_dp_step(DPEngineCoreProc._should_throttle_prefills)
            DPEngineCoreProc._should_throttle_prefills = _dp_throttle
            _dp_output = _track_utility_results(DPLBAsyncMPClient._ensure_output_queue_task)
            DPLBAsyncMPClient._ensure_output_queue_task = _dp_output
            _dp_submit = _track_fanout(AsyncLLM.add_request)
            AsyncLLM.add_request = _dp_submit
            _dp_abort = _abort_idle_wave(DPLBAsyncMPClient.abort_requests_async)
            DPLBAsyncMPClient.abort_requests_async = _dp_abort
            _dp_send = _send_with_idle_depth(DPLBAsyncMPClient.add_request_async)
            DPLBAsyncMPClient.add_request_async = _dp_send
            _dp_pause = _pause_bursts(AsyncLLM.pause_generation)
            AsyncLLM.pause_generation = _dp_pause
            _dp_resume = _resume_bursts(AsyncLLM.resume_generation)
            AsyncLLM.resume_generation = _dp_resume
            _dp_wake = _resume_bursts(AsyncLLM.wake_up, wake_up=True)
            AsyncLLM.wake_up = _dp_wake
            _dp_sleep = _sleep_bursts(AsyncLLM.sleep)
            AsyncLLM.sleep = _dp_sleep
            _dp_add = _align_idle_burst(AsyncLLM._add_request)
            AsyncLLM._add_request = _dp_add
            _dp_route = _single_client_route(DPLBAsyncMPClient.get_core_engine_for_request)
            DPLBAsyncMPClient.get_core_engine_for_request = _dp_route
        check_health()
    except BaseException as exc:
        raise ExtensionCommitError("Failed to register standalone V4 decode") from exc


def extension_spec():
    return ExtensionSpec(name="das-hcu-dsv4-decode", api_version=1, priority=104,
                         capabilities=frozenset({CAPABILITY}), activate=activate,
                         check_health=check_health, **dsv4_prefill._ROLE_OPTIONS)
