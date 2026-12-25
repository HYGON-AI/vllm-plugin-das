# SPDX-License-Identifier: Apache-2.0
"""DP-local V4 scheduling for colocated real-KV inference."""

import heapq
import os
from copy import copy
from functools import cached_property
from itertools import chain, islice
from time import monotonic

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import PriorityRequestQueue

from .dsv4_decode import _IDLE_EPOCH, _IDLE_LEASE_SECONDS, _IDLE_PREFILL, _IDLE_WINDOW


def _waiting_prefix(queue):
    if not isinstance(queue, PriorityRequestQueue):
        yield from queue
        return
    # v0.33's priority iterator copies the entire heap. Traverse just the
    # requested prefix in priority order without modifying the queue.
    heap = queue._heap
    frontier = [(heap[0], 0)] if heap else []
    while frontier:
        req, i = heapq.heappop(frontier)
        yield req
        for child in (2 * i + 1, 2 * i + 2):
            if child < len(heap):
                heapq.heappush(frontier, (heap[child], child))


class DSV4DecodeScheduler(AsyncScheduler):
    """Scale the prefill budget with outstanding prompts on this rank.

    Waiting requests and ongoing prefill chunks consume the prompt budget.
    Counting established decoders as prompts makes a lone new arrival stall
    every DP peer with a large HT step. Core tracks unfinished chunks in a
    set, including removal on completion, cancellation and preemption. The
    colocated V4 profile has no async KV loads overlapping the waiting queue.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Core pads a synchronous KV hit to one complete verification
        # group before applying the per-request cap. Never split that group.
        width = 1 + self.num_spec_tokens
        if 0 < self.scheduler_config.long_prefill_token_threshold < width:
            self.scheduler_config = copy(self.scheduler_config)
            self.scheduler_config.long_prefill_token_threshold = width

    @cached_property
    def _idle_hints_enabled(self):
        # The frontend hooks are installed once at plugin activation.
        return os.getenv("HCU_VLLM_DSV4_EXACT_DP_LOAD") == "1"

    def _idle_depth(self, req):
        # Preemption requeues the same Request, but the original idle
        # wave no longer describes its peers when it resumes.
        params = req.sampling_params
        if not params or not params.extra_args or req.num_preemptions:
            return 0
        depth = params.extra_args.get(_IDLE_PREFILL)
        # An explicitly selected scheduler can run without the frontend
        # hook. In that case no request can carry a trusted depth.
        if type(depth) is not int or depth < 1 or not self._idle_hints_enabled:
            return 0
        window = params.extra_args.get(_IDLE_WINDOW)
        if window is not None and (
                not isinstance(window, (tuple, list)) or len(window) != 2
                or type(window[0]) is not int or not 1 <= window[0] <= depth
                or depth - window[0] > 1 or type(window[1]) is not int or window[1] <= 0):
            return 0
        epoch = params.extra_args.get(_IDLE_EPOCH)
        if epoch is not None and (type(epoch) is not int or epoch <= self._dsv4_expired_epoch):
            return 0
        return depth

    _dsv4_expired_epoch = 0

    _dp_step = None
    _lease_epoch = 0
    _lease_until = 0.0

    def renew_idle(self, epoch):
        # A delayed renewal must never revive an expired or partial wave.
        if epoch != self._lease_epoch or epoch <= self._dsv4_expired_epoch:
            return
        now = monotonic()
        if now < self._lease_until:
            self._lease_until = now + _IDLE_LEASE_SECONDS

    def _idle_status(self, running, waiting):
        """Return alignment (None for ordinary traffic) and an optional shared cap."""
        chunks = len(self._inflight_prefills)
        depth = chunks + waiting
        aligned = (running == chunks and waiting == len(self.waiting)
                   and not (chunks and waiting))
        epoch = None
        # Only the runnable prefix can join this scheduling step. Never walk
        # an unbounded backlog looking for metadata on ordinary traffic.
        limit = self.scheduler_config.max_num_seqs
        aligned = aligned and depth <= limit
        window = None
        wave = chain(self._inflight_prefills, _waiting_prefix(self.waiting))
        for req in islice(wave, limit):
            params = req.sampling_params
            extra = params.extra_args if params else None
            tag = extra.get(_IDLE_EPOCH) if extra else None
            if type(tag) is int and self._idle_hints_enabled:
                if epoch is not None and epoch != tag:
                    aligned = False
                epoch = max(epoch or 0, tag)
            expected = self._idle_depth(req)
            layout = extra.get(_IDLE_WINDOW) if extra else None
            if expected and layout:
                metadata = (expected, *layout)
                if window is None:
                    window = metadata
                if window != metadata or not layout[0] <= depth <= expected:
                    aligned = False
            elif expected != depth or (chunks and tag is None):
                aligned = False

        if epoch is None:
            return (True if aligned else None), None
        now = monotonic()
        if aligned and self._lease_epoch != epoch:
            self._lease_epoch = epoch
            self._lease_until = now + _IDLE_LEASE_SECONDS
            self._lease_steps = 0
        share = None
        if aligned and window is not None:
            expected, _, shortest = window
            budget = min(self.scheduler_config.max_num_batched_tokens,
                         self.max_num_scheduled_tokens)
            share = budget // expected
            # Compare against both local grants and the global DP clock.
            # A late rank must not start counting from its first real ADD.
            # Wide batches reserve tick zero on every rank for collecting
            # ADDs. Only subsequent DP ticks can advance peer prefills.
            elapsed = (self._dp_step or 0) - int(expected > 2)
            self._lease_steps = max(self._lease_steps, elapsed) + 1
            aligned = (share >= 1 + self.num_spec_tokens
                       and (self._lease_steps - 1) * share < shortest)
        if not aligned or now >= self._lease_until:
            # A missing ADD may still arrive after this rank has started a
            # small chunk. Matching the depth later cannot undo that skew.
            self._dsv4_expired_epoch = max(self._dsv4_expired_epoch, epoch)
            return False, None
        return True, share

    _deferred_idle_batch = False

    def _poll_idle_batch(self, waiting):
        if not waiting or waiting != len(self.waiting):
            return False
        head = next(_waiting_prefix(self.waiting))
        depth = self._idle_depth(head)
        if depth <= 2:
            return False
        window = head.sampling_params.extra_args.get(_IDLE_WINDOW)
        if window and self._dp_step == 0:
            return True
        return waiting < (window[0] if window else depth)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        config = self.scheduler_config
        if not config.enable_chunked_prefill:
            return super().schedule(throttle_prefills)
        running, waiting = self.get_request_counts()
        prompts = waiting + len(self._inflight_prefills)
        threshold = self.scheduler_config.long_prefill_token_threshold
        # A fresh wide DP wave uses the first poll on *all* ranks, even
        # those already full. Other ranks can collect the remaining ADDs
        # without losing a prefill step. Never wait on a live decoder.
        defer = (not running and not self._deferred_idle_batch
                 and self._poll_idle_batch(waiting))
        self._deferred_idle_batch = defer
        if defer and self._dp_step == 0:
            return self._schedule_capped(throttle_prefills, 0, None)
        if not defer and (threshold <= 0 or not prompts):
            return super().schedule(throttle_prefills)
        # Outside the common first poll a dummy step advances peers too.
        # Revoke the epoch even if the next ADD completes the batch.
        status, cap = self._idle_status(running, waiting)
        if status is True:
            if cap is None:
                return super().schedule(throttle_prefills)
            # A lighter rank must not start decode ahead of its peers.
            # Core skips the per-request threshold for a single prompt,
            # so cap the step budget as well as the individual chunks.
            limit = min(self.max_num_scheduled_tokens, prompts * cap)
            return self._schedule_capped(throttle_prefills, limit, cap)
        small = prompts <= 2 or status is False

        # Core derives the adaptive floor from max_num_batched_tokens, not
        # max_num_scheduled_tokens. Keep worker capacity unchanged.
        budget = self.max_num_scheduled_tokens
        limit = min(budget, 2 * threshold) if small else budget
        chunks = len(self._inflight_prefills)
        decoders = running - chunks
        if not defer and not small and (not decoders or not chunks):
            return super().schedule(throttle_prefills)
        if not defer and (decoders or (small and prompts > 2)):
            # Core walks RUNNING before WAITING. Keep full verification
            # groups for decoders behind long chunks, even in a wide burst.
            width = 1 + self.num_spec_tokens
            reserve = decoders * width
            if small:
                # RUNNING chunks must leave room for WAITING prompts even
                # before there is a decoder. Ignore excess queue backlog.
                slots = min(prompts, max(1, config.max_num_seqs - decoders))
                limit = min(budget, max(limit, reserve + slots * width))
                available = limit - reserve
                share = available // slots
                if waiting == 1 and chunks and slots > chunks and len(self.waiting) == 1:
                    head = next(_waiting_prefix(self.waiting))
                    need = max(width, head.num_tokens - head.num_computed_tokens)
                    if need < share:
                        share = (available - need) // chunks
            else:
                share = (budget - reserve) // chunks
                # Preserve native adaptive scheduling whenever it fits.
                floor = (config.max_num_batched_tokens // (running + waiting)
                         if self.adaptive_long_prefill_threshold else 0)
                if max(threshold, floor) <= share:
                    return super().schedule(throttle_prefills)
            if share < width:
                return super().schedule(throttle_prefills)
            if share < threshold or not small:
                cap = share
        return self._schedule_capped(throttle_prefills, 0 if defer else limit, cap)

    def _schedule_capped(self, throttle_prefills, limit, cap):
        config = self.scheduler_config
        budget = self.max_num_scheduled_tokens
        adaptive = self.adaptive_long_prefill_threshold
        if cap is not None:
            # Keep the worker's shared SchedulerConfig untouched.
            self.scheduler_config = copy(config)
            self.scheduler_config.long_prefill_token_threshold = cap
        self.max_num_scheduled_tokens = limit
        self.adaptive_long_prefill_threshold = False
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.scheduler_config = config
            self.max_num_scheduled_tokens = budget
            self.adaptive_long_prefill_threshold = adaptive
