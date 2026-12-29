# SPDX-License-Identifier: Apache-2.0
"""HY4 layerwise writes under a single destination grant per pull batch."""

import asyncio
import logging
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace

logger = logging.getLogger(__name__)

_MAX_RETIRED = 65536


class UnconfirmedWrite(RuntimeError):
    """A submitted transfer may still reference both peers' KV pages."""


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Layerwise pull deadline exceeded")
    return remaining


@dataclass(frozen=True)
class PrefillChunk:
    transfer_id: str
    blocks: tuple[tuple[int, ...], ...]
    total: int
    prefix: int
    ready: int


def snapshot(request, scheduled, groups, block_size, committed):
    """Only the last forward can publish a partially filled page."""
    computed = request.num_computed_tokens
    end = computed + scheduled
    total = (committed + block_size - 1) // block_size
    ready = total if end >= request.num_prompt_tokens else min(total, end // block_size)
    if not groups or any(len(group) < ready for group in groups):
        raise ValueError("Incomplete layerwise KV block table")
    return PrefillChunk(
        request.kv_transfer_params["transfer_id"],
        tuple(tuple(group[:ready]) for group in groups),
        total, min(computed // block_size, ready), ready,
    )


@dataclass
class _Transfer:
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    blocks: tuple = ()
    total: int | None = None
    # Per-layer high water marks. A late pull needs only the latest fence.
    ready: dict[int, tuple[int, object]] = field(default_factory=dict)
    final_id: str | None = None
    deadline: float = float("inf")
    attached: bool = False
    cancelled: bool = False
    error: str | None = None

    def update(self, blocks, total):
        if self.total is not None and (
            self.total != total or len(self.blocks) != len(blocks)
            or any(new[:len(old)] != old for old, new in zip(self.blocks, blocks))
        ):
            self.error = "Layerwise KV block table changed during prefill"
        self.blocks = blocks
        self.total = total
        self.changed.set()

    def check(self, grant):
        if self.cancelled or self.error or grant.cancelled or not grant.registration.open:
            raise RuntimeError(self.error or "Layerwise send cancelled before submission")

    def batches(self, sent, limit):
        # Layers with different high water marks need different block slices.
        # A late pull drains at most limit layers per slice on each pass.
        batches = defaultdict(dict)
        for layer, (end, event) in self.ready.items():
            start = sent[layer]
            if start < end and len(batches[start, end]) < limit:
                batches[start, end][layer] = event
        return batches


class LayerwiseSender:
    """Model thread records events. Only the sender loop mutates transfers."""

    def __init__(self, worker, interval, owns, record_event, timeout):
        self.worker = worker
        self.interval = interval
        self.owns = owns
        self.record_event = record_event
        self.timeout = timeout
        self.transfers = defaultdict(_Transfer)
        self._retired = OrderedDict()
        self.fatal_error = None
        self.active = ()
        self.layers = frozenset()
        self.remaining = set()
        self.pending = []

    def begin(self, metadata):
        chunks = tuple(c for c in metadata.prefill_chunks if self.owns(c.transfer_id))
        self.active = tuple(c for c in chunks if c.ready > c.prefix)
        self.remaining = set(self.layers) if self.active else set()
        self.pending.clear()
        prefix_event = self.record_event() if any(c.prefix for c in chunks) else None
        self.worker.sender_loop.call_soon_threadsafe(
            self._begin, metadata, chunks, prefix_event
        )

    def layer_done(self, layer):
        if layer not in self.remaining:
            return
        self.remaining.remove(layer)
        self.pending.append(layer)
        if len(self.pending) >= self.interval or not self.remaining:
            self._flush()

    def finish(self):
        # A missing hook must never publish a layer before forward ends.
        if self.remaining:
            logger.debug("Layerwise flushing unobserved layers after forward: %s", self.remaining)
            self.pending.extend(self.remaining)
            self.remaining.clear()
            self._flush()
        self.active = ()

    def _flush(self):
        self.worker.sender_loop.call_soon_threadsafe(
            self._publish, self.active, tuple(self.pending), self.record_event()
        )
        self.pending.clear()

    def _publish(self, chunks, layers, event):
        for chunk in chunks:
            state = self.transfers.get(chunk.transfer_id)
            if state is not None and not state.cancelled and not state.error:
                state.ready.update(dict.fromkeys(layers, (chunk.ready, event)))
                state.changed.set()

    def _retire(self, tid, req_id):
        self.transfers.pop(tid, None)
        # The proxy supplies a fresh ID per attempt. Keep a bounded grace
        # period for late pulls and cancellations before the first chunk.
        if self.owns(tid):
            self._retired[tid] = time.monotonic() + self.timeout
            self._retired.move_to_end(tid)
            if len(self._retired) > _MAX_RETIRED:
                self._retired.popitem(last=False)
        if req_id is not None:
            self.worker.finished_sending_reqs.add(req_id)

    def abort_unattached(self, tid):
        state = self.transfers.get(tid)
        if self.fatal_error is not None or tid in self._retired or (state and state.attached):
            return
        if state is not None and state.final_id is None:
            state.error = "Layerwise pull aborted"
        else:
            self._retire(tid, state.final_id if state else None)

    def _begin(self, metadata, chunks, prefix_event):
        if self.fatal_error is not None:
            return  # pin all leases until the worker stops
        for chunk in chunks:
            state = self.transfers[chunk.transfer_id]
            if chunk.transfer_id in self._retired:
                # Remember an early cancellation even if prefill outlives the ID.
                state.error = "Layerwise transfer already retired"
                continue
            state.update(chunk.blocks, chunk.total)
            if chunk.prefix:
                state.ready.update(dict.fromkeys(self.layers, (chunk.prefix, prefix_event)))

        for req_id, (tid, groups) in metadata.reqs_to_send.items():
            if not groups:  # Core's allocation placeholder
                continue
            if not self.owns(tid):
                self.worker.finished_sending_reqs.add(req_id)
                continue
            state = self.transfers[tid]
            if not state.attached and (state.error or tid in self._retired):
                # D cancelled before the scheduler published the final table.
                self._retire(tid, req_id)
                continue
            state.final_id = req_id
            state.deadline = time.monotonic() + self.timeout
            total = len(groups[0])
            if any(len(g) != total for g in groups) or any(
                state.ready.get(layer, (0,))[0] != total for layer in self.layers
            ):
                state.error = "Layerwise final KV table is incomplete"
            state.update(tuple(map(tuple, groups)), total)

        for tid in metadata.reqs_not_processed:
            req_id = metadata.aborted_sends.get(tid)
            state = self.transfers.get(tid)
            if state is not None and state.attached:
                state.cancelled = True
                state.final_id = req_id
                state.changed.set()
            else:
                self._retire(tid, req_id)

    async def check_idle(self):
        if self.transfers:
            raise RuntimeError("Layerwise KV leases are not drained")

    def wake_waiters(self):
        for state in self.transfers.values():
            state.changed.set()

    def expire(self):
        # Called by fetch_finished_sending_reqs on the sender loop. Propagate
        # transport failures to the model runner instead of recycling pages.
        if self.fatal_error is not None:
            raise self.fatal_error
        now = time.monotonic()
        while self._retired and next(iter(self._retired.values())) <= now:
            self._retired.popitem(last=False)
        for tid, state in list(self.transfers.items()):
            if not state.attached and state.deadline < now:
                logger.warning("Layerwise transfer %s expired without a pull", tid)
                self.worker.xfer_stats.record_kv_expired_req()
                self._retire(tid, state.final_id)

    async def send(self, meta, req_id, regions, grant, deadline=None):
        if self.fatal_error is not None:
            raise self.fatal_error
        if deadline is None:
            deadline = time.monotonic() + self.timeout
        tid, remote = meta.req_blocks[req_id]
        if tid in self._retired:
            raise ValueError("Layerwise transfer already retired")
        state = self.transfers[tid]
        if state.attached:
            raise ValueError("Duplicate layerwise pull")
        if time.monotonic() >= state.deadline:
            raise TimeoutError("Layerwise producer lease expired")
        state.attached = True
        # Keep the writer through gaps between layers. Only this request's
        # unconfirmed DMA may survive the enclosing TaskGroup.
        unconfirmed = False
        required = max(map(len, remote), default=0)
        if required:
            grant.writers.add(req_id)
        sent = dict.fromkeys(self.layers, 0)
        try:
            async with asyncio.timeout(_remaining(deadline)):
                while True:
                    _remaining(deadline)
                    state.check(grant)
                    state.changed.clear()
                    if state.total is not None and required > state.total:
                        raise ValueError("Layerwise destination exceeds committed prompt")
                    batches = state.batches(sent, self.interval) if required else {}
                    if not batches:
                        if state.final_id is not None:
                            return
                        await state.changed.wait()
                        continue
                    for (start, end), fences in batches.items():
                        await self._write(meta, req_id, regions, state, grant,
                                          start, end, fences, deadline)
                        sent.update(dict.fromkeys(fences, end))
        except UnconfirmedWrite as exc:
            unconfirmed = True
            self.fatal_error = exc
            raise
        except (Exception, asyncio.CancelledError) as exc:
            state.error = str(exc) or type(exc).__name__
            raise
        finally:
            if not unconfirmed:
                grant.writers.discard(req_id)
            state.attached = False
            if self.fatal_error is None and (
                state.final_id is not None or state.cancelled or state.total is None
            ):
                self._retire(tid, state.final_id)

    async def _write(self, meta, req_id, regions, state, grant, start, end, fences, deadline):
        tid, remote = meta.req_blocks[req_id]
        sources, targets = [], []
        for group, dest in zip(state.blocks, remote, strict=True):
            # D sends only its unmatched suffix. Align against the full prompt,
            # never against the number of blocks allocated in this step.
            offset = state.total - len(dest)
            first = max(start, offset)
            sources.append(list(group[first:end]))
            targets.append(dest[first - offset:max(0, end - offset)])
        # Prefix hits can leave a suffix in just the indexer group. A batch
        # containing only cached MLA layers then needs no descriptors.
        selected = [pair for pair in regions
                    if pair[0].layer_index in fences and sources[pair[0].group_index]]
        if not selected:
            return
        local, peer = zip(*selected)
        partial = SimpleNamespace(
            req_blocks={req_id: (tid, targets)}, remote_hostname=meta.remote_hostname,
            remote_port=meta.remote_port, remote_tp_rank=0, remote_tp_size=1,
        )
        worker = self.worker
        async with worker._ready_send_slots:
            state.check(grant)
            src, dst, sizes, errors, reason = await worker._build_transfer_params(
                [(req_id, SimpleNamespace(local_block_ids=sources))], partial, local, peer
            )
            if errors or not src:
                raise RuntimeError(reason or "Empty layerwise transfer plan")

            def write():
                for event in {id(e): e for e in fences.values()}.values():
                    event.synchronize()
                # An executor queue or a device fence can outlive the pull.
                # Check again immediately before submitting the actual DMA.
                _remaining(deadline)
                state.check(grant)
                if self.fatal_error is not None:
                    raise RuntimeError("Layerwise send cancelled before submission")
                session = f"{meta.remote_hostname}:{meta.remote_port}"
                try:
                    status = worker._send_blocks(session, src, dst, sizes)
                except Exception as exc:
                    raise UnconfirmedWrite(f"DMA drain unconfirmed for {tid}") from exc
                if status != 0:
                    raise UnconfirmedWrite(f"DMA drain unconfirmed for {tid} ({status})")

            loop = worker.sender_loop
            future = loop.run_in_executor(worker._sender_executor, write)
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                # Cancellation cannot stop DMA. Allow one more timeout to drain,
                # even if shutdown cancels the task again. Never release on doubt.
                drain_deadline = loop.time() + self.timeout
                while not future.done():
                    remaining = drain_deadline - loop.time()
                    if remaining <= 0:
                        future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
                        raise UnconfirmedWrite(f"DMA drain timed out for {tid}") from None
                    try:
                        await asyncio.wait((future,), timeout=remaining)
                    except asyncio.CancelledError:
                        continue
                future.result()
                raise
            logger.debug("Layerwise sent transfer_id=%s layers=%s blocks=[%d,%d)",
                         tid, list(fences), start, end)
