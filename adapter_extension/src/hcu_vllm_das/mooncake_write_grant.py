# SPDX-License-Identifier: Apache-2.0
"""One-shot destination write grants for Mooncake Layer Split and HY4 Layerwise."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
from itertools import count
import secrets
import threading
from types import SimpleNamespace
import weakref

import msgspec
import zmq
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as core


MAX_GRANTS = 8192
MAX_CLEANUP_GRANTS = 64
MAX_RELEASE_ORIGINS = 2 * MAX_GRANTS
CLEANUP_OFFER = 'release_only'
_CANCEL_RETRY_DELAY = 0.05


class Command(msgspec.Struct, array_like=True):
    operation: str
    engine: str
    ticket: str
    data: bytes
    release_id: bytes = b''
    release_retry: bool = False


class Reply(msgspec.Struct, array_like=True):
    state: str
    ticket: str
    result: bytes = b''


class SenderQueue:
    """Stamp Core's incoming frames before queue backpressure or a sleep."""

    def __init__(self, queue, owner):
        self._queue = queue
        self._owner = weakref.proxy(owner)

    def put(self, frame):
        return self._queue.put((*frame, self._owner._registration))

    def put_nowait(self, frame):
        return self._queue.put_nowait((*frame, self._owner._registration))

    async def get(self):
        frame = await self._queue.get()
        # Already queued Core pairs have no proven OPEN generation. Existing
        # COMMIT and CANCEL messages still carry their own ticket.
        return (*frame, None) if len(frame) == 2 else frame

    def __getattr__(self, name):
        return getattr(self._queue, name)


@dataclass
class Grant:
    digest: bytes
    registration: Registration
    cleanup_only: bool = False
    timer: asyncio.TimerHandle | None = None
    committed: bool = False
    cancelled: bool = False
    task: asyncio.Task | None = None
    writers: set[str] = field(default_factory=set)
    preparing: asyncio.Task | None = None
    interrupted: bool = False
    release_id: bytes = b''

    async def prepare(self, operation):
        """Allow shutdown to interrupt only the pre-submission part of a pull."""
        self.preparing = task = asyncio.current_task()
        try:
            return await operation
        except asyncio.CancelledError:
            # Only consume our own shutdown signal, never a peer cancellation.
            if not self.interrupted:
                raise
            if task.uncancel() or self.cancelled:
                raise
            return None
        finally:
            self.preparing = None
            self.interrupted = False

    def interrupt_preparation(self):
        # Sender loop only. Cancelling an executor Future cannot stop DMA.
        task = self.preparing
        if task is not None and not self.writers and not task.cancelling():
            self.interrupted = task.cancel()


class Grants:
    """Sender-loop only. Only OPEN can mint a ticket; it has no page addresses."""

    def __init__(self):
        # Keep this sequence for the sender's lifetime. A retired ticket
        # must still answer CLOSED after sleep/wake if D lost the reply.
        # Each live grant pins its original, permanently closable registration.
        self.epoch = secrets.token_hex(24)
        self.issued = 0
        self.live: dict[str, Grant] = {}
        self.release_origins: dict[bytes, tuple[Registration, asyncio.TimerHandle]] = {}

    def issue(self, digest, registration, *, cleanup_only=False, release_id=b'', release_retry=False):
        if len(digest) != 32:
            return Reply('refused', '')
        if release_retry and (not cleanup_only or not release_id):
            return Reply('invalid', '')
        if release_id:
            if len(release_id) != 16:
                return Reply('invalid', '')
            # Pin the first OPEN even when admission fails or the issued
            # reply is lost. Only address-free retries can inherit its owner.
            origin = self.release_origins.get(release_id)
            if origin is not None:
                if not release_retry:
                    return Reply('invalid', '')
                registration = origin[0]
            else:
                # An OPEN lost before arrival leaves no evidence of its
                # generation. After a wake, never guess the current one.
                if release_retry and registration.resumed:
                    return Reply('invalid', '')
                if len(self.release_origins) >= MAX_RELEASE_ORIGINS:
                    return Reply('refused', '')
                timer = asyncio.get_running_loop().call_later(
                    envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT, self.release_origins.pop, release_id, None)
                self.release_origins[release_id] = registration, timer
        capacity = MAX_GRANTS + (MAX_CLEANUP_GRANTS if cleanup_only else 0)
        if len(self.live) >= capacity:
            return Reply('refused', '')
        self.issued += 1
        ticket = f'{self.epoch}:{self.issued}'
        grant = self.live[ticket] = Grant(digest, registration, cleanup_only=cleanup_only, release_id=release_id)
        # Expire only unused offers. A late COMMIT cannot recreate this ID.
        grant.timer = asyncio.get_running_loop().call_later(
            envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT, self.live.pop, ticket, None)
        return Reply('issued', ticket)

    def lookup(self, ticket):
        epoch, _, seq = ticket.partition(':')
        if (epoch != self.epoch or not seq.isascii() or not seq.isdecimal()
                or seq.startswith('0') or len(seq) > len(str(self.issued)) or not 0 < int(seq) <= self.issued):
            return None, Reply('unknown', ticket)
        grant = self.live.get(ticket)
        return grant, Reply('closed' if grant is None else 'pending', ticket)

    def commit(self, ticket, data):
        grant, reply = self.lookup(ticket)
        if grant is None or grant.committed:
            return None, reply
        if grant.digest != hashlib.sha256(data).digest():
            return None, Reply('invalid', ticket)
        grant.timer.cancel()
        grant.timer = None
        grant.committed = True
        return grant, None

    def cancel(self, ticket):
        grant, reply = self.lookup(ticket)
        if grant is None:
            return reply
        if not grant.committed:
            grant.timer.cancel()
            del self.live[ticket]
            return Reply('closed', ticket)
        grant.cancelled = True
        if grant.task is not None and not grant.task.done() and not grant.task.cancelling():
            grant.task.cancel()
        if grant.writers:
            # Once the transfer task has retired, these are the only requests
            # that can still be touched. An in-flight task cannot certify this.
            ids = msgspec.msgpack.encode(sorted(grant.writers)) if grant.task is None else b''
            return Reply('unknown', ticket, ids)
        return Reply('pending', ticket)

    def finish(self, ticket, grant):
        grant.task = None
        if grant.release_id and (origin := self.release_origins.pop(grant.release_id, None)):
            origin[1].cancel()
        if not grant.writers:
            self.live.pop(ticket, None)
        return Reply('unknown' if grant.writers else 'closed', ticket)


class Registration:
    """Interlock registration changes on the main thread with transport workers."""

    _generations = count()

    def __init__(self, *, resumed=False):
        self.resumed = resumed
        # Local ordering only. A delayed sender may observe multiple closed
        # registrations and cannot tell which came first from open alone.
        self.generation = next(self._generations)
        self.lock = threading.Condition()
        self.active = 0
        self.open = True
        # Receiver-loop only. Never cancel recovery tasks: they own the
        # reference until the peer confirms that the pages are safe to reuse.
        self.receivers: set[asyncio.Task] = set()

    def cancel_receivers(self):
        for task in self.receivers:
            if not task.cancelling():
                task.cancel()

    def acquire(self):
        with self.lock:
            if not self.open:
                return False
            self.active += 1
            return True

    def retain_for_reply(self):
        """Keep a draining sender alive without reopening write admission."""
        with self.lock:
            if not self.active:
                return False
            self.active += 1
            return True

    def release(self):
        with self.lock:
            self.active -= 1
            if not self.active:
                self.lock.notify_all()

    def stop_admission(self):
        """Close the gate before notifying loop-owned waiters."""
        with self.lock:
            self.open = False
            return self.active

    def drain(self, timeout):
        """Permanently stop admission and wait for confirmed write completions."""
        with self.lock:
            self.open = False
            if not self.lock.wait_for(lambda: not self.active, timeout=timeout):
                raise RuntimeError(
                    f'{self.active} Mooncake write grants are not drained; keeping KV storage registered')

    def close(self):
        with self.lock:
            if self.active:
                raise RuntimeError(f'{self.active} Mooncake write grants are not drained')
            self.open = False


class GrantSender:
    """Handle the grant envelope. Subclasses own dispatch and KV lifetimes."""

    _grants: Grants | None = None

    @property
    def sender_worker_queue(self):
        return self._sender_worker_queue

    @sender_worker_queue.setter
    def sender_worker_queue(self, queue):
        # Core enqueues raw frames. Only grant senders need to stamp OPEN.
        self._sender_worker_queue = SenderQueue(queue, self) if self._grants is not None else queue

    def _grants_closed(self):
        return not self._registration.open

    def _release_transfer(self, tid, registration):
        # Only Layer Split can retire pending releases on a closed source.
        return False

    def _abort_pull(self, meta, grant):
        """Allow a sender to retire leases missed by per-request cleanup."""

    async def _send_error(self, identity, sock, exc):
        core.logger.exception('Error processing Mooncake pull')
        response = core.MooncakeXferResponse(status=core.MooncakeXferResponseStatus.ERROR, err_msg=str(exc))
        try:
            await sock.send_multipart((identity, self._encoder.encode(response)))
        except Exception:
            core.logger.exception('Could not send Mooncake pull error response')

    async def _grant_message(self, identity, sock, encoded, *, received_registration=...):
        if received_registration is ...:  # Direct delivery without queuing.
            received_registration = self._registration
        command = msgspec.msgpack.decode(encoded, type=Command)
        ticket = command.ticket

        async def respond(frame):
            await sock.send_multipart((identity, self._encoder.encode(frame)))

        if command.engine != self.engine_id:
            await respond(Reply('unknown', ticket))
        elif command.operation == 'open':
            if received_registration is None:
                await respond(Reply('invalid', ''))
                return
            if self._grants_closed() and ticket != CLEANUP_OFFER:
                await respond(Reply('refused', ''))
                return
            await respond(self._grants.issue(
                command.data, received_registration, cleanup_only=ticket == CLEANUP_OFFER,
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
                await respond(Reply('result', ticket, parts[1]))

            async def retry_releases(req_ids):
                # Leave the origin for the release-only retry. The write
                # portion of this grant may finish before or after that retry.
                grant.release_id = b''
                await respond(Reply('retry_releases', ticket, self._encoder.encode(req_ids)))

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
                    await respond(Reply('result', ticket, self._encoder.encode(response)))
                else:
                    await respond(closed)
                return

            async def transfer():
                wire = SimpleNamespace(send_multipart=result, retry_releases=retry_releases)
                try:
                    await self._dispatch_pull(identity, wire, meta, grant)
                except Exception:
                    core.logger.exception('Mooncake pull failed for grant %s', ticket)
                    self._abort_pull(meta, grant)
                else:
                    if not grant.writers:
                        return
                # Prompt D to cancel this ticket without claiming that writes
                # have drained. Only finish() can retire a writer-free grant.
                await respond(Reply('unknown', ticket))

            task = grant.task = asyncio.create_task(transfer())

            def finish(task):
                self._grants.finish(ticket, grant)
                if registration is not None and not grant.writers:
                    registration.release()
                if task.cancelled():
                    # CANCEL can arrive before transfer() even starts.
                    self._abort_pull(meta, grant)
                elif (exc := task.exception()) is not None:
                    core.logger.error('Mooncake grant transfer failed: %s', exc)

            task.add_done_callback(finish)
            return task
        else:
            await respond(Reply('invalid', ticket))

    async def _sender_worker(self, sock):
        if self._grants is None:
            return await super()._sender_worker(sock)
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


def dealer(worker, addr):
    sock = worker.async_zmq_ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    timeout_ms = int((envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60) * 1000)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.connect(addr)
    return sock


async def send(sock, operation, engine, ticket='', data=b'', *, release_id=b'', release_retry=False):
    await sock.send(msgspec.msgpack.encode(Command(operation, engine, ticket, data, release_id, release_retry)))


async def reply(sock, ticket=None):
    result = msgspec.msgpack.decode(await sock.recv(), type=Reply)
    if ticket is not None and result.ticket != ticket:
        raise ValueError('Mooncake reply does not match the destination grant')
    return result


async def wait_closed(worker, addr, engine, ticket, settle_unsubmitted):
    delay = _CANCEL_RETRY_DELAY
    while True:
        try:
            with dealer(worker, addr) as sock:
                await send(sock, 'cancel', engine, ticket)
                frame = await reply(sock, ticket)
                if frame.state == 'closed':
                    return
                if frame.state == 'unknown' and frame.result:
                    writers = msgspec.msgpack.decode(frame.result, type=set[str])
                    if writers and settle_unsubmitted(writers):
                        return
        except (zmq.ZMQError, ValueError, msgspec.DecodeError):
            pass
        await asyncio.sleep(delay)
        delay = min(5, delay * 2)


async def receive(worker, addr, pull_metas):
    # The caller owns this dict for this peer alone. Every receive frame must
    # share it so that settling a request can free its metadata immediately.
    first = next(iter(pull_metas.values()))
    engine = first.remote_engine_id
    registration = getattr(first, 'hcu_registration', worker._registration)
    del first
    loop = asyncio.get_running_loop()
    budget = envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
    deadline = loop.time() + budget
    # The default socket timeout outlasts the entire cleanup budget. Leave
    # room for a fresh handshake if the initial OPEN is silently lost.
    first_open_deadline = deadline - budget / 2
    # Shared by every retry and the cleanup subset of a mixed grant.
    # The metadata digest changes when write requests drop out.
    release_id = secrets.token_bytes(16) if any(not p.local_block_ids for p in pull_metas.values()) else b''

    async with asyncio.TaskGroup() as tasks:
        def defer_cleanup(releases):
            tasks.create_task(attempts(releases, delay=0.05))

        async def attempts(pulls, delay=0):
            while pulls:
                if delay:
                    if loop.time() + delay >= deadline:
                        worker._handle_failed_recv(pulls, list(pulls), 'Mooncake cleanup retry timeout')
                        return
                    try:
                        await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        worker._handle_failed_recv(pulls, list(pulls), 'Mooncake cleanup cancelled')
                        raise
                try:
                    # Retry batches contain only release notifications. Their
                    # socket I/O shares the backoff budget, independent of KV writes.
                    async with asyncio.timeout_at(deadline if delay else None):
                        pulls = await _receive_once(worker, addr, engine, registration, pulls, defer_cleanup,
                                                    release_id=release_id, release_retry=bool(delay),
                                                    open_deadline=None if delay else first_open_deadline)
                except TimeoutError:
                    # _receive_once already settled the notifications on cancellation.
                    return
                delay = min(5, 2 * delay) if delay else 0.05

        await attempts(pull_metas)


async def _receive_once(worker, addr, engine, registration, remaining, defer_cleanup, *,
                        release_id=b'', release_retry=False, open_deadline=None):
    write_ids = {req for req, pull in remaining.items() if pull.local_block_ids}
    remaining_writes = len(write_ids)

    def settle(req, reason=None):
        nonlocal remaining_writes
        pull = remaining.pop(req)
        if pull.local_block_ids:
            remaining_writes -= 1
        if reason is not None:
            pull.hcu_owner_error = reason or 'Mooncake transfer failed'
        # Neither failed_recving nor invalid_block_ids may escape before the
        # last possible writer is closed. Both can trigger scheduler reuse.
        failure = getattr(pull, 'hcu_owner_error', None)
        if failure and pull.pull_tasks_count == 1:
            worker._handle_failed_recv({req: pull}, [req], failure)
        else:
            worker._complete_pull_task(pull)

    def settle_writes(reason):
        for req in write_ids:
            settle(req, reason)

    def settle_unsubmitted(writers):
        if not writers.issubset(write_ids):
            raise ValueError('Invalid writer IDs in Mooncake cancellation reply')
        for req in remaining.keys() - writers:
            settle(req, 'Mooncake transfer ended without a confirmed result')
        return not remaining

    def release_ids(frame):
        ids = msgspec.msgpack.decode(frame.result, type=list[str])
        if (not ids or len(set(ids)) != len(ids)
                or any(req not in remaining or remaining[req].local_block_ids for req in ids)):
            raise ValueError('Invalid retryable Mooncake release IDs')
        return ids

    def settle_result(frame):
        if frame.state != 'result':
            raise ValueError(f'Mooncake grant result unavailable: {frame.state}')
        result = worker._xfer_resp_decoder.decode(frame.result)
        if result.status not in (core.MooncakeXferResponseStatus.FINISH,
                                 core.MooncakeXferResponseStatus.CONTINUE):
            raise ValueError(result.err_msg or 'Invalid Mooncake transfer layout')
        ok, errors = result.ok_reqs or [], result.err_reqs or []
        ids = ok + errors
        if len(set(ids)) != len(ids) or not set(ids).issubset(remaining):
            raise ValueError('Invalid request IDs in Mooncake grant result')
        if not ids or (result.status == core.MooncakeXferResponseStatus.FINISH
                       and len(ids) != len(remaining)):
            raise ValueError('Incomplete Mooncake grant result')
        for req in ok:
            settle(req)
        for req in errors:
            settle(req, result.err_msg or 'KV load failed')

    async def cancel_committed():
        # The owner may have sent FINISH just before shutting down. The
        # original DEALER is the only connection that can receive it.
        with handoff:
            try:
                await send(sock, 'cancel', engine, ticket)
                frame = await pending
                while True:
                    # A transfer error can prompt cancellation just before the
                    # owner handles our CANCEL. Its reply uses this same DEALER.
                    notified = frame.state == 'unknown' and not frame.result
                    if notified:
                        # Spend at most one retry interval on the original socket.
                        async with asyncio.timeout(_CANCEL_RETRY_DELAY):
                            frame = await reply(sock, ticket)
                    if frame.state == 'closed':
                        return True
                    if frame.state == 'unknown':
                        if frame.result:
                            writers = msgspec.msgpack.decode(frame.result, type=set[str])
                            if writers:
                                return settle_unsubmitted(writers)
                        return False
                    if frame.state == 'retry_releases':
                        for req in release_ids(frame):
                            settle(req, 'Mooncake receive cancelled')
                    else:
                        settle_result(frame)
                    if not remaining_writes:
                        return True
                    if notified:
                        # A partial result cannot certify the remaining pages.
                        return False
                    frame = await reply(sock, ticket)
            except (TimeoutError, zmq.ZMQError, ValueError, msgspec.DecodeError):
                return False
            finally:
                # A send failure can leave the shielded receive outstanding.
                if not pending.done():
                    pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    handoff = None
    has_pages = bool(remaining_writes)
    receiver = None
    exposed = False
    awaiting_offer = False
    ticket = None
    try:
        # OPEN carries no addresses. Do not hold a reference during this
        # handshake, or for cleanup-only traffic at any stage.
        raw = worker._encoder.encode(worker._build_pull_metadata(remaining, include_layout=has_pages))
        awaiting_offer = True
        with ExitStack() as connection:
            sock = connection.enter_context(dealer(worker, addr))
            # Do not shorten the timeout for data-only pulls or for COMMIT.
            async with asyncio.timeout_at(open_deadline if len(remaining) > remaining_writes else None):
                digest = hashlib.sha256(raw).digest()
                if release_id:
                    await send(sock, 'open', engine, ticket='' if has_pages else CLEANUP_OFFER,
                               data=digest, release_id=release_id, release_retry=release_retry)
                else:
                    await send(sock, 'open', engine, data=digest)
                offer = await reply(sock)
            awaiting_offer = False
            if offer.state == 'refused':
                settle_writes('Owner refused Mooncake destination grant')
                return remaining
            if offer.state != 'issued' or not offer.ticket:
                raise ValueError('Owner refused Mooncake destination grant')
            ticket = offer.ticket
            if has_pages:
                if not registration.acquire():
                    settle_writes('Mooncake destination registration closed')
                    # No COMMIT was sent. Confirm cancellation when reachable;
                    # the owner still expires unused offers if the link is down.
                    try:
                        async with asyncio.timeout(1.0):
                            await send(sock, 'cancel', engine, ticket)
                            await reply(sock, ticket)
                    except (TimeoutError, zmq.ZMQError, ValueError):
                        pass
                    return remaining
                # No await between acquire and tracking: a shutdown callback
                # queued on this loop cannot miss an admitted COMMIT.
                receiver = asyncio.current_task()
                registration.receivers.add(receiver)
                exposed = True  # An interrupted send has an ambiguous delivery result.
            try:
                await send(sock, 'commit', engine, ticket, raw)
            finally:
                del raw
            while remaining:
                if exposed:
                    # Do not discard a reply already delivered to the receive
                    # future when shutdown cancels this task.
                    pending = asyncio.create_task(reply(sock, ticket))
                    try:
                        frame = await asyncio.shield(pending)
                    except asyncio.CancelledError:
                        handoff = connection.pop_all()
                        raise
                else:
                    frame = await reply(sock, ticket)
                if frame.state == 'closed':
                    exposed = False
                    raise ValueError('Owner closed grant without a result')
                if frame.state == 'retry_releases':
                    # P did not record these no-page releases. Their retry
                    # must not wait for any unrelated writes in this grant.
                    ids = release_ids(frame)
                    releases = {req: remaining.pop(req) for req in ids}
                    if not remaining:
                        exposed = False
                        return releases
                    defer_cleanup(releases)
                    continue
                settle_result(frame)
                if receiver is not None and not remaining_writes:
                    registration.receivers.discard(receiver)
                    receiver = None
                    exposed = False
                    registration.release()
            exposed = False
    except asyncio.CancelledError:
        exposed = exposed and bool(remaining_writes)
        if not exposed:
            for req in tuple(remaining):
                settle(req, 'Mooncake receive cancelled')
        raise
    except Exception as exc:
        if awaiting_offer:
            # P has no transfer IDs or destination addresses yet. Only retry
            # releases. A failed COMMIT send is already ambiguous, even for
            # cleanup-only grants where no destination pages were exposed.
            settle_writes(str(exc) or 'Mooncake OPEN failed')
            return remaining
        exposed = exposed and bool(remaining_writes)
        if exposed:
            # Already closing this ticket; shutdown must not restart the handshake.
            registration.receivers.discard(receiver)
            core.logger.warning('Holding destination pages while closing Mooncake grant %s: %s', ticket, exc)
            await wait_closed(worker, addr, engine, ticket, settle_unsubmitted)
            exposed = False
        for req in tuple(remaining):
            settle(req, str(exc))
    finally:
        if receiver is not None:
            registration.receivers.discard(receiver)
        if receiver is not None and not exposed:
            registration.release()
        elif exposed:
            # Cancellation during COMMIT/receive/recovery must not free pages.
            # The worker keeps recovery alive independently of the request.
            async def recover():
                if handoff is None or not await cancel_committed():
                    await wait_closed(worker, addr, engine, ticket, settle_unsubmitted)
                for req in tuple(remaining):
                    settle(req, 'Mooncake receive cancelled')
                registration.release()

            task = asyncio.create_task(recover())
            worker._grant_recoveries.add(task)
            task.add_done_callback(worker._grant_recoveries.discard)
