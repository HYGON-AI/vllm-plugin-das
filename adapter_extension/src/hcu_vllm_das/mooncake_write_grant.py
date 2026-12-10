# SPDX-License-Identifier: Apache-2.0
"""One-shot destination write grants for the Layer Split Mooncake socket."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import secrets
import threading

import msgspec
import zmq
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as core


MAX_GRANTS = 8192
MAX_CLEANUP_GRANTS = 64
CLEANUP_OFFER = 'release_only'


class Command(msgspec.Struct, array_like=True):
    operation: str
    engine: str
    ticket: str
    data: bytes


class Reply(msgspec.Struct, array_like=True):
    state: str
    ticket: str
    result: bytes = b''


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


class Grants:
    """Sender-loop only. Only OPEN can mint a ticket; it has no page addresses."""

    def __init__(self):
        self.epoch = secrets.token_hex(24)
        self.issued = 0
        self.live: dict[str, Grant] = {}

    def issue(self, digest, registration, *, cleanup_only=False):
        capacity = MAX_GRANTS + (MAX_CLEANUP_GRANTS if cleanup_only else 0)
        if len(digest) != 32 or len(self.live) >= capacity:
            return Reply('refused', '')
        self.issued += 1
        ticket = f'{self.epoch}:{self.issued}'
        grant = self.live[ticket] = Grant(digest, registration, cleanup_only=cleanup_only)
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
        if not grant.writers:
            self.live.pop(ticket, None)
        return Reply('unknown' if grant.writers else 'closed', ticket)


class Registration:
    """Interlock registration changes on the main thread with transport workers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.open = True

    def acquire(self):
        with self.lock:
            if not self.open:
                return False
            self.active += 1
            return True

    def release(self):
        with self.lock:
            self.active -= 1

    def close(self):
        with self.lock:
            if self.active:
                raise RuntimeError(f'{self.active} Mooncake write grants are not drained')
            self.open = False


def dealer(worker, addr):
    sock = worker.async_zmq_ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    timeout_ms = int((envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60) * 1000)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.connect(addr)
    return sock


async def send(sock, operation, engine, ticket='', data=b''):
    await sock.send(msgspec.msgpack.encode(Command(operation, engine, ticket, data)))


async def reply(sock, ticket=None):
    result = msgspec.msgpack.decode(await sock.recv(), type=Reply)
    if ticket is not None and result.ticket != ticket:
        raise ValueError('Mooncake reply does not match the destination grant')
    return result


async def wait_closed(worker, addr, engine, ticket, settle_unsubmitted):
    delay = 0.05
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
    first = next(iter(pull_metas.values()))
    engine = first.remote_engine_id
    registration = getattr(first, 'hcu_registration', worker._registration)
    delay = 0.05
    while pull_metas:
        pull_metas = await _receive_once(worker, addr, engine, registration, pull_metas)
        if pull_metas:
            # Only an explicitly refused OPEN reaches this point: no COMMIT
            # or release side effect was possible. Do not pin a registration
            # or keep a socket open while waiting for cleanup capacity.
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                worker._handle_failed_recv(pull_metas, list(pull_metas), 'Mooncake cleanup cancelled')
                raise
            delay = min(5, 2 * delay)


async def _receive_once(worker, addr, engine, registration, pull_metas):
    remaining = dict(pull_metas)

    def settle(req, reason=None):
        pull = remaining.pop(req)
        if reason is not None:
            pull.hcu_owner_error = reason or 'Mooncake transfer failed'
        # Neither failed_recving nor invalid_block_ids may escape before the
        # last possible writer is closed. Both can trigger scheduler reuse.
        failure = getattr(pull, 'hcu_owner_error', None)
        if failure and pull.pull_tasks_count == 1:
            worker._handle_failed_recv({req: pull}, [req], failure)
        else:
            worker._complete_pull_task(pull)

    def settle_unsubmitted(writers):
        if not writers.issubset(pull_metas):
            raise ValueError('Invalid writer IDs in Mooncake cancellation reply')
        for req in remaining.keys() - writers:
            settle(req, 'Mooncake transfer ended without a confirmed result')
        return not remaining

    if not registration.acquire():
        for req in tuple(remaining):
            settle(req, 'Mooncake destination registration closed')
        return

    exposed = False
    ticket = None
    try:
        # Full layout binds the ticket to the actual addresses as well as the
        # registration generation, page tables, transfers and decode request IDs.
        has_pages = any(pull.local_block_ids for pull in remaining.values())
        raw = worker._encoder.encode(worker._build_pull_metadata(remaining, include_layout=has_pages))
        with dealer(worker, addr) as sock:
            await send(sock, 'open', engine, ticket='' if has_pages else CLEANUP_OFFER,
                       data=hashlib.sha256(raw).digest())
            offer = await reply(sock)
            if offer.state == 'refused':
                for req, pull in pull_metas.items():
                    if pull.local_block_ids:
                        settle(req, 'Owner refused Mooncake destination grant')
                return remaining
            if offer.state != 'issued' or not offer.ticket:
                raise ValueError('Owner refused Mooncake destination grant')
            ticket = offer.ticket
            exposed = True  # An interrupted send has an ambiguous delivery result.
            await send(sock, 'commit', engine, ticket, raw)
            while remaining:
                frame = await reply(sock, ticket)
                if frame.state == 'closed':
                    exposed = False
                    raise ValueError('Owner closed grant without a result')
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
            exposed = False
    except asyncio.CancelledError:
        exposed = exposed and any(pull.local_block_ids for pull in remaining.values())
        if not exposed:
            for req in tuple(remaining):
                settle(req, 'Mooncake receive cancelled')
        raise
    except Exception as exc:
        exposed = exposed and any(pull.local_block_ids for pull in remaining.values())
        if exposed:
            core.logger.warning('Holding destination pages while closing Mooncake grant %s: %s', ticket, exc)
            await wait_closed(worker, addr, engine, ticket, settle_unsubmitted)
            exposed = False
        for req in tuple(remaining):
            settle(req, str(exc))
    finally:
        if not exposed:
            registration.release()
        else:
            # Cancellation during COMMIT/receive/recovery must not free pages.
            # The worker keeps recovery alive independently of the request.
            async def recover():
                await wait_closed(worker, addr, engine, ticket, settle_unsubmitted)
                for req in tuple(remaining):
                    settle(req, 'Mooncake receive cancelled')
                registration.release()

            task = asyncio.create_task(recover())
            worker._grant_recoveries.add(task)
            task.add_done_callback(worker._grant_recoveries.discard)
