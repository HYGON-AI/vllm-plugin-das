# SPDX-License-Identifier: Apache-2.0
"""Local delivery of finished Layer Split P tables to Mooncake senders."""
from __future__ import annotations

import asyncio
import logging
import tempfile

import msgspec
import zmq

logger = logging.getLogger(__name__)


class PrefillHandoff(msgspec.Struct):
    step: int
    tables: dict[str, tuple[str, list[list[int]]]]


class PrefillHandoffPublisher:
    def __init__(self, owners):
        self._directory = tempfile.TemporaryDirectory(prefix='vllm-pd-', dir='/tmp')
        self.endpoints = tuple(
            f'ipc://{self._directory.name}/{rank}' for rank in range(owners)
        )
        self._sockets = []
        try:
            for endpoint in self.endpoints:
                socket = zmq.Context.instance().socket(zmq.PUSH)
                self._sockets.append(socket)
                socket.linger = 0
                socket.sndhwm = 16
                socket.bind(endpoint)
        except BaseException:
            self.close()
            raise

    def send(self, handoff):
        message = msgspec.msgpack.encode(handoff)
        for socket in self._sockets:
            try:
                socket.send(message, flags=zmq.DONTWAIT)
            except zmq.ZMQError:
                logger.debug('Using queued KV handoff for P step %d', handoff.step,
                             exc_info=True)

    def close(self):
        for socket in self._sockets:
            socket.close()
        self._sockets.clear()
        self._directory.cleanup()


class PrefillHandoffReceiver:
    """Join scheduler confirmation and the local GPU fence on the sender loop."""
    def __init__(self, publish, current_registration):
        self._publish = publish
        self._current_registration = current_registration
        self._retired = 0
        self._fences = {}
        self._submitted = set()
        self._tasks = set()

    def start(self, context, endpoint):
        self._listener = asyncio.create_task(self._listen(context, endpoint))

    async def _listen(self, context, endpoint):
        try:
            with context.socket(zmq.PULL) as socket:
                socket.linger = 0
                socket.connect(endpoint)
                decoder = msgspec.msgpack.Decoder(PrefillHandoff)
                while True:
                    self._submit(decoder.decode(await socket.recv()))
        except (zmq.ZMQError, msgspec.DecodeError):
            logger.exception('Local KV handoff listener failed. Using queued handoffs')

    def _fence(self, step):
        fence = self._fences.get(step)
        if fence is None:
            fence = self._fences[step] = asyncio.get_running_loop().create_future()
        return fence

    def record_fence(self, step, event, registration):
        if step > self._retired:
            fence = self._fence(step)
            if not fence.done():
                fence.set_result((event, registration))

    def _submit(self, handoff):
        step = handoff.step
        if step <= self._retired or step in self._submitted:
            return
        self._submitted.add(step)
        # The first arrival owns the step. In particular, a fallback queued
        # after wake must retain the original fence's registration even if
        # another sleep happens before the task runs.
        fence = self._fence(step)
        registration = fence.result()[1] if fence.done() else self._current_registration()
        task = asyncio.create_task(self._publish_after_write(handoff, fence, registration))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _publish_after_write(self, handoff, fence, registration):
        event, written_under = await fence
        # An already queued pre-sleep fence callback can run after the IPC
        # message. Never promote that fence to the current registration.
        if registration is self._current_registration():
            registration = written_under
        # Even discarded pages must not be recycled while GPU stores are
        # pending. Let the owner retire the allocation once the fence signals.
        while not event.query():
            await asyncio.sleep(0.001)
        await self._publish(handoff, registration)

    def retire(self, step, handoffs, fallback_event, registration):
        # The FIFO copy is authoritative too. Install it before rejecting
        # late IPC messages and removing bookkeeping for consumed steps.
        if step <= self._retired:
            return
        for handoff in handoffs:
            self.record_fence(handoff.step, fallback_event, registration)
            self._submit(handoff)
        self._retired = step
        self._submitted = {s for s in self._submitted if s > step}
        self._fences = {s: event for s, event in self._fences.items() if s > step}

    async def close(self):
        tasks = [self._listener, *self._tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
