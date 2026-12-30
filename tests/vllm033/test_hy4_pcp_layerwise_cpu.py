# SPDX-License-Identifier: Apache-2.0
"""Exercise the producer loop and real thread-pool dispatch without a device."""

import asyncio
import threading
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.environment import mooncake_layerwise_interval
from hcu_vllm_das import hy4_pcp_layerwise as layerwise
from hcu_vllm_das.hy4_pcp_layerwise import LayerwiseSender, UnconfirmedWrite, snapshot


def test_producer_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_MOONCAKE_LAYERWISE", raising=False)
    monkeypatch.delenv("VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS", raising=False)
    assert mooncake_layerwise_interval({}) == 0
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_LAYERWISE", "1")
    assert mooncake_layerwise_interval({}) == 8
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_LAYERWISE_MAX_LAYERS", "4")
    assert mooncake_layerwise_interval({}) == 4
    assert mooncake_layerwise_interval({"transfer_mode": "request"}) == 0
    assert mooncake_layerwise_interval({"transfer_mode": "layerwise",
                                        "layerwise_transfer_interval": 1}) == 1
    for interval in [0, -1, True, 1.2]:
        with pytest.raises(ValueError):
            mooncake_layerwise_interval({"layerwise_transfer_interval": interval})


def chunk(computed, scheduled, groups, prompt=13, tid="x"):
    request = NS(num_computed_tokens=computed, num_prompt_tokens=prompt,
                 kv_transfer_params={"transfer_id": tid})
    return snapshot(request, scheduled, groups, 4, prompt - 1)


def step(*chunks, final=None, abort=None):
    return NS(prefill_chunks=chunks, reqs_to_send=final or {},
              reqs_not_processed=set(abort or {}), aborted_sends=abort or {})


class Producer:
    def __init__(self, interval=2, owns=lambda tid: True):
        self.sender_loop = asyncio.get_running_loop()
        self._sender_executor = None
        self._ready_send_slots = asyncio.Semaphore(1)
        self.finished_sending_reqs = set()
        self.events = []
        self.writes = asyncio.Queue()
        self.sender = LayerwiseSender(self, interval, owns, self.record, 2)
        self.sender.layers = frozenset((0, 1, 2))
        self.regions = [(NS(layer_index=i, group_index=0), i) for i in (0, 0, 1, 2)]

    def record(self):
        event = threading.Event()
        self.events.append(event)
        return NS(synchronize=event.set)

    async def _build_transfer_params(self, ready, meta, local, peer):
        [(rid, request)] = ready
        assert tuple(region.layer_index for region in local) == peer
        return request.local_block_ids, meta.req_blocks[rid][1], peer, [], None

    def _send_blocks(self, session, src, dst, layers):
        self.sender_loop.call_soon_threadsafe(self.writes.put_nowait, (src, dst, layers))
        return 0

    def pull(self, groups, tid="x"):
        meta = NS(req_blocks={"d": (tid, groups)}, remote_hostname="d", remote_port=1)
        self.grant = NS(cancelled=False, registration=NS(open=True), writers=set())
        return asyncio.create_task(self.sender.send(meta, "d", self.regions, self.grant))

    async def next_write(self):
        return await asyncio.wait_for(self.writes.get(), 2)


def test_chunked_suffix_and_delayed_ack():
    async def run():
        p = Producer()
        s = p.sender
        pull = p.pull([[21, 22], [30, 31, 32]])
        s.begin(step(chunk(0, 9, [[10, 11, 12], [15, 16, 17]])))
        s.layer_done(0)
        s.layer_done(0)
        assert not p.events
        s.layer_done(1)
        assert await p.next_write() == ([[11], [15, 16]], [[21], [30, 31]], (0, 0, 1))
        assert p.events[0].is_set()
        s.layer_done(2)
        s.finish()
        assert await p.next_write() == ([[11], [15, 16]], [[21], [30, 31]], (2,))
        groups = [[10, 11, 12], [15, 16, 17]]
        s.begin(step(chunk(9, 4, groups)))
        s.layer_done(0)
        s.finish()  # missing hooks are covered by the end-of-forward fence
        assert await p.next_write() == ([[12], [17]], [[22], [32]], (0, 0, 1))
        assert await p.next_write() == ([[12], [17]], [[22], [32]], (2,))
        assert not pull.done() and not p.finished_sending_reqs
        s.begin(step(final={"p": ("x", groups)}))
        await pull
        assert p.finished_sending_reqs == {"p"} and not s.transfers
        assert p.writes.empty()

    asyncio.run(run())


@pytest.mark.parametrize("owns_a", [True, False], ids=["pcp0", "separate-owners"])
@pytest.mark.parametrize("prefix, dest", [(4, [21, 22]), (8, [21, 22]), (4, [22])])
def test_early_pull_waits_for_same_step_shared_prefix(owns_a, prefix, dest):
    async def run():
        p = Producer(1, lambda tid: owns_a or tid == "b")
        # B hits pages allocated to A in this step, before A has run.
        # With eight shared tokens, DFly commits only the two shared pages.
        pages = [1, 2] if prefix == 8 else [1, 3]
        pull = p.pull([dest], "b")
        p.sender.begin(step(chunk(0, 9, [[1, 2]], 9, "a"),
                            chunk(prefix, 9 - prefix, [pages], 9, "b")))
        await asyncio.sleep(0)  # Run the queued _begin before the first hook.
        assert not p.sender.transfers["b"].ready and p.writes.empty()
        for layer, regions in enumerate(((0, 0), (1,), (2,))):
            p.sender.layer_done(layer)
            assert await p.next_write() == ([pages[-len(dest):]], [dest], regions)
            assert p.events[layer].is_set()
        p.sender.finish()
        p.sender.begin(step(final={"req-b": ("b", [pages])}))
        await pull
        assert p.finished_sending_reqs == {"req-b"} and p.writes.empty()

    asyncio.run(run())


@pytest.mark.parametrize("dest", [[], [[]], [[7, 8]], [[], [7]]])
def test_late_pull_with_prefix_hits(dest):
    async def run():
        p = Producer(1, lambda tid: tid == "x")
        groups = [[1, 2], [3, 4]][:len(dest) or 1]
        if len(dest) == 2:
            p.regions[0][0].group_index = 1  # indexer only on layer 0
        p.sender.begin(step(chunk(0, 7, groups, 7)))
        p.sender.finish()
        p.sender.begin(step(final={"p": ("x", groups), "other": ("y", groups)}))
        await p.pull(dest)
        if len(dest) == 2:
            assert await p.next_write() == ([[], [4]], dest, (0,))
        elif any(dest):
            for layers in [(0, 0), (1,), (2,)]:
                assert await p.next_write() == (groups, dest, layers)
        assert p.writes.empty() and p.finished_sending_reqs == {"other", "p"}

    asyncio.run(run())


@pytest.mark.parametrize("blocks", [[], [[7]]])
def test_retired_pull_cannot_consume_a_retry(blocks):
    async def run():
        p = Producer()
        p.sender.begin(step(abort={"x": "old"}))
        p.sender.begin(step(chunk(0, 7, [[1, 2]], 7), chunk(0, 7, [[3, 4]], 7, "new")))
        p.sender.finish()
        p.sender.begin(step(final={"retry": ("x", [[1, 2]]), "fresh": ("new", [[3, 4]])}))
        with pytest.raises(ValueError, match="retired"):
            await p.pull(blocks)
        assert p.writes.empty() and p.finished_sending_reqs == {"old", "retry"}
        await p.pull([[7]], "new")
        assert (await p.next_write())[:2] == ([[4]], [[7]])

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["table", "destination", "expired", "event", "deadline"])
def test_failure_before_dma(monkeypatch, failure):
    async def run():
        p = Producer()
        clock = NS(now=10)
        monkeypatch.setattr(layerwise, "time", NS(monotonic=lambda: clock.now))
        p.xfer_stats = NS(record_kv_expired_req=lambda: None)

        def synchronize():
            if failure == "deadline":
                clock.now += 3
            if failure == "event":
                raise RuntimeError("device fence")

        p.sender.record_event = lambda: NS(synchronize=synchronize)
        p.sender.begin(step(chunk(0, 7, [[1, 2]], 7)))
        p.sender.finish()
        table = [[1, 3]] if failure == "table" else [[1, 2]]
        p.sender.begin(step(final={"p": ("x", table)}))
        await asyncio.sleep(0)
        if failure == "expired":
            clock.now += 3
            p.sender.expire()
        else:
            with pytest.raises((ValueError, RuntimeError, TimeoutError)):
                await p.pull([[7, 8, 9]] if failure == "destination" else [[7]])
        assert p.writes.empty() and p.finished_sending_reqs == {"p"}
        assert not p.sender.transfers and p.sender.fatal_error is None

    asyncio.run(run())


@pytest.mark.parametrize("case", ["fence", "abort", "exception", "error", "timeout", "cancel"])
def test_abort_and_dma_drain(case):
    async def run():
        p = Producer()
        started, release = asyncio.Event(), threading.Event()

        def block():
            p.sender_loop.call_soon_threadsafe(started.set)
            assert release.wait(5)

        def write(session, src, dst, layers):
            assert src == [[5]] and dst == [[7]]
            block()
            if case == "exception":
                raise RuntimeError("transport")
            return -1 if case == "error" else 0

        if case == "fence":
            p.sender.record_event = lambda: NS(synchronize=block)
        else:
            p._send_blocks = write
        stalled = case in ("timeout", "cancel")
        if stalled:
            p.sender.timeout = 0.2
        p.sender.begin(step(chunk(4, 1, [[5, 6, 7]])))
        pull = p.pull([[7, 8, 9]])
        p.sender.layer_done(0)
        p.sender.layer_done(1)
        try:
            await asyncio.wait_for(started.wait(), 2)
            p.sender.begin(step(abort={"x": "p"}))
            if case in ("fence", "error", "cancel"):
                p.grant.cancelled = True
                pull.cancel()
            await asyncio.sleep(0)
            assert not p.finished_sending_reqs and p.grant.writers == {"d"}
            if case == "cancel":
                pull.cancel()  # shutdown interrupts an already draining send
            if not stalled:
                release.set()
            if case in ("abort", "fence"):
                with pytest.raises(RuntimeError, match="cancelled"):
                    await pull
                assert p.finished_sending_reqs == {"p"} and not p.grant.writers
                assert p.writes.empty() and not p.sender.transfers
                return
            with pytest.raises(UnconfirmedWrite):
                await asyncio.wait_for(pull, 2)
        finally:
            release.set()
        await p.sender_loop.shutdown_default_executor()
        with pytest.raises(UnconfirmedWrite):
            p.sender.expire()
        assert p.grant.writers == {"d"} and not p.finished_sending_reqs

    asyncio.run(run())


def test_snapshot_85k_and_dfly_boundaries():
    req = NS(num_computed_tokens=0, num_prompt_tokens=85000,
             kv_transfer_params={"transfer_id": "t"})
    table = list(range(512))
    first = snapshot(req, 65536, [table], 128, 84999)
    table.extend(range(512, 665))
    req.num_computed_tokens = 65536
    last = snapshot(req, 85000 - 65536, [table], 128, 84999)
    assert first.ready == len(first.blocks[0]) == 512
    assert last.blocks[0][:512] == first.blocks[0]
    assert first.total == last.ready == 665
    assert chunk(0, 1, [[5]], 1).ready == 0
    assert chunk(0, 13, [[1, 2, 3, 4]]).blocks == ((1, 2, 3),)
    with pytest.raises(ValueError, match="Incomplete"):
        chunk(0, 13, [[1, 2]])
