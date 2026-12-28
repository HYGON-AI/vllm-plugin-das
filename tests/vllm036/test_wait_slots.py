import asyncio
from types import SimpleNamespace
import msgspec

import pytest

from hcu_vllm_das import mooncake_layer_split as connector
from test_mooncake_layer_split import cpu_sender, record_sender_pages, sender_queue, wire_commit, wire_result


def transfer(role, slots):
    return SimpleNamespace(kv_role=role, get_from_extra_config=lambda key, default: slots)


@pytest.mark.parametrize("slots", [False, -1, 0, 513, 3.5, "64"])
def test_invalid_slot_count(slots):
    with pytest.raises(ValueError):
        connector._sender_wait_slots(transfer("kv_producer", slots))


def test_default_and_consumers_unchanged():
    assert connector._sender_wait_slots(transfer("kv_producer", None)) is None
    assert connector._sender_wait_slots(transfer("kv_consumer", 160)) is None


@pytest.mark.parametrize("slots", [1, 32])
def test_wait_capacity_limits_unpublished_only(cpu_sender, slots):
    async def run():
        worker = cpu_sender
        worker._max_deferred_pulls = connector._sender_wait_slots(transfer("kv_producer", slots))
        pending = {f"wait{i}": [] for i in range(slots)}
        await record_sender_pages(worker, **pending, ready=[])
        await record_sender_pages(worker, ready=[[1]])
        async with sender_queue(worker) as io:
            for tid in pending:
                io.enqueue({tid: (tid, [[2]])})
            while len(worker._waiting_for_publication) < slots:
                await asyncio.sleep(0)
            io.enqueue({"over": ("extra", [[2]]), "fast": ("ready", [[2]])})
            # Both admission and ready-sibling delivery must precede publication.
            first = await io.next()
            assert first.err_reqs == ["over"]
            assert (await io.next()).ok_reqs == ["fast"]
            assert len(worker._waiting_for_publication) == slots
            assert "extra" not in worker.reqs_need_send
            await record_sender_pages(worker, **{tid: [[1]] for tid in pending})
            await io.join()
            assert not worker._waiting_for_publication and not worker._reserved_pull_count

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("concurrency", [64, 128])
@pytest.mark.parametrize("slots", [None, 160])
def test_ready_message_behind_blocked_pulls(cpu_sender, concurrency, slots):
    # Publication capacity and the number of queue readers are independent.
    async def exercise():
        worker = cpu_sender
        worker.sender_worker_queue = asyncio.Queue()
        worker._xfer_meta_decoder = msgspec.msgpack.Decoder(connector.core.MooncakeXferMetadata)
        short_ack = asyncio.Event()
        acked = set()

        async def acknowledge(parts):
            ident, encoded = parts
            response = wire_result(encoded)
            assert not response.err_reqs and response.ok_reqs == [ident]
            assert ident not in acked
            acked.add(ident)
            if ident == "short":
                short_ack.set()

        sock = SimpleNamespace(send_multipart=acknowledge)
        pending = {f"long{i}": [] for i in range(concurrency - 1)}
        await record_sender_pages(worker, **pending, short=[])
        await record_sender_pages(worker, short=[[1]])
        all_ids = [*pending, "short"]
        for ident in all_ids:
            meta = connector.core.MooncakeXferMetadata(
                "localhost", 1, 1, 0, {ident: (ident, [[2]])}, [], [], [])
            worker.sender_worker_queue.put_nowait((ident, wire_commit(worker, meta)))
        if slots is not None:
            worker._max_deferred_pulls = connector._sender_wait_slots(transfer("kv_producer", slots))
        tasks = [asyncio.create_task(worker._sender_worker(sock)) for _ in range(20)]
        try:
            await asyncio.wait_for(short_ack.wait(), timeout=5)
            assert acked == {"short"}
            assert worker.sender_worker_queue.empty()
            await record_sender_pages(worker, **{tid: [[1]] for tid in pending})
            await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
            assert acked == set(all_ids)
            sent, received = worker.get_finished()
            assert sent == {"p-" + tid for tid in all_ids}
            assert not received
            assert worker.get_finished() == (None, None)
            assert not worker.reqs_need_send
            assert not worker._waiting_for_publication and not worker._reserved_pull_count
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(exercise())
