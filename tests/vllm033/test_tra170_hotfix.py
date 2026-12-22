"""TRA-170 Plugin CPU contracts. Call benchmark_300k explicitly for timings."""
import asyncio
import statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch
import threading
import time

import pytest
import torch

from hcu_vllm_das import mooncake_layer_split as m
from hcu_vllm_das import v41_engram as e
from test_mooncake_layer_split import allocated, bare_worker


async def _reference_core_build(worker, ready_reqs, agent_meta, local_regions, remote_regions):
    """Exact pre-fix OwnerWorker._build_transfer_params reference."""
    if len(local_regions) != len(remote_regions) or not isinstance(remote_regions, m.PeerRegions):
        return [], [], [], [r for r, _ in ready_reqs], 'Region count mismatch'
    virtual_groups = [worker.kv_cache_config.transfer_groups[r.group_index] for r in local_regions]
    facade = NS(
        kv_cache_config=NS(transfer_groups=virtual_groups),
        _logical_to_kernel_block_ids=lambda ids: ids,
        _get_sender_transfer_plan=worker._get_sender_transfer_plan,
    )
    left = [m.replace(r, group_index=i) for i, r in enumerate(local_regions)]
    right = [m.replace(r, group_index=i) for i, r in enumerate(remote_regions)]
    prepared, rejected, projected = [], [], {}
    remote_group_count = remote_regions.group_count
    for req_id, send in ready_reqs:
        transfer_id, remote_ids = agent_meta.req_blocks[req_id]
        if len(remote_ids) == 0:
            prepared.append((req_id, send))
            projected[req_id] = (transfer_id, remote_ids)
            continue
        local_ids = send.local_block_ids
        if (len(local_ids) != len(worker.kv_cache_config.transfer_groups)
                or len(remote_ids) != remote_group_count
                or any(a.layer_name != b.layer_name for a, b in zip(local_regions, remote_regions))):
            rejected.append(req_id)
            continue
        if any(type(i) is not int or i < 0 for ids in remote_ids for i in ids):
            rejected.append(req_id)
            continue
        if any(type(i) is not int or i < 0 or i >= worker.kv_cache_config.num_blocks_of(
                   next(t for t in worker.kv_cache_config.kv_cache_tensors if r.layer_name in t.layers))
               for r in local_regions for i in local_ids[r.group_index]):
            rejected.append(req_id)
            continue
        if any(
            not remote_ids[b.group_index]
            or len(local_ids[a.group_index]) < len(remote_ids[b.group_index])
            or 0 in local_ids[a.group_index] or 0 in remote_ids[b.group_index]
            for a, b in zip(local_regions, remote_regions)
            if a.group_index in worker._draft_groups
        ):
            rejected.append(req_id)
            continue
        private_send = m.copy.copy(send)
        private_send.local_block_ids = [local_ids[r.group_index] for r in local_regions]
        prepared.append((req_id, private_send))
        projected[req_id] = (transfer_id, [remote_ids[r.group_index] for r in remote_regions])
    private_meta = m.copy.copy(agent_meta)
    private_meta.req_blocks = projected
    src, dst, sizes, errors, error = await m.core.MooncakeConnectorWorker._build_transfer_params(
        facade, prepared, private_meta, left, right
    )
    return src, dst, sizes, rejected + errors, error or ('Invalid pool block table' if rejected else None)


@pytest.mark.parametrize('use_executor', [False, True])
def test_build_transfer_params_exact_parity_across_coalesced_strided_and_errors(use_executor):
    async def run():
        dst_plan, dst = allocated(0, False)
        dst_regions, _ = m.describe_caches(dst_plan, dst)
        pool = ThreadPoolExecutor(max_workers=2) if use_executor else None
        try:
            for rank in (0, 2, 4, 7):
                plan, caches = allocated(rank, True)
                regions, _ = m.describe_caches(plan, caches)
                worker = bare_worker()
                worker.kv_cache_config = plan
                if pool is not None:
                    worker._sender_executor = pool
                owned = [r for r in regions if m.transfer_owner(r.layer_name, (2, 8, 14, 20), 8, True) == rank]
                if not owned:
                    owned = regions[:1]
                # Make region 0 strided (block_len > kv_block_len) to exercise non-coalesced branch,
                # and keep remaining owned regions coalesced.
                strided_local = [
                    m.replace(r, block_len=r.kv_block_len * 2) if idx == 0 else r
                    for idx, r in enumerate(owned)
                ]
                worker._regions = strided_local
                worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])

                aligned_remote = m.PeerRegions(
                    [next(dr for dr in dst_regions if dr.layer_name == r.layer_name) for r in strided_local],
                    len({r.group_index for r in dst_regions}),
                )

                # Test diverse batch cases:
                # 1. Valid request with partial prefix hit (n_local > n_remote) & non-contiguous gaps
                req_ok = ('req_ok', m.core.SendBlockMeta('req_ok', 't1', [[1, 2, 5, 6, 7], [1, 2], [2, 3]], asyncio.Event()))
                # 2. Valid request with 1 block only
                req_one = ('req_one', m.core.SendBlockMeta('req_one', 't2', [[3], [2], [4]], asyncio.Event()))
                # 3. Empty remote release signal
                req_empty_rel = ('req_rel', m.core.SendBlockMeta('req_rel', 't3', [[1], [2], [3]], asyncio.Event()))
                # 4. All-empty remote groups
                req_all_empty = ('req_zero', m.core.SendBlockMeta('req_zero', 't4', [[1], [2], [3]], asyncio.Event()))
                # 5. Bool disguised as int in block ID (type(True) is not int!)
                req_bool = ('req_bool', m.core.SendBlockMeta('req_bool', 't5', [[True, 2], [1], [2]], asyncio.Event()))
                # 6. Out-of-range local block ID
                req_oob = ('req_oob', m.core.SendBlockMeta('req_oob', 't6', [[999999], [1], [2]], asyncio.Event()))
                # 7. Underflow (P < D)
                req_under = ('req_under', m.core.SendBlockMeta('req_under', 't7', [[1], [1], [2]], asyncio.Event()))
                # 8. Huge int causing int64 overflow
                req_huge = ('req_huge', m.core.SendBlockMeta('req_huge', 't8', [[1 << 80], [1], [2]], asyncio.Event()))

                # Note: For rank 4/7 that only own group 1/2, adjust bool/oob to an owned group!
                g0 = strided_local[0].group_index
                for meta_req, bad_val in ((req_bool, True), (req_oob, 999999), (req_huge, 1 << 80)):
                    meta_req[1].local_block_ids[g0] = [bad_val, 1]

                agent_meta = m.core.MooncakeXferMetadata(
                    remote_hostname='localhost', remote_port=1,
                    remote_tp_size=1, remote_tp_rank=0,
                    req_blocks={
                        'req_ok': ('t1', [[1, 2, 4, 5], [1, 2], [2, 3]]),
                        'req_one': ('t2', [[4], [2], [4]]),
                        'req_rel': ('t3', []),
                        'req_zero': ('t4', [[], [], []]),
                        'req_bool': ('t5', [[1, 2], [1], [2]]),
                        'req_oob': ('t6', [[1, 2], [1], [2]]),
                        'req_under': ('t7', [[1, 2, 3, 4], [1, 2, 3], [2, 3, 4]]),
                        'req_huge': ('t8', [[1, 2], [1], [2]]),
                    },
                    kv_caches_base_addr=[r.base_addr for r in dst_regions],
                    block_lens=[r.block_len for r in dst_regions],
                    kv_block_lens=[r.kv_block_len for r in dst_regions],
                    registered_layer_names=[r.layer_name for r in dst_regions],
                    registered_layer_indices=[r.layer_index for r in dst_regions],
                    registered_group_indices=[r.group_index for r in dst_regions],
                    registered_shared_group_ids=[[] for _ in dst_regions],
                    registered_row_offsets=[-1 for _ in dst_regions],
                    layout_id=1,
                )
                ready_reqs = [req_ok, req_one, req_empty_rel, req_all_empty, req_bool, req_oob, req_under, req_huge]
                worker.reqs_need_send = {s.transfer_id: s for _, s in ready_reqs}
                got = await worker._build_transfer_params(ready_reqs, agent_meta, strided_local, aligned_remote)
                ref = await _reference_core_build(worker, ready_reqs, agent_meta, strided_local, aligned_remote)
                assert got == ref, f"Mismatch on rank {rank} executor={use_executor}: {got[3:]} != {ref[3:]}"
                assert all(type(x) is int for x in got[0] + got[1] + got[2])
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    asyncio.run(run())


def test_build_transfer_params_draft_and_region_mismatch_and_mamba_null():
    async def run():
        plan, caches = allocated(0, True)
        regions, _ = m.describe_caches(plan, caches)
        worker = bare_worker()
        worker.kv_cache_config = plan
        worker._draft_groups = {2: True}
        worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])

        # Region mismatch returns immediately
        s, d, sz, errs, msg = await worker._build_transfer_params([('r', object())], NS(), regions[:1], [])
        assert (s, d, sz, errs, msg) == ([], [], [], ['r'], 'Region count mismatch')

        # Draft 0-block rejected
        aligned_remote = m.PeerRegions(regions, len(plan.transfer_groups))
        send_bad_draft = m.core.SendBlockMeta('r1', 't1', [[1], [1], [0, 2]], asyncio.Event())
        meta = NS(remote_tp_rank=0, remote_tp_size=1, req_blocks={'r1': ('t1', [[1], [1], [1, 2]])})
        worker.reqs_need_send = {send_bad_draft.transfer_id: send_bad_draft}
        got = await worker._build_transfer_params([('r1', send_bad_draft)], meta, regions, aligned_remote)
        assert got == ([], [], [], ['r1'], 'Invalid pool block table')

        # MambaSpec filters NULL_BLOCK_ID identically to core
        mamba_cfg = NS(
            transfer_groups=[NS(kv_cache_spec=m.MambaSpec(block_size=16, shapes=((1, 4),), dtypes=(torch.bfloat16,)))],
            kv_cache_tensors=[NS(layers=('mamba.0',))],
            num_blocks_of=lambda t: 100,
        )
        m_worker = bare_worker()
        m_worker.kv_cache_config = mamba_cfg
        m_worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])
        m_reg = [m.core.TransferRegion(layer_name='mamba.0', layer_index=0, group_index=0,
                                       base_addr=4096, block_len=64, kv_block_len=64)]
        r_reg = m.PeerRegions([m.core.TransferRegion(layer_name='mamba.0', layer_index=0, group_index=0,
                                                   base_addr=8192, block_len=64, kv_block_len=64)], 1)
        null_id = m.core.NULL_BLOCK_ID
        send_m = m.core.SendBlockMeta('rm', 'tm', [[1, 2, null_id, 3]], asyncio.Event())
        m_meta = NS(remote_tp_rank=0, remote_tp_size=1, req_blocks={'rm': ('tm', [[2, null_id, 3]])})
        m_worker.reqs_need_send = {send_m.transfer_id: send_m}
        got_m = await m_worker._build_transfer_params([('rm', send_m)], m_meta, m_reg, r_reg)
        assert got_m == ([4096 + 2 * 64], [8192 + 2 * 64], [128], [], None)

    asyncio.run(run())


def test_build_transfer_params_300k_parity():
    _run_300k()


def benchmark_300k():
    _run_300k(samples=12)


def _run_300k(samples=0):
    async def run():
        plan, caches = allocated(2, True)
        regions, _ = m.describe_caches(plan, caches)
        # Keep group 0 two regions (MLA + Indexer K) with pool_pitch != kv_block_len
        r0 = m.replace(regions[0], block_len=114048, kv_block_len=57024)
        r1 = m.replace(regions[1], block_len=114048, kv_block_len=16384)
        local_regs = [r0, r1]
        remote_regs = m.PeerRegions([
            m.replace(r0, base_addr=r0.base_addr + (1 << 20)),
            m.replace(r1, base_addr=r1.base_addr + (2 << 20)),
        ], len(plan.transfer_groups))
        n_blocks = 4800
        l_blocks = list(range(10, 10 + n_blocks))
        r_blocks = list(range(20, 20 + n_blocks))
        # Ensure pool page count >= 5000
        big_cfg = NS(
            transfer_groups=plan.transfer_groups,
            kv_cache_tensors=[NS(layers=(f'dummy.{i}',)) for i in range(10)] + [NS(layers=(r0.layer_name, r1.layer_name))],
            num_blocks_of=lambda t: 17494,
        )
        worker = bare_worker()
        worker.kv_cache_config = big_cfg
        worker._sender_executor = ThreadPoolExecutor(max_workers=2)
        worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])
        send = m.core.SendBlockMeta('p', 't', [l_blocks, [1], [2]], asyncio.Event())
        worker.reqs_need_send = {send.transfer_id: send}
        meta = NS(remote_hostname='localhost', remote_port=1, remote_tp_rank=0, remote_tp_size=1,
                  req_blocks={'d': ('t', [r_blocks, [1], [2]])})
        try:
            async def candidate():
                return await worker._build_transfer_params([('d', send)], meta, local_regs, remote_regs)

            async def reference():
                return await _reference_core_build(worker, [('d', send)], meta, local_regs, remote_regs)

            expected = await reference()
            assert len(expected[0]) == 2 * n_blocks
            assert await candidate() == expected
            timings = {candidate: [], reference: []}
            for i in range(samples):
                order = (candidate, reference) if i % 2 else (reference, candidate)
                for build in order:
                    start = time.perf_counter()
                    result = await build()
                    timings[build].append((time.perf_counter() - start) * 1000)
                    assert result == expected
            if samples:
                for build, values in timings.items():
                    print(build.__name__, 'threads=2', 'samples=', samples,
                          'median_ms=', statistics.median(values), 'raw_ms=', values)
        finally:
            worker._sender_executor.shutdown(wait=True)

    asyncio.run(run())


def test_start_load_kv_async_fence_unblocks_main_thread_and_orders_fifo():
    async def run():
        worker = bare_worker()
        worker.is_kv_producer = True
        worker.is_kv_consumer = False
        worker.sender_loop = asyncio.get_running_loop()
        ready_ev = asyncio.Event()
        worker.reqs_need_send = {
            't1': m.core.SendBlockMeta('p1', 't1', [], ready_ev),
            't2': m.core.SendBlockMeta('p2', 't2', [], asyncio.Event()),
        }
        recorded_calls = []

        async def rec(meta):
            recorded_calls.append(list(meta.reqs_to_send.keys()))
            await m.core.MooncakeConnectorWorker.record_send_reqs(worker, meta)
            if len(recorded_calls) == 2:
                published.set()

        worker.record_send_reqs = rec

        fenced = False
        queried = asyncio.Event()
        published = asyncio.Event()

        def query():
            queried.set()
            return fenced

        def ev_factory():
            return NS(
                record=lambda: None,
                query=query,
                synchronize=lambda: (_ for _ in ()).throw(AssertionError('main thread must not synchronize()')),
            )

        meta1 = m.core.MooncakeConnectorMetadata()
        meta1.reqs_to_send['p1'] = ('t1', [[1, 2, 3]])
        meta2 = m.core.MooncakeConnectorMetadata()
        meta2.reqs_to_send['p2'] = ('t2', [])

        with patch.object(m.torch.cuda, 'Event', side_effect=ev_factory):
            worker.start_load_kv(meta1)
            worker.start_load_kv(meta2)

        await asyncio.wait_for(queried.wait(), 10)
        assert not ready_ev.is_set()
        assert recorded_calls == []
        fenced = True
        await asyncio.wait_for(published.wait(), 10)
        assert recorded_calls == [['p1'], ['p2']]
        assert ready_ev.is_set()
        assert not worker.reqs_need_send['t2'].ready.is_set()

    asyncio.run(run())


def test_fast_handoff_waits_for_queued_allocation_before_pull():
    async def run():
        worker = bare_worker()
        worker.is_kv_producer = True
        worker.pcp_rank = 0
        worker.sender_loop = asyncio.get_running_loop()
        worker.reqs_need_send = {'a': m.core.SendBlockMeta('pa', 'a', [], asyncio.Event())}
        queried, release = asyncio.Event(), asyncio.Event()

        def query():
            queried.set()
            return release.is_set()

        first = m.core.MooncakeConnectorMetadata()
        first.reqs_to_send['pa'] = ('a', [[1]])
        alloc = m.core.MooncakeConnectorMetadata()
        alloc.reqs_to_send['pb'] = ('b', [])
        with patch.object(m.torch.cuda, 'Event', return_value=NS(record=lambda: None, query=query)):
            worker.start_load_kv(first)
            await asyncio.wait_for(queried.wait(), 5)
            worker.start_load_kv(alloc)

        async def pull():
            await worker._publish_prefill_handoff(NS(step=2, tables={'pb': ('b', [[2]])}))
            send = worker.reqs_need_send.pop('b')
            assert send.ready.is_set() and send.local_block_ids == [[2]]

        task = asyncio.create_task(pull())
        await asyncio.sleep(0)
        premature = task.done()
        release.set()
        pending = [asyncio.wrap_future(f) for f in worker._tra170_publications]
        await asyncio.wait_for(asyncio.gather(task, *pending), 5)
        assert 'b' not in worker.reqs_need_send
        assert not premature

    asyncio.run(run())


@pytest.mark.parametrize('arrival', ['message', 'fence', 'both', 'fence_two_sleeps'])
def test_fast_handoff_cannot_publish_across_restore(arrival):
    async def run():
        worker = bare_worker()
        worker.pcp_rank = 0
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p'] = ('t', [])
        await worker.record_send_reqs(allocation)
        receiver = m.PrefillHandoffReceiver(worker._publish_prefill_handoff, lambda: worker._registration)
        old = worker._registration
        event = NS(query=lambda: True)
        message = NS(step=1, tables={'p': ('t', [[1]])})
        if arrival in ('message', 'both'):
            receiver._submit(message)
        if arrival != 'message':
            receiver.record_fence(1, event, old)
        old.close()
        worker._registration = m.fence.Registration()
        receiver.retire(1, [message], event, worker._registration)
        if arrival == 'fence_two_sleeps':
            # The fallback was queued after wake but has not started yet.
            worker._registration.close()
            worker._registration = m.fence.Registration()
        await asyncio.wait_for(asyncio.gather(*receiver._tasks), 5)
        assert not worker.reqs_need_send
        assert await worker.fetch_finished_sending_reqs() == {'p'}
        assert not await worker.fetch_finished_sending_reqs()

        fresh = NS(step=2, tables={'q': ('new', [[2]])})
        receiver.retire(2, [fresh], event, worker._registration)
        await asyncio.wait_for(asyncio.gather(*receiver._tasks), 5)
        assert worker.reqs_need_send['new'].local_block_ids == [[2]]
        assert not worker._registration.active

    asyncio.run(run())


@pytest.mark.parametrize('second_sleep', [False, True])
@pytest.mark.parametrize('source', ['original', 'fallback', 'delayed_fallback'])
def test_handoff_registration_survives_delayed_sender(source, second_sleep):
    worker = bare_worker()
    worker.pcp_rank = 0
    worker.reqs_need_send = {}
    worker.finished_sending_reqs = set()
    worker.seen_base_addresses = []
    worker._kv_unregistered = False
    old = worker._registration
    allocated, awake = threading.Event(), threading.Event()
    queued, resume = threading.Event(), threading.Event()

    async def sender():
        worker.sender_loop = asyncio.get_running_loop()
        receiver = m.PrefillHandoffReceiver(worker._publish_prefill_handoff, lambda: worker._registration)
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p'] = ('t', [])
        await worker.record_send_reqs(allocation)
        send = worker.reqs_need_send['t']
        message = NS(step=1, tables={'p': ('t', [[1]])})
        event = NS(query=lambda: True)
        if source == 'fallback':
            receiver._submit(message)
        allocated.set()
        assert awake.wait(5)
        if source != 'fallback':
            # IPC arrives on the first wake, before the delayed GPU callback.
            receiver._submit(message)
        if source == 'original':
            receiver.record_fence(1, event, old)
        fallback = old if source == 'delayed_fallback' else worker._registration
        receiver.retire(1, [message], event, fallback)
        queued.set()
        # Do not yield to the queued publication until the last wake.
        assert resume.wait(5)
        assert worker._classify_pull({'d': ('t', [])}, set()) == (['d'], [], [])
        assert not await worker.fetch_finished_sending_reqs()
        await asyncio.wait_for(asyncio.gather(*receiver._tasks), 5)
        assert not send.ready.is_set() and not send.local_block_ids
        assert 't' not in worker.reqs_need_send
        assert await worker.fetch_finished_sending_reqs() == {'p'}
        assert not await worker.fetch_finished_sending_reqs()

    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(asyncio.run, sender())
        try:
            assert allocated.wait(5)
            worker.unregister_kv_caches()
            worker.restore_kv_caches()
            awake.set()
            assert queued.wait(5)
            if second_sleep:
                worker.unregister_kv_caches()
                worker.restore_kv_caches()
        finally:
            awake.set()
            resume.set()
        result.result(10)


@pytest.mark.parametrize('path', ['fast', 'fallback'])
@pytest.mark.parametrize('peer', ['absent', 'release', 'waiting', 'replacement'])
def test_sleep_reclaims_unpublished_handoff_after_gpu_fence(path, peer):
    async def run():
        worker = bare_worker()
        worker.pcp_rank = 0
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        worker.seen_base_addresses = []
        worker._kv_unregistered = False
        receiver = m.PrefillHandoffReceiver(worker._publish_prefill_handoff, lambda: worker._registration)
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p'] = ('t', [])
        await worker.record_send_reqs(allocation)
        send = worker.reqs_need_send['t']
        assert not send.ready.is_set() and send.expire_time == float('inf')
        if peer == 'waiting':
            meta = NS(req_blocks={'d': ('t', [[2]])})
            batch = NS(meta=meta, outstanding=worker._reserve_payloads(meta), grant=None)

        queried, written = asyncio.Event(), asyncio.Event()

        def query():
            queried.set()
            return written.is_set()

        event = NS(query=query)
        message = NS(step=1, tables={'p': ('t', [[1]])})
        old = worker._registration
        if path == 'fast':
            receiver._submit(message)
            receiver.record_fence(1, event, old)
        else:
            receiver.retire(1, [message], event, old)
        tasks = tuple(receiver._tasks)
        await asyncio.wait_for(queried.wait(), 5)
        worker.unregister_kv_caches()
        worker.restore_kv_caches()
        if peer == 'release':
            assert worker._classify_pull({'d': ('t', [])}, set()) == (['d'], [], [])
        elif peer == 'replacement':
            # Simulate cancellation followed by ID reuse in the new registration.
            worker.reqs_need_send.pop('t')
            await worker.record_send_reqs(allocation)
            replacement = worker.reqs_need_send['t']
        queried.clear()
        await asyncio.wait_for(queried.wait(), 5)
        assert not await worker.fetch_finished_sending_reqs()
        written.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 5)
        assert not send.ready.is_set() and not send.local_block_ids
        if peer == 'replacement':
            assert worker.reqs_need_send['t'] is replacement and not replacement.ready.is_set()
            assert not await worker.fetch_finished_sending_reqs()
            return
        if peer == 'waiting':
            await asyncio.wait_for(send.ready.wait(), 1)
            assert not await worker.fetch_finished_sending_reqs()
            worker._settle_payload(batch, 'd')
        assert 't' not in worker.reqs_need_send
        assert await worker.fetch_finished_sending_reqs() == {'p'}
        # The queued copy after an IPC delivery must not complete the request twice.
        receiver.retire(1, [message], event, worker._registration)
        assert not receiver._tasks and not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


@pytest.mark.parametrize('path', ['original', 'late_fallback', 'fifo'])
@pytest.mark.parametrize('order', ['old_first', 'new_first', 'new_released'])
@pytest.mark.parametrize('pull', ['absent', 'settle_before_fence', 'settle_after_fence'])
def test_reuse_unpublished_transfer_id_after_wake(path, order, pull):
    async def run():
        worker = bare_worker()
        worker.sender_loop = asyncio.get_running_loop()
        worker.pcp_rank = 0
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        worker.seen_base_addresses = []
        worker._kv_unregistered = False

        async def submit(req_id, blocks):
            meta = m.core.MooncakeConnectorMetadata()
            meta.reqs_to_send[req_id] = ('t', blocks)
            worker._start_load_kv_async_fence(meta, None)
            await asyncio.gather(*(asyncio.wrap_future(f) for f in worker._tra170_publications))
            worker._check_sender()

        await submit('old', [])
        old = worker.reqs_need_send['t']
        if pull != 'absent':
            meta = NS(req_blocks={'d': ('t', [[7]])})
            pending = NS(meta=meta, outstanding=worker._reserve_payloads(meta), grant=None)
        receiver = m.PrefillHandoffReceiver(worker._publish_prefill_handoff, lambda: worker._registration)
        written = asyncio.Event()
        event = NS(query=written.is_set)
        message = NS(step=1, tables={'old': ('t', [[1]])})
        if path == 'original':
            receiver._submit(message)
            receiver.record_fence(1, event, worker._registration)
        worker.unregister_kv_caches()
        worker.restore_kv_caches()
        await submit('new', [])
        new = worker.reqs_need_send['t']
        assert new is not old and new.p_req_id == 'new' and not new.ready.is_set()
        if path == 'late_fallback':
            receiver.retire(1, [message], event, worker._registration)
        if pull == 'settle_before_fence':
            worker._settle_payload(pending, 'd')
        assert not await worker.fetch_finished_sending_reqs()

        async def release_new():
            assert worker._classify_pull({'fresh': ('t', [])}, set()) == (['fresh'], [], [])
            assert await worker.fetch_finished_sending_reqs() == {'new'}

        if order != 'old_first':
            await submit('new', [[2]])
            if order == 'new_released':
                await release_new()
        written.set()
        if path == 'fifo':
            await submit('old', [[1]])
        else:
            await asyncio.gather(*receiver._tasks)
        if pull == 'settle_after_fence':
            await old.ready.wait()
            assert not await worker.fetch_finished_sending_reqs()
            worker._settle_payload(pending, 'd')
        assert not old.ready.is_set() and not old.local_block_ids
        assert await worker.fetch_finished_sending_reqs() == {'old'}
        if order == 'old_first':
            await submit('new', [[2]])
        assert new.ready.is_set() and new.local_block_ids == [[2]]
        if order != 'new_released':
            assert worker.reqs_need_send['t'] is new
            await release_new()
        assert not worker.reqs_need_send and not await worker.fetch_finished_sending_reqs()
        worker._check_sender()

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize('order', ['publish_first', 'expire_first', 'pending_pull'])
def test_reuse_published_transfer_id_after_wake(order):
    async def run():
        worker = bare_worker()
        worker.sender_loop = asyncio.get_running_loop()
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        worker.seen_base_addresses = []
        worker._kv_unregistered = False

        async def submit(req_id, blocks):
            meta = m.core.MooncakeConnectorMetadata()
            meta.reqs_to_send[req_id] = ('t', blocks)
            worker._start_load_kv_async_fence(meta, None)
            await asyncio.gather(*(asyncio.wrap_future(f) for f in worker._tra170_publications))
            worker._check_sender()

        await submit('old', [])
        await submit('old', [[1]])
        old = worker.reqs_need_send['t']
        assert old.ready.is_set()
        if order == 'pending_pull':
            meta = NS(req_blocks={'d': ('t', [[7]])})
            pending = NS(meta=meta, outstanding=worker._reserve_payloads(meta), grant=None)
        worker.unregister_kv_caches()
        worker.restore_kv_caches()
        assert worker.reqs_need_send['t'] is old
        await submit('new', [])
        new = worker.reqs_need_send['t']
        assert new is not old and new.p_req_id == 'new'
        assert not new.ready.is_set() and new.expire_time == float('inf')
        assert not new.local_block_ids and new.ready is not old.ready
        if order == 'expire_first':
            old.expire_time = 0
            assert await worker.fetch_finished_sending_reqs() == {'old'}
        await submit('new', [[2]])
        assert worker.reqs_need_send['t'] is new and new.ready.is_set()
        assert new.hcu_registration is worker._registration
        assert new.local_block_ids == [[2]] and old.local_block_ids == [[1]]
        batch = NS(grant=m.fence.Grant(b'digest', worker._registration), stopping=False)
        assert not worker._can_write(batch, old) and worker._can_write(batch, new)
        if order == 'pending_pull':
            assert not await worker.fetch_finished_sending_reqs()
            worker._settle_payload(pending, 'd')
            assert worker.reqs_need_send['t'] is new
        if order != 'expire_first':
            assert await worker.fetch_finished_sending_reqs() == {'old'}
        assert worker._classify_pull({'d': ('t', [])}, set()) == (['d'], [], [])
        assert await worker.fetch_finished_sending_reqs() == {'new'}
        assert not worker.reqs_need_send and not await worker.fetch_finished_sending_reqs()
        worker._check_sender()

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize('path', ['fallback', 'fallback_second_sleep', 'fifo'])
@pytest.mark.parametrize('peer', ['absent', 'release', 'waiting'])
def test_late_publication_cannot_rebind_pre_sleep_allocation(path, peer):
    async def run():
        worker = bare_worker()
        worker.pcp_rank = 0
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        worker.seen_base_addresses = []
        worker._kv_unregistered = False
        receiver = m.PrefillHandoffReceiver(worker._publish_prefill_handoff, lambda: worker._registration)
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['old'] = ('t', [])
        await worker.record_send_reqs(allocation)
        old = worker.reqs_need_send['t']
        original = worker._registration
        if peer == 'waiting':
            meta = NS(req_blocks={'d': ('t', [[2]])})
            pending = NS(meta=meta, outstanding=worker._reserve_payloads(meta), grant=None)
        worker.unregister_kv_caches()
        worker.restore_kv_caches()
        if peer == 'release':
            assert worker._classify_pull({'d': ('t', [])}, set()) == (['d'], [], [])

        # No IPC or original write fence. Mix a stale allocation, a current
        # request and a reused transfer ID in the first batch after wake.
        fresh = m.core.MooncakeConnectorMetadata()
        fresh.reqs_to_send['new'] = ('u', [])
        fresh.reqs_to_send['replacement'] = ('reused', [])
        await worker.record_send_reqs(fresh)
        replacement = worker.reqs_need_send['reused']
        tables = {'old': ('t', [[1]]), 'new': ('u', [[3]]), 'prior': ('reused', [[4]])}
        if path == 'fifo':
            publication = m.core.MooncakeConnectorMetadata()
            publication.reqs_to_send = tables
            await worker.record_send_reqs(publication)
        else:
            receiver.retire(1, [NS(step=1, tables=tables)], NS(query=lambda: True), worker._registration)
            if path == 'fallback_second_sleep':
                worker.unregister_kv_caches()
                worker.restore_kv_caches()
            await asyncio.wait_for(asyncio.gather(*receiver._tasks), 5)

        batch = NS(grant=m.fence.Grant(b'digest', worker._registration), stopping=False)
        assert not worker._can_write(batch, old)
        assert not old.ready.is_set() and not old.local_block_ids
        assert old.hcu_registration is original
        assert set(tables) == {'old', 'new', 'prior'}
        assert worker.reqs_need_send['reused'] is replacement
        assert replacement.p_req_id == 'replacement' and not replacement.ready.is_set()
        if peer == 'waiting':
            await asyncio.wait_for(old.ready.wait(), 1)
            assert 'old' not in worker.finished_sending_reqs
            worker._settle_payload(pending, 'd')
        assert 't' not in worker.reqs_need_send
        if path == 'fallback_second_sleep':
            assert set(worker.reqs_need_send) == {'reused'}
            assert await worker.fetch_finished_sending_reqs() == {'old', 'new'}
        else:
            current = worker.reqs_need_send['u']
            assert worker._can_write(batch, current) and current.local_block_ids == [[3]]
            assert await worker.fetch_finished_sending_reqs() == {'old'}
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


def test_fast_handoff_skips_unrelated_registrations_and_shields_matching_ones():
    from concurrent.futures import Future

    async def run():
        worker = bare_worker()
        worker.pcp_rank = 0
        worker.reqs_need_send = {}
        registration = Future()
        worker._tra170_publications = {registration: frozenset({'b'})}
        registration.add_done_callback(worker._send_done)
        waiting = NS(step=1, tables={'pb': ('b', [[1]])})
        other = NS(step=2, tables={'pc': ('c', [[2]])})

        task = asyncio.create_task(worker._publish_prefill_handoff(waiting))
        try:
            await asyncio.wait_for(worker._publish_prefill_handoff(other), 5)
            assert worker.reqs_need_send['c'].ready.is_set()
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert 'b' not in worker.reqs_need_send
            assert not registration.cancelled()
        finally:
            if not registration.done():
                registration.set_result(None)

    asyncio.run(run())


def test_engram_async_prefetch_stream_overlap_and_collective_order():
    """Verify Layer 1 and Layer 14 share one prefetch stream, record_stream, and wait_event before all_to_all."""
    c = NS(
        use_v2_model_runner=True,
        model_config=NS(enforce_eager=True, hf_config=NS(model_type='deepseek_v41', engram_layer_ids=[1, 14], vision_n_layers=0)),
        parallel_config=NS(prefill_context_parallel_size=8, decode_context_parallel_size=1,
                           pipeline_parallel_size=1, data_parallel_size=1, tensor_parallel_size=1,
                           enable_dbo=False, enable_eplb=False),
        engram_config=NS(cpu_offload=True, dp_shared_memory=False, embedding_across_dp=False, use_thp=False),
        scheduler_config=NS(max_num_batched_tokens=8),
    )
    events_log = []

    class FakeStream:
        def __init__(self, device=None, name='prefetch'):
            self.device = device
            self.name = name
        def synchronize(self):
            pass
        def wait_stream(self, other):
            events_log.append(('wait_stream', self.name, other.name))
        def wait_event(self, ev):
            events_log.append(('wait_event', self.name, ev.name))

    class FakeEvent:
        _cnt = 0
        def __init__(self):
            FakeEvent._cnt += 1
            self.name = f'ev{FakeEvent._cnt}'
        def record(self, stream=None):
            events_log.append(('record_event', self.name, getattr(stream, 'name', None)))

    class FakeCudaTensor:
        def __init__(self, t, tag='t'):
            self._t = t
            self.tag = tag
            self.is_cuda = True
            self.device = torch.device('cuda:0')
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.shape = t.shape
        def contiguous(self):
            return self
        def record_stream(self, stream):
            events_log.append(('record_stream', self.tag, stream.name))

    main_stream = FakeStream(name='main')
    created_streams = []

    def make_stream(device=None):
        s = FakeStream(device=device, name=f'prefetch_{len(created_streams)}')
        created_streams.append(s)
        return s

    class FakeStreamCtx:
        def __init__(self, s):
            self.s = s
        def __enter__(self):
            events_log.append(('enter_stream', self.s.name))
        def __exit__(self, *a):
            events_log.append(('exit_stream', self.s.name))

    pcp_group = NS(
        world_size=8, rank_in_group=0, device_group=object(),
        all_gather=lambda x, dim: (events_log.append(('all_gather', x.tag)), FakeCudaTensor(torch.zeros(8, 2, dtype=torch.int32), tag=f'gathered_{x.tag}'))[1],
    )

    with ExitStack() as stack:
        stack.enter_context(patch.object(e, 'get_current_vllm_config', return_value=c))
        stack.enter_context(patch.object(e, 'get_pcp_group', return_value=pcp_group))
        stack.enter_context(patch.object(e, 'active_prefill_pages', return_value=object()))
        stack.enter_context(patch.object(e, 'get_forward_context', return_value=NS(batch_descriptor=NS(num_tokens=1))))
        stack.enter_context(patch.object(e.torch.cuda, 'device', side_effect=lambda d: nullcontext()))
        stack.enter_context(patch.object(e.native, '_engram_lookup_thresholds', return_value=(None, None)))
        stack.enter_context(patch.object(e.torch.cuda, 'Stream', side_effect=make_stream))
        stack.enter_context(patch.object(e.torch.cuda, 'Event', side_effect=FakeEvent))
        stack.enter_context(patch.object(e.torch.cuda, 'current_stream', return_value=main_stream))
        stack.enter_context(patch.object(e.torch.cuda, 'stream', side_effect=FakeStreamCtx))
        stack.enter_context(patch.object(e, 'tensor_model_parallel_all_gather', lambda x, dim: x))

        def record_rows(rows, stream):
            events_log.append(('record_rows', tuple(rows.shape), stream.name))

        stack.enter_context(patch.object(torch.Tensor, 'record_stream', record_rows))

        def make_engram(idx):
            obj = e.HcuV41PcpEngram.__new__(e.HcuV41PcpEngram)
            obj.embed_tokens = NS(
                cpu_offload=True, _packed=object(), _hcu_pcp_size=8, _hcu_pcp_rank=0,
                n_hash_cols=2, part_n_hash_cols=1, dim=4, tp_size=1, dp_size=1,
                lookup=lambda ids, rows, background=False: events_log.append(('lookup', idx, ids.tag, background, tuple(rows.shape))),
            )
            obj.staged_rows = torch.zeros(16, 1, 4, dtype=torch.bfloat16)
            obj._prefetch_stream = None
            obj._prefetch_done = None
            obj._hcu_prepared = None
            return obj

        # Clear module helper caches from any prior run
        e._engram_prefetch_streams().clear()
        e._engram_prefetch_events().clear()
        l1 = make_engram(1)
        l14 = make_engram(14)
        ids1 = FakeCudaTensor(torch.zeros(1, 2, dtype=torch.int32), tag='l1')
        ids14 = FakeCudaTensor(torch.zeros(1, 2, dtype=torch.int32), tag='l14')

        l1.prepare_embeddings(ids1)
        l14.prepare_embeddings(ids14)
        # Layers 1 and 14 share a stream and use independent completion events.
        assert len(created_streams) == 1
        assert l1._prefetch_stream is None and l1._prefetch_done is None
        assert l14._prefetch_stream is None and l14._prefetch_done is None
        assert not hasattr(l1, '_tra170_prefetch_done')
        assert not hasattr(l14, '_tra170_prefetch_done')
        events_map = e._engram_prefetch_events()
        assert events_map[l1][0] is events_map[l14][0]

        with patch.object(e.torch.distributed, 'all_to_all_single',
                          side_effect=lambda out, src, group=None: events_log.append(('all_to_all', tuple(src.shape)))):
            out1 = l1.embed(ids1)
            out14 = l14.embed(ids14)
            assert out1.shape == (1, 2, 4) and out14.shape == (1, 2, 4)
        assert len(events_map) == 0
        assert l1._prefetch_stream is None and l1._prefetch_done is None
        assert l14._prefetch_stream is None and l14._prefetch_done is None

    # Verify ordering: both all_gathers & background lookups before Layer 1 wait_event + all_to_all!
    assert events_log == [
        ('all_gather', 'l1'),
        ('record_rows', (8, 1, 4), 'prefetch_0'),
        ('wait_stream', 'prefetch_0', 'main'),
        ('record_stream', 'gathered_l1', 'prefetch_0'),
        ('enter_stream', 'prefetch_0'),
        ('lookup', 1, 'gathered_l1', True, (8, 1, 4)),
        ('exit_stream', 'prefetch_0'),
        ('record_event', 'ev1', 'prefetch_0'),
        ('all_gather', 'l14'),
        ('record_rows', (8, 1, 4), 'prefetch_0'),
        ('wait_stream', 'prefetch_0', 'main'),
        ('record_stream', 'gathered_l14', 'prefetch_0'),
        ('enter_stream', 'prefetch_0'),
        ('lookup', 14, 'gathered_l14', True, (8, 1, 4)),
        ('exit_stream', 'prefetch_0'),
        ('record_event', 'ev2', 'prefetch_0'),
        ('wait_event', 'main', 'ev1'),
        ('all_to_all', (8, 1, 4)),
        ('wait_event', 'main', 'ev2'),
        ('all_to_all', (8, 1, 4)),
    ]


def test_engram_non_weakref_fallback_and_weakkey_cleanup():
    """Non-weakref instances fall back to sync safely; weakref entries auto-clean on GC."""
    import gc
    c = NS(
        use_v2_model_runner=True,
        model_config=NS(enforce_eager=True, hf_config=NS(model_type='deepseek_v41', engram_layer_ids=[1], vision_n_layers=0)),
        parallel_config=NS(prefill_context_parallel_size=8, decode_context_parallel_size=1,
                           pipeline_parallel_size=1, data_parallel_size=1, tensor_parallel_size=1,
                           enable_dbo=False, enable_eplb=False),
        engram_config=NS(cpu_offload=True, dp_shared_memory=False, embedding_across_dp=False, use_thp=False),
        scheduler_config=NS(max_num_batched_tokens=8),
    )

    class SlotOnly:
        __slots__ = ('embed_tokens', 'staged_rows', '_prefetch_stream', '_prefetch_done',
                     '_hcu_prepared', '_group', '_prefetch_lookup', '_ready_rows')

    class FakeCudaTensor:
        def __init__(self, t):
            self._t = t
            self.is_cuda = True
            self.device = torch.device('cuda:0')
            self.ndim = t.ndim
            self.dtype = t.dtype
            self.shape = t.shape
        def contiguous(self):
            return self
        def record_stream(self, stream):
            pass

    calls = []
    pcp_group = NS(
        world_size=8, rank_in_group=0, device_group=object(),
        all_gather=lambda x, dim: FakeCudaTensor(torch.zeros(8, 2, dtype=torch.int32)),
    )
    e._engram_prefetch_streams().clear()
    e._engram_prefetch_events().clear()

    slot_obj = SlotOnly()
    slot_obj.embed_tokens = NS(
        cpu_offload=True, _packed=object(), _hcu_pcp_size=8, _hcu_pcp_rank=0,
        n_hash_cols=2, part_n_hash_cols=1, dim=4, tp_size=1, dp_size=1,
        lookup=lambda ids, rows, background=False: calls.append('bg' if background else 'sync'),
    )
    slot_obj.staged_rows = torch.zeros(16, 1, 4, dtype=torch.bfloat16)
    slot_obj._prefetch_stream = slot_obj._prefetch_done = slot_obj._hcu_prepared = None
    slot_obj._group = lambda: pcp_group
    slot_obj._prefetch_lookup = lambda g: e.HcuV41PcpEngram._prefetch_lookup(slot_obj, g)
    slot_obj._ready_rows = lambda n: slot_obj.staged_rows[:n]

    with ExitStack() as stack:
        stack.enter_context(patch.object(e, 'get_current_vllm_config', return_value=c))
        stack.enter_context(patch.object(e, 'get_pcp_group', return_value=pcp_group))
        stack.enter_context(patch.object(e, 'active_prefill_pages', return_value=object()))
        stack.enter_context(patch.object(e, 'get_forward_context', return_value=NS(batch_descriptor=NS(num_tokens=1))))
        stack.enter_context(patch.object(e.native, '_engram_lookup_thresholds', return_value=(None, None)))
        stack.enter_context(patch.object(e.torch.distributed, 'all_to_all_single', lambda out, src, group=None: None))
        ids = FakeCudaTensor(torch.zeros(1, 2, dtype=torch.int32))
        e.HcuV41PcpEngram.prepare_embeddings(slot_obj, ids)
        out = e.HcuV41PcpEngram.embed(slot_obj, ids)
        assert out.shape == (1, 2, 4)

    assert calls == ['sync']
    assert slot_obj._prefetch_stream is None and slot_obj._prefetch_done is None
    assert not hasattr(slot_obj, '_tra170_prefetch_done')
    assert len(e._engram_prefetch_events()) == 0

    # Also verify weakref GC cleans dangling prepare entries without embed()
    from contextlib import nullcontext
    temp_obj = e.HcuV41PcpEngram.__new__(e.HcuV41PcpEngram)
    temp_obj.embed_tokens = slot_obj.embed_tokens
    temp_obj.staged_rows = slot_obj.staged_rows
    temp_obj._prefetch_stream = temp_obj._prefetch_done = temp_obj._hcu_prepared = None
    with ExitStack() as stack:
        stack.enter_context(patch.object(e, 'get_current_vllm_config', return_value=c))
        stack.enter_context(patch.object(e, 'get_pcp_group', return_value=pcp_group))
        stack.enter_context(patch.object(e, 'active_prefill_pages', return_value=object()))
        stack.enter_context(patch.object(e, 'get_forward_context', return_value=NS(batch_descriptor=NS(num_tokens=1))))
        stack.enter_context(patch.object(torch.Tensor, 'record_stream', lambda rows, stream: None))
        stack.enter_context(patch.object(e.torch.cuda, 'device', side_effect=lambda d: nullcontext()))
        stack.enter_context(patch.object(e.torch.cuda, 'Stream', return_value=NS(
            device=torch.device('cuda:0'), wait_stream=lambda s: None,
            synchronize=lambda: calls.append('drain'))))
        stack.enter_context(patch.object(e.torch.cuda, 'Event', return_value=NS(record=lambda s: None)))
        stack.enter_context(patch.object(e.torch.cuda, 'current_stream', return_value=NS()))
        stack.enter_context(patch.object(e.torch.cuda, 'stream', side_effect=lambda s: nullcontext()))
        stack.enter_context(patch.object(e.native, '_engram_lookup_thresholds', return_value=(None, None)))
        temp_obj.prepare_embeddings(FakeCudaTensor(torch.zeros(1, 2, dtype=torch.int32)))
        assert len(e._engram_prefetch_events()) == 1
        assert temp_obj._prefetch_stream is None and temp_obj._prefetch_done is None
    del temp_obj
    gc.collect()
    assert calls == ['sync', 'bg', 'drain']
    assert len(e._engram_prefetch_events()) == 0


def test_cache_page_count_cache_fallback_and_stop_iteration():
    """_cache_page_count caches counts without genexpr/dictcomp and preserves StopIteration."""
    t0 = NS(layers=['l0', 'l1'])
    t1 = NS(layers=['l2'])
    tensors = [t0]
    w = bare_worker()
    calls = []
    w.kv_cache_config = NS(
        kv_cache_tensors=tensors,
        num_blocks_of=lambda t: (calls.append(t.layers[0]), 64 if t is t0 else 128)[1],
    )
    assert w._cache_page_count('l0') == 64
    assert w._cache_page_count('l1') == 64
    assert len(calls) == 1  # second lookup hit cache
    # Same list identity + len, fallback path when t0.layers mutated or new layer discovered
    tensors.append(t1)
    assert w._cache_page_count('l2') == 128
    t1.layers.append('l3_late')
    assert w._cache_page_count('l3_late') == 128
    with pytest.raises(StopIteration):
        w._cache_page_count('missing_layer')
