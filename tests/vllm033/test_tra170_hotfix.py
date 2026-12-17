"""TRA-170 Plugin CPU contracts. Call benchmark_300k explicitly for timings."""
import asyncio
import statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch
import time

import pytest
import torch

from hcu_vllm_das import mooncake_layer_split as m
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
