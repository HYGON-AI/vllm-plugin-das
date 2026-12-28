"""Explicit CPU integration replay with local Git objects and NumPy, never a live swap."""
from __future__ import annotations

import argparse
import ast
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, replace, make_dataclass
from hashlib import sha256
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np
import test_tra170_undo_lifecycle as cases


PLUGIN = '0f5b844bd82e8701312a5f7b42b96d094ef88a9c'
CORE = 'c440c089fe9621c5b03e1618cf86a13e95de8bf1'
MOONCAKE = 'vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py'
BASE = {
    'mooncake_layer_split': '3810c75464220b7e2de04d9cdb79eb214d96c6cec5d3d0f05d301ce3b5a69ae1',
    'v41_engram': '53d5b19d37280b20cceaf61ec18d71914bea6689515657b7f7d4cf3070210bd2',
}


def source(repo, commit, path):
    return subprocess.check_output(['git', '-C', repo, 'show', f'{commit}:{path}'])


def bind_core(repo):
    tree = ast.parse(source(repo, CORE, MOONCAKE))
    methods = {'send_kv_to_decode', 'fetch_finished_sending_reqs',
               'record_send_reqs', '_build_transfer_params', 'resolve_need_send'}
    helpers = {'SendBlockMeta', '_block_ids_for_region', 'group_concurrent_contiguous',
               '_can_coalesce_block_transfers', '_pp_mismatch_hides_packed_layers',
               '_validate_asymmetric_region_lengths', 'MooncakeConnectorWorker'}
    tree.body = [n for n in tree.body if getattr(n, 'name', None) in helpers]
    worker = next(n for n in tree.body if n.name == 'MooncakeConnectorWorker')
    worker.body = [n for n in worker.body if getattr(n, 'name', None) in methods]
    assert {n.name for n in worker.body} == methods
    namespace = dict(asyncio=asyncio, time=time, np=np, dataclass=dataclass, logger=Mock(),
                     envs=NS(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=90),
                     MooncakeXferResponse=NS, MooncakeXferResponseStatus=Mock(),
                     NULL_BLOCK_ID=0, _SHARED_REGION_GROUP_ID=-1, MambaSpec=type('MambaSpec', (), {}))
    exec(compile(tree, MOONCAKE, 'exec'), namespace)
    cases.CoreWorker = namespace['MooncakeConnectorWorker']
    return NS(**namespace)


def delivery(repo, core):
    for name, digest in BASE.items():
        rel = f'adapter_extension/src/hcu_vllm_das/{name}.py'
        data = source(repo, PLUGIN, rel)
        assert sha256(data).hexdigest() == digest
        assert data != (cases.SOURCE / (name + '.py')).read_bytes()
        if name == 'mooncake_layer_split':
            tree = ast.parse(data)
            tree.body = [n for n in tree.body if getattr(n, 'name', None) in {'OwnerWorker', 'PeerRegions'}]
            namespace = dict(core=core, copy=copy, SimpleNamespace=NS, replace=replace)
            exec(compile(tree, 'delivery/' + rel, 'exec'), namespace)
    return NS(**namespace)


async def replay(core, base):
    cases.tick(asyncio.get_running_loop())
    fixture = cases.TransferTests()
    fixture.setUp()
    try:
        # A D timeout cannot serve as a P completion or a fence signal.
        fixture.send.ready.clear()
        fixture.send.expire_time = float('inf')
        core.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT = 0
        ok, rejected, _ = await fixture.pull()
        assert not ok and rejected == ['d']
        assert not await fixture.worker.fetch_finished_sending_reqs()
        assert not fixture.send.ready.is_set() and fixture.send.sending == 0
        fixture.worker._send_blocks.assert_not_called()
    finally:
        core.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT = 90
        fixture.doCleanups()

    region = make_dataclass('Region', ['layer_name', 'group_index', 'base_addr',
                                       'block_len', 'kv_block_len', 'shared_group_ids'])
    local = [region('k', 0, 4096, 128, 64, ()), region('v', 0, 8192, 64, 64, ())]
    remote = [replace(r, base_addr=r.base_addr + 2**24) for r in local]
    module, candidate = cases.worker_fixture()
    candidate._build_transfer_params.__globals__.update(core=core, MambaSpec=core.MambaSpec, np=np)
    old = object.__new__(base.OwnerWorker)
    for w in (old, candidate):
        w.kv_cache_config = NS(transfer_groups=[NS(kv_cache_spec=object())],
                               kv_cache_tensors=[NS(layers=['k', 'v'])], num_blocks_of=lambda t: 6000)
        w._draft_groups = {}
        w._get_sender_transfer_plan = lambda **kw: (True, 0, 0, 64)
    send = cases.send_meta('p')
    candidate.reqs_need_send['p'] = send
    meta = NS(remote_hostname='peer', remote_port=1, remote_tp_rank=0, remote_tp_size=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        candidate._sender_executor = pool
        for left, right in [(list(range(1, 4802)), list(range(10, 4810))),
                            ([1, 2, 5, 6], [7, 8, 10]), ([1], [2, 3]), ([True], [1]),
                            ([6000], [1]), ([1], []), ([1], None)]:
            send.local_block_ids = [left]
            meta.req_blocks = {'d': ('p', [] if right is None else [right])}
            args = ([('d', send)], meta, local)
            expected = await old._build_transfer_params(*args, base.PeerRegions(remote, 1))
            actual = await candidate._build_transfer_params(*args, module.PeerRegions(remote, 1))
            assert actual == expected, (actual[3:], expected[3:])
            if len(left) == 4801:
                assert len(actual[0]) == 4801
    print('D timeout retained P pages. Delivery/Core parity: 7 descriptor cases.')


def replay_engram(repo):
    """Execute the pinned Core prefetch methods with CPU stream/event doubles."""
    import weakref
    from contextlib import nullcontext

    path = 'vllm/models/deepseek_v41/common/engram.py'
    tree = ast.parse(source(repo, CORE, path))
    cls = next(n for n in tree.body if getattr(n, 'name', None) == 'Engram')
    names = {'prepare_embeddings', '_start_prefetch', '_finish_prefetch', '_ready_rows'}
    cls.body = [n for n in cls.body if getattr(n, 'name', None) in names]
    cls.bases = []
    tree.body = [cls]
    for inline in (None, 8):
        device = NS(type='cuda', index=0)
        main, background, event = Mock(device=device), Mock(device=device), Mock()
        cuda = NS(device=lambda dev: nullcontext(), stream=lambda s: nullcontext(),
                  current_stream=lambda *args: main, Stream=lambda **kwargs: background,
                  Event=lambda: event)
        torch = NS(cuda=cuda, int32='int32')
        native = dict(torch=torch, eager_break_during_capture=lambda f: f,
                      is_forward_context_available=lambda: False,
                      _engram_lookup_thresholds=lambda dev: (None, inline))
        exec(compile(tree, path, 'exec'), native)
        gathered = cases.Rows()
        group = NS(world_size=8, rank_in_group=0, all_gather=Mock(return_value=gathered))
        mod = cases.load_definitions('v41_engram', {
            'HcuV41PcpEngram', '_engram_prefetch_streams', '_engram_prefetch_events',
            '_engram_prefetch_stream', '_wait_prefetch', '_drain_prefetch',
        }, native=NS(**native), weakref=weakref, torch=torch, _embedding_factory=lambda: None,
            get_pcp_group=lambda: group, active_prefill_pages=object, logger=Mock(),
            get_forward_context=lambda: NS(batch_descriptor=NS(num_tokens=1)))
        layer = object.__new__(mod.HcuV41PcpEngram)
        layer.staged_rows = cases.Rows()
        layer.embed_tokens = NS(_packed=object(), cpu_offload=True, dp_size=1, n_hash_cols=2,
                                _hcu_pcp_size=8, _hcu_pcp_rank=0, lookup=Mock())
        ids = NS(ndim=2, shape=(1, 2), dtype='int32', contiguous=Mock())
        layer.prepare_embeddings(ids)
        assert layer._prefetch_stream is None and layer._prefetch_done is None
        assert layer.embed_tokens.lookup.call_count == 1
        if inline is None:
            background.wait_stream.assert_called_once_with(main)
            gathered.record_stream.assert_called_once_with(background)
            layer.embed_tokens.lookup.assert_called_once_with(gathered, layer.staged_rows, background=True)
        else:
            gathered.record_stream.assert_not_called()
            layer.embed_tokens.lookup.assert_called_once_with(gathered, layer.staged_rows)
        chosen = background if inline is None else main
        layer.staged_rows.record_stream.assert_called_once_with(chosen)
        event.record.assert_called_once_with(chosen)
        mod._wait_prefetch(layer)
        assert layer._ready_rows(8) is layer.staged_rows
        main.wait_event.assert_called_once_with(event)
        del layer
        chosen.synchronize.assert_called_once_with()
    print('Core Engram background and inline lookup, mapped lifetime and single wait passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-repo', required=True)
    parser.add_argument('--delivery-repo', required=True)
    args = parser.parse_args()
    replay_engram(args.core_repo)
    core = bind_core(args.core_repo)
    base = delivery(args.delivery_repo, core)
    print('Core', CORE, 'Plugin', PLUGIN, 'numpy', np.__version__)
    hits = Counter()
    paths = {str(cases.SOURCE / (name + '.py')) for name in BASE}

    def count(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename in paths:
            hits[frame.f_code.co_qualname] += 1

    sys.setprofile(count)
    threading.setprofile(count)
    try:
        suite = unittest.defaultTestLoader.loadTestsFromModule(cases)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        assert result.wasSuccessful() and not result.skipped and result.testsRun
        asyncio.run(replay(core, base))
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
    required = {'OwnerWorker.start_load_kv', 'OwnerWorker._build_transfer_params',
                'OwnerWorker._cache_page_count', 'OwnerWorker._start_load_kv_async_fence',
                'OwnerWorker._record_send_reqs_ordered', '_as_int64_block_array',
                '_build_owner_transfer_params_sync', '_engram_prefetch_streams',
                '_engram_prefetch_events', '_wait_prefetch', '_engram_prefetch_stream',
                'HcuV41PcpEngram.prepare_embeddings', 'HcuV41PcpEngram._prefetch_lookup',
                'HcuV41PcpEngram.embed'}
    required.update({'OwnerWorker.shutdown', 'OwnerWorker.unregister_kv_caches',
                     'OwnerWorker._check_sender', 'OwnerWorker.get_finished', 'OwnerWorker._send_done',
                     'OwnerWorker._publish_prefill_handoff', 'OwnerWorker._write_ready',
                     '_drain_prefetch'})
    assert required <= hits.keys(), required - hits.keys()
    print('CPU target entry coverage', len(required), '/', len(required))
    print('CPU function calls (includes coroutine resumes)', sorted(hits.items()))


if __name__ == '__main__':
    main()
