# SPDX-License-Identifier: Apache-2.0
"""Real Core connector and completion aggregation, without engine/GPU setup."""
import asyncio
import gc
import queue
import subprocess
import sys
import threading
from types import SimpleNamespace as NS
import weakref

import pytest

from hcu_vllm_das import hy4_pcp_mooncake as owned
from hcu_vllm_das.pcp_request_sender import PcpSenderTopology
from vllm.distributed.kv_transfer.kv_connector.v1 import base
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as native
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


def config(pcp=2):
    transfer = NS(engine_id='probe', kv_role='kv_producer',
                  kv_connector_extra_config={})
    transfer.get_from_extra_config = lambda name, default: transfer.kv_connector_extra_config.get(name, default)
    return NS(model_config=NS(hf_config=NS(model_type='hy_v4')),
        parallel_config=NS(prefill_context_parallel_size=pcp, data_parallel_size=1,
            tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1),
        kv_transfer_config=transfer)


@pytest.fixture
def pcp_group(monkeypatch):
    pcp = NS(world_size=2, rank_in_group=0, cpu_group=object())

    def gather(peers, local, *, group):
        assert group is pcp.cpu_group
        peers[:] = [local] * pcp.world_size

    monkeypatch.setattr(owned, 'get_pcp_group', lambda: pcp)
    monkeypatch.setattr(owned.torch.distributed, 'all_gather_object', gather)
    return pcp


def worker(canonical=False):
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    obj._canonical_pcp_sender = canonical
    obj._pcp_request_sender = False
    obj._pcp_receive_tasks = set()
    obj.reqs_need_send = {}
    obj.finished_sending_reqs = set()
    return obj


def receiving_worker(*, hma=False):
    obj = worker(canonical=True)
    obj.finished_recving_reqs = set()
    obj._failed_recv_reqs = queue.Queue()
    obj._invalid_block_ids = queue.Queue()
    obj._is_hma_required = hma
    obj.xfer_stats = NS(record_failed_recv=lambda: None)
    return obj


def pull_meta(blocks, *, transfer_id='transfer', count=0):
    return native.PullReqMeta(
        d_req_id='decode-request', transfer_id=transfer_id,
        local_block_ids=blocks, remote_engine_id='engine',
        remote_bootstrap_addr='bootstrap', pull_tasks_count=count,
    )


def test_connector_import_without_legacy_package():
    code = f"""
import importlib.abc
import sys
sys.path[:0] = {sys.path!r}
class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'vllm_hcu':
            raise AssertionError('retired package imported: ' + fullname)
sys.meta_path.insert(0, BlockLegacy())
from hcu_vllm_das.hy4_pcp_mooncake import MooncakeConnector
"""
    result = subprocess.run([sys.executable, '-B', '-c', code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_worker_binding_retains_native_constructor_and_globals(monkeypatch, pcp_group):
    original = native.MooncakeConnector.__init__
    calls = []
    monkeypatch.setattr(base.KVConnectorBase_V1, '__init__', lambda *args: None)
    monkeypatch.setattr(owned, '_init_native',
        lambda self, *args: calls.append(type(self)))
    monkeypatch.setattr(native.MooncakeConnectorWorker, 'shutdown', lambda self: None)
    pcp_group.rank_in_group = 1
    connector = owned.MooncakeConnector(config(), base.KVConnectorRole.WORKER, NS())
    assert type(connector.connector_worker) is owned.HY4PCPMooncakeWorker
    assert calls == [owned.HY4PCPMooncakeWorker]
    assert native.MooncakeConnector.__init__ is original
    assert original.__globals__['MooncakeConnectorWorker'] is native.MooncakeConnectorWorker


@pytest.mark.parametrize('flags, shared', [
    ((True, True), False), ((True, True), True), ((False, False), False),
    ((True, False), True), ((False, True), True),
])
def test_two_node_pcp_consensus_before_native_init(monkeypatch, pcp_group, flags, shared):
    from vllm.config.kv_transfer import KVTransferConfig

    monkeypatch.delenv('VLLM_HCU_MOONCAKE_LAYERWISE', raising=False)
    pcp_group.world_size = 16
    nodes = [config(pcp=16), config(pcp=16)]
    for cfg in nodes:
        cfg.kv_transfer_config = KVTransferConfig(
            kv_connector='MooncakeConnector', kv_role='kv_producer',
            kv_buffer_device='cuda', engine_id='shared' if shared else None,
        )
    ids = [cfg.kv_transfer_config.engine_id for cfg in nodes]
    assert (ids[0] == ids[1]) == shared
    peers = [(flags[i // 8], 0, ids[i // 8], None) for i in range(16)]
    joined, initialized = [], []

    def gather(output, local, *, group):
        assert group is pcp_group.cpu_group
        assert local == peers[pcp_group.rank_in_group]
        joined.append(pcp_group.rank_in_group)
        output[:] = peers

    def initialize(worker, cfg, engine_id, cache):
        assert cfg.kv_transfer_config.engine_id == engine_id
        initialized.append(engine_id)
        worker.engine_id = engine_id

    monkeypatch.setattr(owned.torch.distributed, 'all_gather_object', gather)
    monkeypatch.setattr(base.KVConnectorBase_V1, '__init__', lambda *args: None)
    monkeypatch.setattr(owned, '_init_native', initialize)
    monkeypatch.setattr(native.MooncakeConnectorWorker, 'shutdown', lambda self: None)
    for rank in range(16):
        pcp_group.rank_in_group = rank
        node = rank // 8
        cfg = nodes[node]
        cfg.kv_transfer_config.engine_id = ids[node]
        flag = 'VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER'
        if flags[node]:
            monkeypatch.setenv(flag, '1')
        else:
            monkeypatch.delenv(flag, raising=False)
        if flags[0] != flags[1]:
            with pytest.raises(ValueError, match='differs across PCP ranks'):
                owned.MooncakeConnector(cfg, base.KVConnectorRole.WORKER, NS())
            continue
        obj = owned.MooncakeConnector(cfg, base.KVConnectorRole.WORKER, NS())
        expected = ids[0] if flags[0] else ids[node]
        assert obj.engine_id == obj.connector_worker.engine_id == expected
    assert joined == list(range(16))
    assert len(initialized) == (16 if flags[0] == flags[1] else 0)


def test_invalid_local_switch_still_joins_pcp_collective(monkeypatch, pcp_group):
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', 'invalid')
    pcp_group.rank_in_group = 1

    def gather(output, local, *, group):
        output[:] = [(True, 0, 'head', None), local]

    monkeypatch.setattr(owned.torch.distributed, 'all_gather_object', gather)
    with pytest.raises(ValueError, match='PCP rank 1: .*must be a boolean'):
        owned.HY4PCPMooncakeWorker(config(), 'headless', NS())


def test_replica_does_not_bind_or_register_but_primary_delegates(monkeypatch):
    calls = []
    async def listener(self, event):
        calls.append(self)
        event.set()
    monkeypatch.setattr(native.MooncakeConnectorWorker, '_mooncake_sender_listener', listener)
    replica, primary = worker(), worker(True)
    for obj in (replica, primary):
        ready = threading.Event()
        asyncio.run(obj._mooncake_sender_listener(ready))
        assert ready.is_set()
    assert calls == [primary]


def test_replica_placeholders_finish_and_cancel_follow_native_completion_path():
    obj = worker()
    async def replay():
        await obj.record_send_reqs(NS(reqs_to_send={'r': ('t', [])}, reqs_not_processed=()))
        assert not await obj.fetch_finished_sending_reqs()
        await obj.record_send_reqs(NS(reqs_to_send={'r': ('t', [[3], [5]])}, reqs_not_processed=()))
        assert await obj.fetch_finished_sending_reqs() == {'r'}
        await obj.record_send_reqs(NS(reqs_to_send={'cancelled': ('u', [])}, reqs_not_processed=()))
        await obj.record_send_reqs(NS(reqs_to_send={}, reqs_not_processed=('u',)))
        # Core frees an aborted request immediately; it never waits for ACKs.
        # Emitting a replica-only completion would strand an aggregator entry.
        assert not await obj.fetch_finished_sending_reqs()
        assert not obj.reqs_need_send
    asyncio.run(replay())


def test_native_aggregator_keeps_kv_lease_until_primary_ack():
    aggregator = KVOutputAggregator(expected_finished_count=2)
    def output(sent=()):
        return ModelRunnerOutput.with_kv_conn_output_only(
            KVConnectorOutput(finished_sending=set(sent)))
    partial = aggregator.aggregate([output(), output(('r',))])
    assert not partial.kv_connector_output.finished_sending
    finished = aggregator.aggregate([output(('r',)), output()])
    assert finished.kv_connector_output.finished_sending == {'r'}


def test_pcp16_waits_for_remote_owner_ack_and_ignores_cancellation():
    transfer, cancelled = _transfers_for_owner(13, 2, 16)
    ranks = [worker(canonical=i == 0) for i in range(16)]
    aggregator = KVOutputAggregator(expected_finished_count=16)

    async def finished():
        outputs = [
            ModelRunnerOutput.with_kv_conn_output_only(
                KVConnectorOutput(finished_sending=await obj.fetch_finished_sending_reqs())
            ) for obj in ranks
        ]
        return aggregator.aggregate(outputs).kv_connector_output.finished_sending

    async def replay():
        for rank, obj in enumerate(ranks):
            obj.pcp_rank, obj.pcp_size, obj._pcp_request_sender = rank, 16, True
            await obj.record_send_reqs(NS(reqs_to_send={
                'r': (transfer, []), 'cancel': (cancelled, []),
            }, reqs_not_processed=set()))
            await obj.record_send_reqs(NS(reqs_to_send={'r': (transfer, [[1]])},
                                          reqs_not_processed={cancelled}))
            assert cancelled not in obj.reqs_need_send
        assert [i for i, obj in enumerate(ranks) if transfer in obj.reqs_need_send] == [13]
        assert not await finished()
        assert not await finished()
        ranks[13].reqs_need_send.pop(transfer)
        ranks[13].finished_sending_reqs.add('r')
        assert await finished() == {'r'}

    asyncio.run(replay())


def test_unsupported_pcp_topology_fails_before_native_engine(monkeypatch, pcp_group):
    monkeypatch.setattr(owned, '_init_native',
        lambda *args: pytest.fail('native engine initialized'))
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match='TP1/PP1/DP1/DCP1'):
        owned.HY4PCPMooncakeWorker(cfg, 'probe', NS())


def test_failed_prevalidation_has_no_native_resources_to_destroy(monkeypatch, pcp_group):
    calls = []
    monkeypatch.setattr(native.MooncakeConnectorWorker, 'shutdown', lambda self: calls.append(self))
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    cfg = config()
    cfg.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError):
        obj.__init__(cfg, 'probe', NS())
    obj.__del__()
    assert not calls


def test_public_external_connector_resolution_leaves_registry_unchanged():
    registry = KVConnectorFactory._registry.copy()
    cfg = NS(kv_connector='MooncakeConnector',
             kv_connector_module_path='hcu_vllm_das.hy4_pcp_mooncake')
    assert KVConnectorFactory.get_connector_class(cfg) is owned.MooncakeConnector
    assert KVConnectorFactory._registry == registry


def test_native_connector_name_preserves_core_compatibility_guards():
    from vllm.config.kv_transfer import KVTransferConfig
    cfg = KVTransferConfig(kv_connector='MooncakeConnector', kv_role='kv_producer',
        kv_buffer_device='cuda', kv_connector_module_path='hcu_vllm_das.hy4_pcp_mooncake')
    assert cfg.has_connector('MooncakeConnector')
    assert KVConnectorFactory.get_connector_class(cfg) is owned.MooncakeConnector


def test_non_pcp_consumer_uses_native_worker_without_pcp_group(monkeypatch):
    calls = []
    monkeypatch.setattr(owned, 'get_pcp_group',
        lambda: pytest.fail('non-PCP consumer queried the PCP group'))
    monkeypatch.setattr(owned, '_init_native',
        lambda self, *args: calls.append(args))
    monkeypatch.setattr(native.MooncakeConnectorWorker, 'shutdown', lambda self: None)
    cfg = config(pcp=1)
    cfg.parallel_config.data_parallel_size = 16
    cfg.kv_transfer_config.kv_role = 'kv_consumer'
    obj = owned.HY4PCPMooncakeWorker(cfg, 'consumer', NS())
    assert obj._canonical_pcp_sender and len(calls) == 1


def test_primary_records_ready_and_cancel_with_native_metadata():
    obj = worker(canonical=True)
    async def replay():
        await obj.record_send_reqs(NS(reqs_to_send={'r': ('t', [])}, reqs_not_processed=()))
        meta = obj.reqs_need_send['t']
        assert not meta.ready.is_set()
        await obj.record_send_reqs(NS(reqs_to_send={'r': ('t', [[3], [5]])}, reqs_not_processed=()))
        assert meta.ready.is_set() and meta.local_block_ids == [[3], [5]]
        assert not await obj.fetch_finished_sending_reqs()
        await obj.record_send_reqs(NS(reqs_to_send={'cancelled': ('u', [])}, reqs_not_processed=()))
        await obj.record_send_reqs(NS(reqs_to_send={}, reqs_not_processed=('u',)))
        assert 'u' not in obj.reqs_need_send
        assert 't' in obj.reqs_need_send
    asyncio.run(replay())


def _transfers_for_owner(owner, count, pcp_size=2):
    transfers = []
    for index in range(128):
        transfer_id = f"pcp-owner-{index}"
        if owned.pcp_sender_rank(transfer_id, pcp_size) == owner:
            transfers.append(transfer_id)
            if len(transfers) == count:
                return transfers
    raise AssertionError(f"not enough transfer IDs found for PCP owner {owner}")


@pytest.mark.parametrize('transfer_id', [None, '', 42, ['unhashable']])
def test_invalid_producer_id_never_creates_lease_or_cancellation(monkeypatch, transfer_id):
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', '1')
    cfg = config(pcp=16)
    cfg.cache_config = NS(block_size=64)
    cfg.scheduler_config = NS(disable_hybrid_kv_cache_manager=True)
    cache = NS(kv_cache_groups=[], transfer_groups=[], has_mamba_layers=False)
    scheduler = owned.HY4PCPMooncakeScheduler(cfg, 'probe', cache)
    for status in (native.RequestStatus.FINISHED_LENGTH_CAPPED,
                   native.RequestStatus.FINISHED_ABORTED):
        params = dict(do_remote_decode=True, transfer_id=transfer_id)
        request = NS(request_id='bad', kv_transfer_params=params, status=status)
        scheduler.on_new_request(request)
        scheduler.update_state_after_alloc(request, None, 0)
        assert scheduler.request_finished(request, ([3],)) == (False, None)
        assert not scheduler._reqs_need_send and not scheduler._reqs_not_processed
        assert params['do_remote_decode']  # Do not change shared input metadata.


def test_invalid_send_and_cancellation_do_not_strand_valid_requests():
    obj = worker()
    obj._pcp_request_sender = True
    obj.pcp_size = 16
    obj.pcp_rank = 7
    good, cancel, early, same_step = _transfers_for_owner(7, 4, pcp_size=16)

    async def replay():
        await obj.record_send_reqs(NS(reqs_to_send={
            'good': (good, []), 'bad': (42, []), 'cancel': (cancel, []),
        }, reqs_not_processed=()))
        assert set(obj.reqs_need_send) == {good, cancel}
        assert not obj.finished_sending_reqs
        await obj.record_send_reqs(NS(reqs_to_send={
            'good': (good, [[7]]), 'bad': (42, [[8]]),
            'same-step': (same_step, []),
        }, reqs_not_processed={None, early, cancel, same_step}))
        assert set(obj.reqs_need_send) == {good}
        assert obj.reqs_need_send[good].ready.is_set()
        assert obj.reqs_need_send[good].local_block_ids == [[7]]
        assert await obj.fetch_finished_sending_reqs() == {'bad'}

    asyncio.run(replay())


def test_request_sender_filters_record_send_reqs_by_owner(monkeypatch):
    forwarded = []

    async def native_record_send_reqs(self, metadata):
        forwarded.append(metadata)

    monkeypatch.setattr(native.MooncakeConnectorWorker,
                        'record_send_reqs', native_record_send_reqs)
    obj = worker(canonical=True)
    obj._pcp_request_sender = True
    obj.pcp_rank, obj.pcp_size = 0, 2

    owner_transfer, cancel_owner_transfer = _transfers_for_owner(0, 2)
    obj.reqs_need_send = {cancel_owner_transfer: object()}
    (replica_done_transfer, replica_pending_transfer,
     cancel_replica_transfer) = _transfers_for_owner(1, 3)
    metadata = native.MooncakeConnectorMetadata()
    metadata.reqs_to_send = {
        'owner': (owner_transfer, [[1]]),
        'replica-done': (replica_done_transfer, [[2]]),
        'replica-pending': (replica_pending_transfer, []),
    }
    metadata.reqs_not_processed = {
        cancel_owner_transfer, cancel_replica_transfer,
    }

    asyncio.run(obj.record_send_reqs(metadata))

    assert len(forwarded) == 1
    assert forwarded[0].reqs_to_send == {
        'owner': (owner_transfer, [[1]]),
    }
    assert forwarded[0].reqs_not_processed == {cancel_owner_transfer}
    assert obj.finished_sending_reqs == {'replica-done'}
    assert replica_pending_transfer not in obj.reqs_need_send
    assert metadata.reqs_to_send['replica-done'] == (replica_done_transfer,
                                                      [[2]])


@pytest.mark.parametrize('hma', [False, True])
@pytest.mark.parametrize('order', [('bad',), ('bad', 'good'), ('good', 'bad')])
@pytest.mark.parametrize('address', [None, '', '  ', 42, []])
def test_bootstrap_isolates_invalid_address(monkeypatch, hma, order, address):
    obj = receiving_worker(hma=hma)
    obj._pending_bootstrap_queries = {}
    obj._remote_agents = {}
    queries, pulls = [], []

    async def discover(addr):
        queries.append(addr)
        obj._remote_agents['engine'] = {}

    monkeypatch.setattr(obj, '_connect_to_prefiller_bootstrap', discover)
    monkeypatch.setattr(obj, 'receive_kv', lambda engine, batch: pulls.append(list(batch)))
    batch = {key: pull_meta([[1 if key == 'bad' else 2]], transfer_id=key) for key in order}
    for key, meta in batch.items():
        meta.d_req_id = key
    batch['bad'].remote_bootstrap_addr = address
    asyncio.run(obj.handle_new_engine_id('engine', batch))

    assert tuple(batch) == order and not obj._pending_bootstrap_queries
    assert queries == (['bootstrap'] if 'good' in batch else [])
    assert pulls == ([['good']] if 'good' in batch else [])
    assert obj.finished_recving_reqs == {'bad'}
    assert obj.get_block_ids_with_load_errors() == (set() if hma else {1})
    if hma:
        assert obj._failed_recv_reqs.get_nowait() == 'bad'
    assert obj._failed_recv_reqs.empty()


@pytest.mark.parametrize('hma', [False, True])
@pytest.mark.parametrize('raises', [False, True], ids=['timeout', 'exception'])
def test_bootstrap_failure_reports_native_load_failure(monkeypatch, hma, raises):
    obj = receiving_worker(hma=hma)
    obj._pending_bootstrap_queries = {}
    obj._remote_agents = {}

    async def no_discovery(remote_bootstrap_addr):
        if raises:
            raise ValueError('malformed bootstrap payload')

    monkeypatch.setattr(obj, '_connect_to_prefiller_bootstrap', no_discovery)
    meta = pull_meta([[11]])
    batch = {'decode-request': meta}
    asyncio.run(obj.handle_new_engine_id('late-engine', batch))

    assert not obj._pending_bootstrap_queries
    assert meta.failed and meta.pull_tasks_count == 0
    assert batch == {'decode-request': meta}
    assert obj.finished_recving_reqs == {'decode-request'}
    assert obj.get_block_ids_with_load_errors() == (set() if hma else {11})
    assert obj._failed_recv_reqs.qsize() == int(hma)
    if hma:
        assert obj._failed_recv_reqs.get_nowait() == 'decode-request'


@pytest.mark.parametrize("blocks, layout", [
    ([[-1]], (128, 1, True)), ([[8]], (128, 1, True)), ([[3], [4]], (128, 1, True)),
    ([[7]], (128, 2, True)), ([[7]], (64, 1, True)), ([[7]], (128, 1, False)),
])
def test_layerwise_rejects_invalid_destination_before_open(blocks, layout):
    d = receiving_worker(hma=True)
    d.vllm_config = NS(model_config=NS(hf_config=NS(model_type="hy_v4", hy4_standard_vl=True)),
                       speculative_config=NS(method="dfly"), kv_transfer_config=NS())
    d.block_size, d._physical_blocks_per_logical_kv_block = 128, 1
    assert d._block_layout == (128, 1, True)
    d.kv_cache_config = NS(num_blocks=8, transfer_groups=[object()])
    d.transfer_topo = NS(handshake_target_ranks=lambda _: [0])
    d._tp_size = {"engine": 1}
    d._remote_pcp_senders = {"engine": PcpSenderTopology(
        1, 1, 1, {0: {0: "tcp://localhost:1"}}, layerwise_block_layout=layout)}
    pull = pull_meta(blocks)
    d.receive_kv("engine", {"decode-request": pull})
    assert pull.failed and d.finished_recving_reqs == {"decode-request"}
    assert not d._pcp_receive_tasks


def test_delayed_pull_cannot_commit_after_sleep(monkeypatch):
    obj = receiving_worker()
    obj.is_kv_consumer = True
    obj._registration = original = owned.fence.Registration()
    obj._kv_unregistered = False
    obj.seen_base_addresses, obj._kv_data_lens = [1000], [128]
    obj.engine = NS(batch_unregister_memory=lambda _: 0, batch_register_memory=lambda *_: 0)
    data = native.MooncakeConnectorMetadata()
    pull = pull_meta([[1]])
    data.reqs_to_recv['engine']['decode-request'] = pull
    monkeypatch.setattr(native.MooncakeConnectorWorker, 'start_load_kv', lambda *_: None)
    obj.start_load_kv(data)
    assert pull.hcu_registration is original
    obj.unregister_kv_caches()
    obj._native_entered = True
    try:
        obj.restore_kv_caches()
        assert not pull.hcu_registration.acquire()
        assert obj._registration is not original and obj._registration.open
    finally:
        obj._native_entered = False


def test_register_retry_uses_core_timeout_and_pcp_payload(monkeypatch):
    obj = worker()
    obj._pcp_request_sender = True
    obj.engine_id, obj.hostname, obj.side_channel_port = 'p', '127.0.0.1', 9001
    obj.dp_rank = obj.tp_rank = obj.pp_rank = 0
    obj.tp_size = obj.pp_size = 1
    obj.pcp_rank, obj.pcp_size = 7, 16
    obj.vllm_config = NS()
    calls = []

    class Client:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json):
            calls.append((self.timeout, json))
            if len(calls) == 1:
                raise owned.httpx.ReadTimeout('reply lost')
            return NS(raise_for_status=lambda: None)

    monkeypatch.setattr(native, 'get_mooncake_bootstrap_addr', lambda _: ('127.0.0.1', 8998))
    monkeypatch.setattr(native.envs, 'VLLM_MOONCAKE_CONNECTOR_TIMEOUT', 17)
    monkeypatch.setattr(owned.httpx, 'AsyncClient', Client)
    asyncio.run(obj.register_worker_with_bootstrap())
    assert len(calls) == 2 and calls[0] == calls[1]
    timeout, payload = calls[0]
    assert timeout == 17 and payload['pcp_rank'] == 7 and payload['pcp_size'] == 16


@pytest.mark.parametrize('case', [
    'dense', 'pcp', 'sparse', 'empty-tp', 'empty-pp', 'unreachable', 'not-ready',
    'layer-split', 'partial-snapshot',
])
def test_bootstrap_query_retries_and_validates_before_publishing(monkeypatch, case):
    timeouts = []
    workers = {'0': {'0': 'tcp://127.0.0.1:4000'}}
    entry = {'engine_id': 'engine', 'worker_addr': workers}
    data = {'0': entry}
    if case == 'pcp':
        entry.update(pcp_request_sender=True, pcp_size=2, tp_size=1, pp_size=1)
        workers['1'] = {'0': 'tcp://127.0.0.1:4001'}
    elif case == 'partial-snapshot':
        data['1'] = {'engine_id': 'incomplete', 'worker_addr': {}}
    elif case == 'layer-split':
        entry['enable_dsa_cache_layer_split'] = True
    elif case == 'sparse':
        entry.update(pcp_size=2, enable_dsa_cache_layer_split=False)
        workers['2'] = {'0': 'tcp://127.0.0.1:4001'}
    elif case == 'empty-tp':
        workers.clear()
    elif case == 'empty-pp':
        workers['0'].clear()

    class Client:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            timeouts.append(self.timeout)
            if case == 'unreachable' or len(timeouts) == 1:
                raise owned.httpx.ReadError('connection reset')
            status = 503 if case == 'not-ready' and len(timeouts) <= 4 else 200
            return owned.httpx.Response(status, json=data,
                                        request=owned.httpx.Request('GET', url))

    monkeypatch.setattr(owned, '_BOOTSTRAP_QUERY_RETRY_SECONDS', 0)
    monkeypatch.setattr(native.envs, 'VLLM_MOONCAKE_CONNECTOR_TIMEOUT', 17)
    monkeypatch.setattr(native, '_BOOTSTRAP_MAX_ATTEMPTS', 3)
    monkeypatch.setattr(owned.httpx, 'AsyncClient', Client)
    obj = receiving_worker(hma=True)
    obj._pending_bootstrap_queries = {}
    obj._remote_agents = {}
    obj._tp_size = {}
    obj._remote_pcp_senders = {}
    obj.pp_rank, obj.pp_size = 0, 1
    obj.transfer_topo = NS(handshake_target_ranks=lambda size: list(range(size)))
    meta = pull_meta([[1]], transfer_id=_transfers_for_owner(1, 1)[0])
    targets = []

    async def receive(addr, pull_metas):
        targets.append((addr, pull_metas['decode-request'].pull_tasks_count))

    async def discover_and_pull():
        await obj.handle_new_engine_id('engine', {'decode-request': meta})
        await asyncio.sleep(0)  # Let Core's per-peer receive tasks run.

    monkeypatch.setattr(obj, 'receive_kv_from_single_worker', receive)
    asyncio.run(discover_and_pull())
    assert not obj._pending_bootstrap_queries

    if case not in ('dense', 'pcp', 'not-ready'):
        assert not obj._remote_agents and not targets
        assert meta.failed and obj.finished_recving_reqs == {'decode-request'}
        assert obj._failed_recv_reqs.get_nowait() == 'decode-request'
        assert timeouts == [17] * (3 if case == 'unreachable' else 2)
        return

    expected_rank = '1' if case == 'pcp' else '0'
    assert targets == [(workers[expected_rank]['0'], 1)]
    assert not meta.failed
    assert timeouts == [17] * (5 if case == 'not-ready' else 2)
    assert obj._tp_size == {'engine': 1}
    assert ('engine' in obj._remote_pcp_senders) == (case == 'pcp')


def test_mixed_batch_routes_once_per_owner_and_isolates_invalid_id(monkeypatch):
    obj = receiving_worker(hma=True)
    workers = {i: {0: f'tcp://localhost:{4000+i}'} for i in range(16)}
    obj._remote_pcp_senders = {'engine': PcpSenderTopology(16, 1, 1, workers)}
    obj._tp_size = {'engine': 1}
    obj.transfer_topo = NS(handshake_target_ranks=lambda size: [0])
    obj.pp_rank, obj.pp_size = 0, 1
    batch = {}
    expected = {}
    for i in range(64):
        req_id = str(i)
        meta = pull_meta([[i]], transfer_id=f'xfer-{i}')
        meta.d_req_id = req_id
        batch[req_id] = meta
        addr = workers[owned.pcp_sender_rank(meta.transfer_id, 16)][0]
        expected.setdefault(addr, set()).add(req_id)
    batch['bad'] = pull_meta([[64]], transfer_id='')
    batch['bad'].d_req_id = 'bad'
    calls = []

    async def receive(addr, group):
        calls.append((addr, set(group)))

    async def replay():
        obj.receive_kv('engine', batch)
        await asyncio.gather(*obj._pcp_receive_tasks)

    monkeypatch.setattr(obj, 'receive_kv_from_single_worker', receive)
    asyncio.run(replay())
    assert len(calls) == len(expected) and dict(calls) == expected
    assert obj._failed_recv_reqs.get_nowait() == 'bad'
    assert obj.finished_recving_reqs == {'bad'}


def test_default_route_failure_finishes_pull(monkeypatch):
    def missing_peer(*args):
        raise KeyError(1)

    monkeypatch.setattr(native.MooncakeConnectorWorker, 'receive_kv', missing_peer)
    obj = receiving_worker()
    obj._remote_pcp_senders = {}
    meta = pull_meta([[7]])
    obj.receive_kv('engine', {'decode-request': meta})
    assert meta.failed and obj.finished_recving_reqs == {'decode-request'}
    assert obj.get_block_ids_with_load_errors() == {7}


@pytest.mark.parametrize('failure', ['missing-owner', 'handshake', 'empty-transfer'])
def test_receive_topology_failure_uses_native_completion(failure):
    meta = pull_meta([[7, 8]], transfer_id=_transfers_for_owner(1, 1)[0])
    obj = receiving_worker(hma=True)
    obj._remote_pcp_senders = {'engine': PcpSenderTopology(
        pcp_size=2, tp_size=1, pp_size=1,
        worker_addr={0: {0: 'tcp://127.0.0.1:4000'}},
    )}
    obj._tp_size = {'engine': 1}
    obj.transfer_topo = NS(handshake_target_ranks=lambda size: [0])
    obj.pp_rank = 0
    obj.pp_size = 1
    if failure == 'handshake':
        def incompatible(size):
            raise AssertionError('incompatible TP sizes')
        obj.transfer_topo.handshake_target_ranks = incompatible
    elif failure == 'empty-transfer':
        meta.transfer_id = ''

    obj._receive_kv_from_pcp_senders('engine', {'decode-request': meta})

    assert meta.failed and meta.pull_tasks_count == 0
    assert obj.finished_recving_reqs == {'decode-request'}
    assert obj._failed_recv_reqs.get_nowait() == 'decode-request'
    assert not obj.get_block_ids_with_load_errors()


def test_failed_peer_waits_for_remaining_peer_before_completing():
    obj = receiving_worker(hma=True)
    meta = pull_meta([[13]], count=2)
    peers = [{'decode-request': meta} for _ in range(2)]
    error = native.MooncakeXferResponse(
        native.MooncakeXferResponseStatus.CONTINUE,
        err_reqs=['decode-request'], err_msg='injected transfer error',
    )
    obj.process_pulling_result(error, peers[0])
    obj.process_pulling_result(error, peers[0])  # Duplicate peer ACK is ignored.
    assert meta.failed and meta.pull_tasks_count == 1
    assert not obj.finished_recving_reqs
    assert obj._failed_recv_reqs.qsize() == 1

    response = native.MooncakeXferResponse(
        native.MooncakeXferResponseStatus.FINISH, ok_reqs=['decode-request'],
    )
    obj.process_pulling_result(response, peers[1])
    assert meta.pull_tasks_count == 0
    assert obj.finished_recving_reqs == {'decode-request'}
    assert obj._failed_recv_reqs.qsize() == 1


@pytest.mark.parametrize('blocks', [[], [[]], [[], []]])
def test_failed_release_only_pull_has_no_scheduler_notification(blocks):
    obj = receiving_worker(hma=True)
    meta = pull_meta(blocks)
    obj._fail_pull_metas({'decode-request': meta}, 'release-only pull failed')
    assert meta.failed
    assert not obj.finished_recving_reqs
    assert obj._failed_recv_reqs.empty()
    assert not obj.get_block_ids_with_load_errors()


def test_invalid_block_drain_preserves_core_queue():
    obj = receiving_worker()
    original_queue = obj._invalid_block_ids
    assert not obj.get_block_ids_with_load_errors()
    obj._invalid_block_ids.put({13, 17})
    obj._invalid_block_ids.put({17, 19})
    assert obj.get_block_ids_with_load_errors() == {13, 17, 19}
    assert not obj.get_block_ids_with_load_errors()
    assert obj._invalid_block_ids is original_queue


@pytest.mark.parametrize('failure', ['wire-error', 'unfinished', 'transport'])
def test_native_receiver_finishes_only_unsettled_requests(monkeypatch, failure):
    from contextlib import contextmanager

    obj = receiving_worker(hma=True)
    obj._kv_layout_id = 0
    obj._acked_layout_peers = set()
    obj._build_pull_metadata = lambda *args, **kwargs: NS()
    obj._encoder = NS(encode=lambda _: b'pull')
    obj._xfer_resp_decoder = NS(decode=lambda response: response)
    obj.async_zmq_ctx = NS()
    ok, failed = pull_meta([[1]], count=1), pull_meta([[2]], count=1)
    ok.d_req_id = 'ok'
    batch = {'ok': ok, 'failed': failed}
    responses = [native.MooncakeXferResponse(
        native.MooncakeXferResponseStatus.CONTINUE, ok_reqs=['ok'],
    )]
    if failure != 'transport':
        responses.append(native.MooncakeXferResponse(
            native.MooncakeXferResponseStatus.ERROR if failure == 'wire-error'
            else native.MooncakeXferResponseStatus.FINISH,
            err_msg='injected wire error',
        ))

    class Socket:
        def setsockopt(self, *args):
            pass
        async def send(self, data):
            pass
        async def recv(self):
            if not responses:
                raise OSError('injected transport failure')
            return responses.pop(0)

    @contextmanager
    def socket(*args, **kwargs):
        yield Socket()

    monkeypatch.setattr(native, 'make_zmq_socket', socket)
    asyncio.run(obj.receive_kv_from_single_worker('tcp://localhost:1', batch))
    assert not ok.failed and failed.failed
    assert ok.pull_tasks_count == failed.pull_tasks_count == 0
    assert obj.finished_recving_reqs == {'ok', 'decode-request'}
    assert obj._failed_recv_reqs.get_nowait() == 'decode-request'
    assert obj._failed_recv_reqs.empty()
    assert batch == {'ok': ok, 'failed': failed}


@pytest.mark.parametrize('failed', [False, True])
def test_request_sender_retains_receive_tasks_until_completion(monkeypatch, failed):
    obj = receiving_worker(hma=True)
    obj._remote_pcp_senders = {'engine': PcpSenderTopology(
        pcp_size=2, tp_size=1, pp_size=1,
        worker_addr={0: {0: 'tcp://localhost:4000'},
                     1: {0: 'tcp://localhost:4001'}},
    )}
    obj._tp_size = {'engine': 1}
    obj.transfer_topo = NS(handshake_target_ranks=lambda size: [0])
    obj.pp_rank = 0
    obj.pp_size = 1
    meta = pull_meta([[7]])
    gates = []

    async def receive(address, batch):
        gate = asyncio.get_running_loop().create_future()
        gates.append(weakref.ref(gate))
        await gate
        if failed:
            obj._fail_pull_metas(batch, 'injected transfer failure')
        else:
            obj.process_pulling_result(native.MooncakeXferResponse(
                native.MooncakeXferResponseStatus.FINISH,
                ok_reqs=list(batch),
            ), dict(batch))

    monkeypatch.setattr(obj, 'receive_kv_from_single_worker', receive)

    async def replay():
        obj._receive_kv_from_pcp_senders('engine', {'decode-request': meta})
        await asyncio.sleep(0)
        gc.collect()
        assert len(obj._pcp_receive_tasks) == 1
        assert gates[0]() is not None, 'Pending receive was garbage collected'
        gates[0]().set_result(None)
        await asyncio.gather(*obj._pcp_receive_tasks)
        assert not obj._pcp_receive_tasks

    asyncio.run(replay())
    assert meta.failed is failed
    assert meta.pull_tasks_count == 0
    assert obj.finished_recving_reqs == {'decode-request'}
    assert obj._failed_recv_reqs.qsize() == int(failed)


@pytest.mark.parametrize('component', ['scheduler', 'worker'])
def test_request_sender_rejects_external_bootstrap_before_native_init(monkeypatch, component, pcp_group):
    pcp_group.world_size = 16
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', '1')
    cfg = config(pcp=16)
    cfg.kv_transfer_config.kv_connector_extra_config['bootstrap_server_address'] = 'localhost:19100'
    monkeypatch.setattr(owned, '_init_native',
                        lambda *args: pytest.fail('native worker initialized'))
    monkeypatch.setattr(native.MooncakeConnectorScheduler, '__init__',
                        lambda *args: pytest.fail('native scheduler initialized'))
    cls = (owned.HY4PCPMooncakeWorker if component == 'worker'
           else owned.HY4PCPMooncakeScheduler)
    with pytest.raises(ValueError, match='bootstrap_server_address'):
        cls(cfg, 'probe', NS())


@pytest.mark.parametrize('enabled,pcp_size,role', [
    (False, 16, 'kv_producer'),
    (True, 1, 'kv_producer'),
    (True, 1, 'kv_consumer'),
])
def test_external_bootstrap_validation_keeps_other_modes(monkeypatch, enabled, pcp_size, role):
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', str(int(enabled)))
    cfg = config(pcp=pcp_size)
    cfg.kv_transfer_config.kv_role = role
    cfg.kv_transfer_config.kv_connector_extra_config['bootstrap_server_address'] = 'localhost:19100'
    owned._validate(cfg)


@pytest.fixture
def native_constructor(monkeypatch, pcp_group):
    """Execute Core's complete constructor; stub device/transport/thread leaves."""
    pcp_group.world_size = 16
    calls = []
    class Engine:
        def initialize(self, *args):
            return 0
        def get_rpc_port(self):
            return 19000
    class Loop:
        def is_running(self):
            return False
        def stop(self):
            pass
        def call_soon_threadsafe(self, function):
            calls.append('loop stop')
    class Thread:
        def __init__(self, **kwargs):
            pass
        def start(self):
            pass
        def join(self, **kwargs):
            calls.append('thread join')
    class Executor:
        def __init__(self, **kwargs):
            pass
        def shutdown(self, **kwargs):
            calls.append('executor shutdown')
    class Bootstrap:
        def __init__(self, *args):
            pass
        def start(self):
            calls.append('bootstrap start')
        def shutdown(self):
            calls.append('bootstrap shutdown')
    monkeypatch.setattr(native, 'TransferEngine', Engine)
    monkeypatch.setattr(native.torch.accelerator, 'current_device_index', lambda: 0)
    monkeypatch.setattr(native, 'current_platform', NS(set_device=lambda x: None))
    monkeypatch.setattr(native, 'get_ip', lambda: '127.0.0.1')
    monkeypatch.setattr(native, 'get_tensor_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(native, 'get_tensor_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(native, 'get_pp_group', lambda: NS(rank_in_group=0))
    monkeypatch.setattr(native.asyncio, 'new_event_loop', Loop)
    monkeypatch.setattr(native.threading, 'Thread', Thread)
    monkeypatch.setattr(native, 'ThreadPoolExecutor', Executor)
    monkeypatch.setattr(native, 'MooncakeBootstrapServer', Bootstrap)
    monkeypatch.setattr(native, 'get_mooncake_bootstrap_addr', lambda cfg: ('localhost', 19033))
    monkeypatch.setattr(native.MooncakeConnectorWorker, '_sync_block_size_with_kernel', lambda self: None)
    monkeypatch.setattr(native, 'get_current_attn_backends', lambda cfg: [])
    monkeypatch.setattr(native, 'TransferTopology', lambda **kwargs: NS(**kwargs))
    monkeypatch.setattr(native.zmq.asyncio, 'Context', lambda: NS(term=lambda: None))
    cfg = config(pcp=16)
    cfg.parallel_config.data_parallel_index = 0
    cfg.parallel_config.data_parallel_rank_local = 0
    cfg.parallel_config.local_engines_only = False
    cfg.cache_config = NS(block_size=64)
    cfg.model_config.use_mla = True
    cfg.model_config.get_total_num_kv_heads = lambda: 1
    cache = NS(kv_cache_groups=[], transfer_groups=[], has_mamba_layers=False)
    return cfg, cache, calls


def test_real_native_constructor_starts_one_bootstrap_for_sixteen_pcp_ranks(
    monkeypatch, native_constructor, pcp_group
):
    monkeypatch.delenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', raising=False)
    cfg, cache, calls = native_constructor
    original = native.MooncakeConnectorWorker.__init__
    workers = []
    try:
        for rank in range(16):
            pcp_group.rank_in_group = rank
            workers.append(owned.HY4PCPMooncakeWorker(cfg, 'probe', cache))
        assert calls.count('bootstrap start') == 1
        assert native.MooncakeConnectorWorker.__init__ is original
        assert original.__globals__['should_launch_bootstrap_server'] is native.should_launch_bootstrap_server
    finally:
        for obj in workers:
            obj.__del__()
            obj._native_entered = False


@pytest.mark.parametrize('enabled', [False, True])
def test_nonzero_pcp_rank_listens_and_sends_only_when_enabled(
    monkeypatch, native_constructor, pcp_group, enabled
):
    cfg, cache, calls = native_constructor
    flag = 'VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER'
    if enabled:
        monkeypatch.setenv(flag, '1')
    else:
        monkeypatch.delenv(flag, raising=False)
    pcp_group.rank_in_group = 7

    async def listener(self, ready):
        calls.append('listener')
        ready.set()

    async def replay(obj, transfer_id):
        ready = threading.Event()
        await obj._mooncake_sender_listener(ready)
        assert ready.is_set()
        assert calls == (['listener'] if enabled else [])
        for blocks in ([], [[3]]):
            metadata = NS(reqs_to_send={'r': (transfer_id, blocks)}, reqs_not_processed=())
            await obj.record_send_reqs(metadata)

    monkeypatch.setattr(native.MooncakeConnectorWorker, '_mooncake_sender_listener', listener)
    obj = owned.HY4PCPMooncakeWorker(cfg, 'probe', cache)
    try:
        assert isinstance(obj._invalid_block_ids, queue.Queue)
        assert isinstance(obj._failed_recv_reqs, queue.Queue)
        assert not obj.get_block_ids_with_load_errors()
        (transfer_id,) = _transfers_for_owner(7, 1, pcp_size=16)
        asyncio.run(replay(obj, transfer_id))
        if enabled:
            assert obj.reqs_need_send[transfer_id].ready.is_set()
            assert not obj.finished_sending_reqs
        else:
            assert not obj.reqs_need_send
            assert obj.finished_sending_reqs == {'r'}
    finally:
        obj.__del__()
        obj._native_entered = False


def test_request_sender_rejects_active_layer_split_before_native_init(monkeypatch, pcp_group):
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', '1')
    monkeypatch.setattr(owned, '_init_native',
                        lambda *args: pytest.fail('native engine initialized'))
    cfg = config()
    cfg.additional_config = {'hcu_layer_split': {'enabled': True}}
    with pytest.raises(ValueError, match='cannot be combined with layer split'):
        owned.HY4PCPMooncakeWorker(cfg, 'probe', NS())


def test_partial_native_constructor_cleans_sender_without_masking_error(monkeypatch, native_constructor):
    cfg, cache, calls = native_constructor
    def fail(self):
        raise OSError('bootstrap bind failed')
    monkeypatch.setattr(native.MooncakeBootstrapServer, 'start', fail)
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    with pytest.raises(OSError, match='bootstrap bind failed'):
        obj.__init__(cfg, 'probe', cache)
    obj.__del__()
    assert calls.count('executor shutdown') == 1
    assert calls.count('bootstrap shutdown') == 1
    assert calls.count('loop stop') == calls.count('thread join') == 1


def test_external_bootstrap_remains_external_with_pcp(monkeypatch, native_constructor):
    monkeypatch.delenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', raising=False)
    cfg, cache, calls = native_constructor
    cfg.kv_transfer_config.kv_connector_extra_config['bootstrap_server_address'] = 'localhost:19100'
    obj = owned.HY4PCPMooncakeWorker(cfg, 'probe', cache)
    obj.__del__()
    obj._native_entered = False
    assert 'bootstrap start' not in calls


def test_real_non_pcp_consumer_retains_receiver_constructor(monkeypatch, native_constructor):
    cfg, cache, calls = native_constructor
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.kv_transfer_config.kv_role = 'kv_consumer'
    monkeypatch.setattr(owned, 'get_pcp_group', lambda: pytest.fail('PCP queried'))
    obj = owned.HY4PCPMooncakeWorker(cfg, 'consumer', cache)
    assert obj.is_kv_consumer and hasattr(obj, 'receiver_loop')
    obj.__del__()
    obj._native_entered = False
    assert 'bootstrap start' not in calls
