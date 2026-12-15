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


def worker(canonical=False):
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    obj._canonical_pcp_sender = canonical
    obj._replica_pending = {}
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


def test_worker_binding_retains_native_constructor_and_globals(monkeypatch):
    original = native.MooncakeConnector.__init__
    calls = []
    monkeypatch.setattr(base.KVConnectorBase_V1, '__init__', lambda *args: None)
    monkeypatch.setattr(owned, '_init_native',
        lambda self, *args: calls.append(type(self)))
    monkeypatch.setattr(native.MooncakeConnectorWorker, 'shutdown', lambda self: None)
    monkeypatch.setattr(owned, 'get_pcp_group', lambda: NS(world_size=2, rank_in_group=1))
    connector = owned.MooncakeConnector(config(), base.KVConnectorRole.WORKER, NS())
    assert type(connector.connector_worker) is owned.HY4PCPMooncakeWorker
    assert calls == [owned.HY4PCPMooncakeWorker]
    assert native.MooncakeConnector.__init__ is original
    assert original.__globals__['MooncakeConnectorWorker'] is native.MooncakeConnectorWorker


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
        assert not obj._replica_pending
        await obj.record_send_reqs(NS(reqs_to_send={'cancelled': ('u', [])}, reqs_not_processed=()))
        await obj.record_send_reqs(NS(reqs_to_send={}, reqs_not_processed=('u',)))
        # Core frees an aborted request immediately; it never waits for ACKs.
        # Emitting a replica-only completion would strand an aggregator entry.
        assert not await obj.fetch_finished_sending_reqs()
        assert not obj._replica_pending and not obj.reqs_need_send
    asyncio.run(replay())


def test_default_replica_mode_keeps_nonzero_pcp_rank_dummy(monkeypatch, native_constructor):
    cfg, cache, calls = native_constructor
    monkeypatch.delenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', raising=False)
    monkeypatch.setattr(
        owned, 'get_pcp_group', lambda: NS(world_size=16, rank_in_group=7)
    )
    obj = owned.HY4PCPMooncakeWorker(cfg, 'probe', cache)
    try:
        assert not obj._pcp_request_sender
        assert not obj._canonical_pcp_sender
        assert obj._pcp_dummy_sender
        assert isinstance(obj._invalid_block_ids, queue.Queue)
        assert isinstance(obj._failed_recv_reqs, queue.Queue)
        assert not obj.get_block_ids_with_load_errors()
    finally:
        obj.__del__()
        obj._native_entered = False


def test_native_aggregator_keeps_kv_lease_until_primary_ack():
    aggregator = KVOutputAggregator(expected_finished_count=2)
    def output(sent=()):
        return ModelRunnerOutput.with_kv_conn_output_only(
            KVConnectorOutput(finished_sending=set(sent)))
    partial = aggregator.aggregate([output(), output(('r',))])
    assert not partial.kv_connector_output.finished_sending
    finished = aggregator.aggregate([output(('r',)), output()])
    assert finished.kv_connector_output.finished_sending == {'r'}


def test_unsupported_pcp_topology_fails_before_native_engine(monkeypatch):
    monkeypatch.setattr(owned, '_init_native',
        lambda *args: pytest.fail('native engine initialized'))
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match='TP1/PP1/DP1/DCP1'):
        owned.HY4PCPMooncakeWorker(cfg, 'probe', NS())


def test_failed_prevalidation_has_no_native_resources_to_destroy(monkeypatch):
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


def test_request_sender_filters_record_send_reqs_by_owner(monkeypatch):
    forwarded = []

    async def native_record_send_reqs(self, metadata):
        forwarded.append(metadata)

    monkeypatch.setattr(native.MooncakeConnectorWorker,
                        'record_send_reqs', native_record_send_reqs)
    monkeypatch.setattr(owned, 'get_pcp_group',
                        lambda: NS(rank_in_group=0))

    class Metadata:
        def __init__(self):
            self.reqs_to_send = {}
            self.reqs_not_processed = set()

    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    obj._pcp_request_sender = True
    obj.pcp_size = 2
    obj._replica_pending = {}
    obj.finished_sending_reqs = set()

    owner_transfer, cancel_owner_transfer = _transfers_for_owner(0, 2)
    (replica_done_transfer, replica_pending_transfer,
     cancel_replica_transfer) = _transfers_for_owner(1, 3)
    metadata = Metadata()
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
    assert obj._replica_pending == {
        replica_pending_transfer: 'replica-pending',
    }
    assert metadata.reqs_to_send['replica-done'] == (replica_done_transfer,
                                                      [[2]])


def test_bootstrap_query_rejects_incomplete_pcp_registration():
    server = object.__new__(owned.PcpMooncakeBootstrapServer)
    server.workers = {}
    first = owned.PcpRegisterWorkerPayload(
        engine_id='engine', dp_rank=0, tp_rank=0, pp_rank=0,
        addr='tcp://127.0.0.1:4000', pcp_rank=0, pcp_size=2,
        tp_size=1, pp_size=1,
    )
    asyncio.run(server.register_worker(first))

    with pytest.raises(Exception) as exc_info:
        asyncio.run(server.query())
    assert exc_info.value.status_code == 503

    second = owned.PcpRegisterWorkerPayload(
        engine_id='engine', dp_rank=0, tp_rank=0, pp_rank=0,
        addr='tcp://127.0.0.1:4001', pcp_rank=1, pcp_size=2,
        tp_size=1, pp_size=1,
    )
    asyncio.run(server.register_worker(second))
    result = asyncio.run(server.query())
    assert set(result[0].worker_addr) == {0, 1}


@pytest.mark.parametrize('hma', [False, True])
@pytest.mark.parametrize('raises', [False, True], ids=['timeout', 'exception'])
def test_bootstrap_failure_reports_native_load_failure(monkeypatch, hma, raises):
    obj = receiving_worker(hma=hma)
    obj._pending_bootstrap_queries = {}
    obj._remote_agents = {}

    async def no_discovery(remote_bootstrap_addr):
        obj._pending_bootstrap_queries.pop(remote_bootstrap_addr, None)
        if raises:
            raise ValueError('malformed bootstrap payload')

    monkeypatch.setattr(obj, '_connect_to_prefiller_bootstrap', no_discovery)
    meta = pull_meta([[11]])
    batch = {'decode-request': meta}
    asyncio.run(obj.handle_new_engine_id('late-engine', batch))

    assert meta.failed and meta.pull_tasks_count == 0
    assert batch == {'decode-request': meta}
    assert obj.finished_recving_reqs == {'decode-request'}
    assert obj.get_block_ids_with_load_errors() == (set() if hma else {11})
    assert obj._failed_recv_reqs.qsize() == int(hma)
    if hma:
        assert obj._failed_recv_reqs.get_nowait() == 'decode-request'


def test_default_bootstrap_query_preserves_native_pcp_metadata(monkeypatch):
    class Response:
        status_code = 200
        text = ''

        def raise_for_status(self):
            return None

        def json(self):
            return {
                '0': {
                    'engine_id': 'engine',
                    'pcp_size': 2,
                    'enable_dsa_cache_layer_split': False,
                    'worker_addr': {
                        '0': {'0': 'tcp://127.0.0.1:4000'},
                        '2': {'0': 'tcp://127.0.0.1:4001'},
                    },
                }
            }

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            return Response()

    monkeypatch.setattr(owned.httpx, 'AsyncClient', Client)
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    obj._pending_bootstrap_queries = {'bootstrap': asyncio.Event()}
    obj._remote_agents = {}
    obj._tp_size = {}
    obj._remote_pcp_senders = {}
    obj._remote_pcp_info = {}

    asyncio.run(obj._connect_to_prefiller_bootstrap('bootstrap'))

    assert obj._tp_size == {'engine': 2}
    assert obj._remote_pcp_info == {'engine': (2, False)}
    assert obj._remote_pcp_senders == {}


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
            raise ValueError('incompatible TP sizes')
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
def test_request_sender_rejects_external_bootstrap_before_native_init(monkeypatch, component):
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
def native_constructor(monkeypatch):
    """Execute Core's complete constructor; stub device/transport/thread leaves."""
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


def test_real_native_constructor_starts_one_bootstrap_for_sixteen_pcp_ranks(monkeypatch, native_constructor):
    cfg, cache, calls = native_constructor
    original = native.MooncakeConnectorWorker.__init__
    workers = []
    try:
        for rank in range(16):
            monkeypatch.setattr(owned, 'get_pcp_group', lambda rank=rank: NS(world_size=16, rank_in_group=rank))
            workers.append(owned.HY4PCPMooncakeWorker(cfg, 'probe', cache))
        assert calls.count('bootstrap start') == 1
        assert native.MooncakeConnectorWorker.__init__ is original
        assert original.__globals__['should_launch_bootstrap_server'] is native.should_launch_bootstrap_server
    finally:
        for obj in workers:
            obj.__del__()
            obj._native_entered = False


def test_request_sender_makes_nonzero_pcp_ranks_real_senders(
    monkeypatch, native_constructor
):
    cfg, cache, calls = native_constructor
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', '1')
    monkeypatch.setattr(
        owned, 'get_pcp_group', lambda: NS(world_size=16, rank_in_group=7)
    )
    obj = owned.HY4PCPMooncakeWorker(cfg, 'probe', cache)
    try:
        assert obj._pcp_request_sender
        assert not obj._pcp_dummy_sender
        assert isinstance(obj._invalid_block_ids, queue.Queue)
        assert not obj.get_block_ids_with_load_errors()
    finally:
        obj.__del__()
        obj._native_entered = False


def test_request_sender_rejects_active_layer_split_before_native_init(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER', '1')
    monkeypatch.setattr(owned, 'get_pcp_group',
                        lambda: NS(world_size=2, rank_in_group=0))
    monkeypatch.setattr(owned, '_init_native',
                        lambda *args: pytest.fail('native engine initialized'))
    cfg = config()
    cfg.additional_config = {'hcu_layer_split': {'enabled': True}}
    with pytest.raises(ValueError, match='cannot be combined with layer split'):
        owned.HY4PCPMooncakeWorker(cfg, 'probe', NS())


def test_partial_native_constructor_cleans_sender_without_masking_error(monkeypatch, native_constructor):
    cfg, cache, calls = native_constructor
    monkeypatch.setattr(owned, 'get_pcp_group', lambda: NS(world_size=16, rank_in_group=0))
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
    monkeypatch.setattr(owned, 'get_pcp_group', lambda: NS(world_size=16, rank_in_group=0))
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
