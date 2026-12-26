# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Byte-exact replicated DSA state over nonidentity P/D block mappings."""
from __future__ import annotations

import ast
import asyncio
import ctypes
import importlib.util
import logging
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def aux():
    path = Path(__file__).resolve().parents[2] / "vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake/step5_aux.py"
    spec = importlib.util.spec_from_file_location("step5_aux_tested", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_state():
    state = SimpleNamespace(
        num_layers=2, dtype=torch.bfloat16, block_size=16, regions_per_page=2,
        geometry=SimpleNamespace(region_size=8, proxy_dim=4),
        pending=real_pending(32), step_cache={},
        summary=torch.zeros((2, 26, 1, 4), dtype=torch.float8_e4m3fn),
        pending_key=torch.zeros((2, 32, 8, 4), dtype=torch.bfloat16),
        pending_z=torch.zeros((2, 32, 8, 4), dtype=torch.bfloat16),
    )
    state.ensure_allocated = lambda cache, device: None
    return state


def make_manager(aux, producer, rank=0, *, eager=True):
    state = make_state()
    names = [f"model.layers.{i}.self_attn" for i in range(2)]
    indexers = {name: SimpleNamespace(state=state, slot=i) for i, name in enumerate(names)}
    caches = {name: torch.empty((13, 4 if producer else 1, 16, 8), dtype=torch.uint8)
              for name in names}
    engine = SimpleNamespace(registrations=[])
    engine.batch_register_memory = lambda ptrs, sizes: (engine.registrations.extend(zip(ptrs, sizes)) or 0)
    worker = SimpleNamespace(
        is_kv_producer=producer, engine=engine, seen_base_addresses=[], tp_rank=rank,
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4),
                                   model_config=SimpleNamespace(enforce_eager=eager)),
        _layer_group_indices={name: 0 for name in names},
        _logical_to_kernel_block_ids=lambda groups: [list(g) for g in groups],
        transfer_topo=SimpleNamespace(tp_ratio=lambda other: -4),
    )
    return aux.Step5AuxManager(worker, indexers, caches), state, indexers, worker


def connector_lifecycle_methods():
    source = Path(__file__).resolve().parents[2] / "vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"
    tree = ast.parse(source.read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    methods = {"MooncakeConnector": ["bind_connector_metadata", "get_finished"],
               "MooncakeConnectorWorker": ["start_load_kv", "_start_load_kv", "_run_pull", "record_send_reqs",
                                          "fetch_finished_sending_reqs", "get_finished",
                                          "process_pulling_result"]}
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for name, wanted in methods.items():
        node = classes[name]
        node.body = [item for item in node.body
                     if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and item.name in wanted]
        body.append(node)

    class Base:
        def bind_connector_metadata(self, metadata):
            self._connector_metadata = metadata

    namespace = {"KVConnectorBase_V1": Base, "MooncakeConnectorMetadata": SimpleNamespace,
                 "SupportsHMA": type("SupportsHMA", (), {}), "asyncio": asyncio,
                 "logger": logging.getLogger('step5-aux-tests')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(source), "exec"), namespace)
    return namespace["MooncakeConnector"], namespace["MooncakeConnectorWorker"]


@pytest.mark.parametrize("empty_groups", [[], [[]], [[], []]])
@pytest.mark.parametrize("real_groups", [[[0]], [[], [0]]])
def test_cleanup_ack_does_not_publish_a_retired_request(monkeypatch, empty_groups, real_groups):
    _, worker_type = connector_lifecycle_methods()
    events = []
    monkeypatch.setitem(worker_type.process_pulling_result.__globals__, "log_ttft_event",
                        lambda event, **data: events.append((event, data["req_id"])))
    worker = SimpleNamespace(finished_recving_reqs=set(), _glm53_pull=lambda: False)
    pulls = {
        "aborted": SimpleNamespace(local_block_ids=empty_groups, pull_tasks_count=2,
                                   d_req_id="retired", transfer_id="cleanup"),
        "live": SimpleNamespace(local_block_ids=real_groups, pull_tasks_count=2,
                                d_req_id="allocated", transfer_id="data"),
    }
    response = SimpleNamespace(ok_reqs=["aborted", "live", "aborted"], err_reqs=[])
    worker_type.process_pulling_result(worker, response, pulls)
    assert worker.finished_recving_reqs == set()
    assert all(p.pull_tasks_count == 1 for p in pulls.values())
    worker_type.process_pulling_result(worker, response, pulls)
    assert all(p.pull_tasks_count == 0 for p in pulls.values())
    assert worker.finished_recving_reqs == {"allocated"}
    assert events == [("d_kv_ready", "allocated")]
    # Mirror the scheduler's invariant: the preallocation abort was removed,
    # while the allocated request remains tracked until receive completion.
    scheduler_requests = {"allocated": object()}
    assert worker.finished_recving_reqs <= scheduler_requests.keys()


def test_model_runner_v2_binding_captures_before_deferred_start_load(aux):
    connector_type, worker_type = connector_lifecycle_methods()
    manager, state, indexers, worker = make_manager(aux, True)
    worker._step5_aux = manager
    worker.is_kv_consumer = False
    connector = connector_type()
    connector.connector_worker = worker
    metadata = SimpleNamespace(dsa_source_blocks={"x": [[7]]}, dsa_preempted=set(),
                               reqs_not_processed=set(), reqs_to_recv={}, reqs_to_send={})
    # Runner V2 binds before forward, but calls start_load_kv after forward.
    connector.bind_connector_metadata(metadata)
    assert connector._connector_metadata is metadata
    md = SimpleNamespace(query_start_loc=torch.tensor([0, 6]),
                         seq_lens=torch.tensor([6]), block_table=torch.tensor([[7]]))
    schedule = SimpleNamespace(decode=False, spec=False,
                               requests=[SimpleNamespace(row=0, pending_row_in=-1)])
    values = torch.arange(24).reshape(6, 1, 4).to(torch.bfloat16)
    manager.capture(next(iter(indexers.values())), md, schedule, values, values + 1)
    row = manager.pools[id(state)].get((0, 7))
    assert torch.equal(manager.pools[id(state)].tensor[0, row, 0, :6], values[:, 0])
    # A late start hook must not revive a transfer whose acknowledgements won
    # the race with post-forward bookkeeping.
    manager.release("x")
    worker_type.start_load_kv(worker, metadata)
    assert not manager._sources


def test_binding_releases_aborted_source_before_forward(aux):
    connector_type, _ = connector_lifecycle_methods()
    manager, state, _, worker = make_manager(aux, True)
    worker._step5_aux = manager
    manager.track_source("x", [[7]])
    manager.pools[id(state)].acquire((0, 7))
    connector = connector_type()
    connector.connector_worker = worker
    connector.bind_connector_metadata(SimpleNamespace(dsa_source_blocks={}, dsa_preempted=set(),
                                                      reqs_not_processed={"x"}, reqs_to_send={}))
    assert not manager._sources
    with pytest.raises(RuntimeError, match="no indexer tail"):
        manager.pools[id(state)].get((0, 7))


def test_binding_without_step5_preserves_base_contract():
    connector_type, _ = connector_lifecycle_methods()
    connector = connector_type()
    connector.connector_worker = SimpleNamespace()
    metadata = object()
    connector.bind_connector_metadata(metadata)
    assert connector._connector_metadata is metadata


def _send_worker(worker_type, monkeypatch):
    monkeypatch.setitem(worker_type.record_send_reqs.__globals__, "SendBlockMeta",
                        lambda **kw: SimpleNamespace(**kw, expire_time=float("inf"), consumers=set()))
    monkeypatch.setitem(worker_type.record_send_reqs.__globals__, "envs",
                        SimpleNamespace(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=60))
    monkeypatch.setitem(worker_type.record_send_reqs.__globals__, "time", __import__('time'))
    monkeypatch.setitem(worker_type.record_send_reqs.__globals__, "log_ttft_event",
                        lambda *args, **kwargs: None)
    send = SimpleNamespace(p_req_id="done", transfer_id="x", local_block_ids=[],
                           ready=asyncio.Event(), expire_time=float("inf"), consumers=set())
    worker = SimpleNamespace(reqs_need_send={"x": send}, _pcp_dummy_sender=False,
                             _retired_transfers=SimpleNamespace(
                                 add=lambda *args: None, discard=lambda tid: None),
                             _early_releases=SimpleNamespace(
                                 pop=lambda tid: None, expire=lambda: None),
                             finished_sending_reqs=set(), _kv_send_error=None)
    worker.record_send_reqs = worker_type.record_send_reqs.__get__(worker)
    return worker, send


@pytest.mark.parametrize("followup", ["cancel", "finish", "replace"])
def test_mixed_send_registration_precedes_readiness(monkeypatch, followup):
    import threading
    _, worker_type = connector_lifecycle_methods()
    worker, send = _send_worker(worker_type, monkeypatch)
    started, release = threading.Event(), threading.Event()

    def synchronize():
        started.set()
        assert release.wait(5)

    events = iter([SimpleNamespace(synchronize=synchronize), None])
    worker._step5_aux = SimpleNamespace(prepare_pulls=lambda pulls: None,
                                        prepare_send=lambda ids: next(events))
    worker.is_kv_producer, worker.is_kv_consumer = True, False
    worker.sender_loop = object()
    tasks = []

    def submit(coro, loop):
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)

    def start(reqs, cancelled=()):
        worker_type.start_load_kv(worker, SimpleNamespace(
            reqs_to_recv={}, reqs_to_send=reqs, reqs_not_processed=set(cancelled),
            aborted_req_ids={worker.reqs_need_send[tid].p_req_id for tid in cancelled},
            prefill_tokens={}))
        return tasks[-1]

    async def run():
        first = start({"done": ("x", [[7]]), "new": ("y", [])})
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert not send.ready.is_set()
            if followup == "finish":
                await start({"new": ("y", [[9]])})
            elif followup == "cancel":
                await start({}, ["y"])
            else:
                await start({}, ["x"])
                await start({"replacement": ("x", [])})
        finally:
            release.set()
            await first
        if followup == "replace":
            assert not send.ready.is_set()
            assert worker.reqs_need_send["x"].p_req_id == "replacement"
            assert not worker.reqs_need_send["x"].ready.is_set()
        else:
            assert send.ready.is_set() and send.local_block_ids == [[7]]
            if followup == "cancel":
                assert "y" not in worker.reqs_need_send
            else:
                assert worker.reqs_need_send["y"].ready.is_set()
                assert worker.reqs_need_send["y"].local_block_ids == [[9]]
    asyncio.run(run())


def test_failed_send_fence_reaches_worker_poll(monkeypatch):
    _, worker_type = connector_lifecycle_methods()
    worker, send = _send_worker(worker_type, monkeypatch)
    worker.is_kv_producer, worker.is_kv_consumer = True, False
    worker.sender_loop = object()
    worker.fetch_finished_sending_reqs = worker_type.fetch_finished_sending_reqs.__get__(worker)

    def fail():
        raise RuntimeError("fence failed")

    worker._step5_aux = SimpleNamespace(prepare_pulls=lambda pulls: None,
                                        prepare_send=lambda ids: SimpleNamespace(synchronize=fail))
    from concurrent.futures import Future
    def submit(coro, loop):
        future = Future()
        try:
            future.set_result(asyncio.run(coro))
        except Exception as exc:
            future.set_exception(exc)
        return future
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)
    worker_type.start_load_kv(worker, SimpleNamespace(
        reqs_to_recv={}, reqs_to_send={"done": ("x", [[7]])}, reqs_not_processed=set()))
    assert not send.ready.is_set()
    with pytest.raises(RuntimeError, match="fence failed"):
        worker_type.get_finished(worker)


def test_completed_step5_send_is_published_before_forward_only_once(aux, monkeypatch):
    connector_type, worker_type = connector_lifecycle_methods()
    worker, send = _send_worker(worker_type, monkeypatch)
    manager, _, _, _ = make_manager(aux, True)
    worker._step5_aux = manager
    worker.is_kv_producer = True
    worker.is_kv_consumer = False
    worker.sender_loop = object()
    worker.start_load_kv = worker_type.start_load_kv.__get__(worker)
    pending = []
    monkeypatch.setattr(asyncio, 'run_coroutine_threadsafe',
                        lambda coro, loop: pending.append(coro))
    connector = connector_type()
    connector.connector_worker = worker
    metadata = SimpleNamespace(dsa_source_blocks={"x": [[7]]}, dsa_preempted=set(), reqs_not_processed=set(),
                               reqs_to_recv={}, reqs_to_send={"done": ("x", [[7]])}, prefill_tokens={})
    connector.bind_connector_metadata(metadata)
    assert len(pending) == 1  # Before model forward.
    worker.start_load_kv(metadata)  # Runner V2's later post-forward hook.
    assert len(pending) == 1
    asyncio.run(pending.pop())
    assert send.ready.is_set() and send.local_block_ids == [[7]]
    assert send.p_req_id == "done"
    assert manager._sources["x"].sealed


def test_producer_readiness_fence_does_not_publish_or_block_event_loop(monkeypatch):
    import threading
    _, worker_type = connector_lifecycle_methods()
    worker, send = _send_worker(worker_type, monkeypatch)
    started, completed = threading.Event(), threading.Event()
    def synchronize():
        started.set()
        assert completed.wait(5)
    metadata = SimpleNamespace(reqs_to_send={"done": ("x", [[7]])}, reqs_not_processed=set(), prefill_tokens={})
    async def run():
        task = asyncio.create_task(worker.record_send_reqs(
            metadata, SimpleNamespace(synchronize=synchronize)))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert not send.ready.is_set()
        finally:
            completed.set()
        await task
        assert send.ready.is_set()
    asyncio.run(run())


@pytest.mark.parametrize('capturing', [False, True])
def test_producer_fence_records_the_worker_stream_before_next_forward(aux, monkeypatch, capturing):
    manager = object.__new__(aux.Step5AuxManager)
    manager._lock = threading.RLock()
    first = SimpleNamespace(is_cuda=True, device='producer-device')
    manager._allocations = {0: (None, [first], None)}
    manager._validate_allocations = lambda: None
    stream = object()
    event = SimpleNamespace(record=lambda s: recorded.append(s))
    recorded = []
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: stream if device == first.device else None)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: event)
    if capturing:
        with pytest.raises(RuntimeError, match='outside CUDA graphs'):
            manager.prepare_send([])
        assert not recorded
    else:
        assert manager.prepare_send([]) is event
        assert recorded == [stream]


@pytest.mark.parametrize("blocks", [[], [[]], [[], []]])
def test_notification_only_pull_skips_all_auxiliary_restoration(aux, blocks):
    manager = object.__new__(aux.Step5AuxManager)
    pull = SimpleNamespace(d_req_id="d", local_block_ids=blocks, num_prompt_tokens=0,
                           dsa_aux={"stale": object()})
    # No worker/mapper exists: notification handling must return before either
    # translating blocks or accessing any summary/pending-region storage.
    manager.prepare_pull(pull)
    assert pull.dsa_aux == {}


def test_allocated_pull_still_requires_prompt_length(aux):
    manager, state, _, _ = make_manager(aux, False)
    with pytest.raises(ValueError, match="prompt token count"):
        manager.prepare_pull(SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=0))
    assert not state.pending._row_of_slot


@pytest.mark.parametrize("cancelled_first", [True, False])
def test_preallocation_abort_notification_survives_mixed_worker_batch(aux, monkeypatch, cancelled_first):
    source = Path(__file__).resolve().parents[2] / "vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"
    tree = ast.parse(source.read_text())
    scheduler = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "MooncakeConnectorScheduler")
    finish = next(n for n in scheduler.body if isinstance(n, ast.FunctionDef)
                  and n.name == "request_finished")
    namespace = {"logger": logging.getLogger(__name__)}
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), finish]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 str(source), "exec"), namespace)
    scheduler_state = SimpleNamespace(is_kv_producer=False, _needs_step5_aux=False, _reqs_need_recv={},
                                      _valid_pull=lambda params: True, _pull_dispatched=lambda params: False)
    request = SimpleNamespace(request_id="cancelled", status="aborted",
        kv_transfer_params={"transfer_id": "x", "do_remote_prefill": True,
                            "remote_engine_id": "producer", "remote_bootstrap_addr": "bootstrap"})
    assert namespace['request_finished'](scheduler_state, request, ()) == (False, None)
    _, blocks = scheduler_state._reqs_need_recv['cancelled']
    assert blocks == []

    _, worker_type = connector_lifecycle_methods()
    manager, state, _, worker = make_manager(aux, False)
    worker._step5_aux = manager
    worker.is_kv_consumer = True
    worker._remote_agents = {("producer", "bootstrap"): SimpleNamespace(engine_id="producer")}
    worker.receiver_loop = object()
    cancelled = SimpleNamespace(d_req_id="cancelled", local_block_ids=blocks, num_prompt_tokens=0,
                                remote_bootstrap_addr="bootstrap", dsa_aux={})
    active = SimpleNamespace(d_req_id="active", local_block_ids=[[2]], num_prompt_tokens=8,
                             remote_bootstrap_addr="bootstrap", dsa_aux={})
    pulls = dict([("cancelled", cancelled), ("active", active)] if cancelled_first
                 else [("active", active), ("cancelled", cancelled)])
    dispatched = []
    worker.receive_kv = lambda agent, batch: dispatched.append((agent.engine_id, batch))
    worker._start_load_kv = worker_type._start_load_kv.__get__(worker)
    worker._run_pull = worker_type._run_pull.__get__(worker)
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", lambda coro, loop: asyncio.run(coro))
    worker_type.start_load_kv(worker, SimpleNamespace(reqs_to_recv={"producer": pulls},
        reqs_to_send={}, reqs_not_processed=set()))
    assert dispatched == [("producer", pulls)]
    assert cancelled.dsa_aux == {}
    assert active.dsa_aux
    assert len(state.pending._row_of_slot) == 1


def copy_registered(source_worker, destination_worker, pointers):
    sources, targets, sizes = pointers
    for source, target, size in zip(sources, targets, sizes):
        assert any(base <= source and source + size <= base + length
                   for base, length in source_worker.engine.registrations)
        assert any(base <= target and target + size <= base + length
                   for base, length in destination_worker.engine.registrations)
        ctypes.memmove(target, source, size)


@pytest.mark.parametrize("tokens", [1, 5, 8, 9, 15, 16, 17, 31, 32, 33])
def test_replicated_summaries_and_last_region_survive_tp1_to_tp4(aux, tokens):
    producer, pstate, indexers, pworker = make_manager(aux, True)
    count = (tokens + 15) // 16
    source_blocks = [7, 3, 11][:count]
    destination_blocks = [2, 5, 1][:count]
    producer.track_source("x", [[source_blocks[0]]])
    md = SimpleNamespace(
        query_start_loc=torch.tensor([0, tokens]), seq_lens=torch.tensor([tokens]),
        block_table=torch.tensor([source_blocks]),
    )
    schedule = SimpleNamespace(decode=False, spec=False,
                               requests=[SimpleNamespace(row=0, pending_row_in=-1)])
    expected = []
    for indexer in indexers.values():
        values = torch.arange(tokens * 4).reshape(tokens, 1, 4).to(torch.bfloat16)
        values += indexer.slot * 100
        producer.capture(indexer, md, schedule, values, values + 1)
        pstate.summary[indexer.slot].copy_((torch.arange(104).reshape(26, 1, 4) % 31).to(torch.float8_e4m3fn))
        length = (tokens - 1) % 8 + 1
        tail = torch.zeros((2, 8, 4), dtype=torch.bfloat16)
        tail[0, :length] = values[-length:, 0]
        tail[1, :length] = (values + 1)[-length:, 0]
        expected.append(tail)
    # Growing a chunked prefill's block list must retain its snapshot row.
    producer.track_source("x", [source_blocks])

    for rank in range(4):
        consumer, dstate, _, dworker = make_manager(aux, False, rank)
        pull = SimpleNamespace(d_req_id="d", local_block_ids=[destination_blocks], num_prompt_tokens=tokens, dsa_aux={})
        consumer.prepare_pull(pull)
        peer = SimpleNamespace(remote_tp_size=4, dsa_aux={"d": pull.dsa_aux})
        copy_registered(pworker, dworker, producer.transfer_parameters(
            "d", peer,
            [source_blocks], [destination_blocks],
        ))
        slot = destination_blocks[-1] * 2 + ((tokens - 1) % 16) // 8
        row = dstate.pending._row_of_slot[slot]
        for layer in range(2):
            for source_block, destination_block in zip(source_blocks, destination_blocks):
                assert torch.equal(
                    pstate.summary[layer, source_block * 2:(source_block + 1) * 2].view(torch.uint8),
                    dstate.summary[layer, destination_block * 2:(destination_block + 1) * 2].view(torch.uint8),
                )
            assert torch.equal(dstate.pending_key[layer, row], expected[layer][0])
            assert torch.equal(dstate.pending_z[layer, row], expected[layer][1])
    producer.release("x")
    with pytest.raises(RuntimeError, match="no indexer tail"):
        producer.pools[id(pstate)].get((0, source_blocks[0]))


@pytest.mark.parametrize("past,query,decode", [(3, 2, False), (7, 1, True),
                                               (15, 1, True), (29, 4, False)])
def test_tail_capture_precedes_pending_release_at_chunk_and_region_boundaries(aux, past, query, decode):
    manager, state, indexers, _ = make_manager(aux, True)
    tokens = past + query
    blocks = [7, 3, 11][:(tokens + 15) // 16]
    manager.track_source("x", [blocks])
    md = SimpleNamespace(query_start_loc=torch.tensor([0, query]),
                         seq_lens=torch.tensor([tokens]), block_table=torch.tensor([blocks]))
    schedule = SimpleNamespace(decode=decode, spec=False, pending_in=torch.tensor([2]),
                               requests=[SimpleNamespace(row=0, pending_row_in=2)])
    length = (tokens - 1) % 8 + 1
    prefix = max(length - query, 0)
    for indexer in indexers.values():
        state.pending_key[indexer.slot, 2].fill_(7)
        state.pending_z[indexer.slot, 2].fill_(9)
        keys = torch.full((query, 1, 4), 3, dtype=torch.bfloat16)
        manager.capture(indexer, md, schedule, keys, keys + 1)
        # The normal compression may release/reuse this row immediately.
        state.pending_key[indexer.slot, 2].zero_()
        snapshot = manager.pools[id(state)].tensor[indexer.slot, manager.pools[id(state)].get((0, blocks[0]))]
        assert (snapshot[0, :prefix] == 7).all()
        assert (snapshot[1, :prefix] == 9).all()
        assert (snapshot[0, prefix:length] == 3).all()
        assert (snapshot[1, prefix:length] == 4).all()


def test_nonleader_producer_does_not_race_replicated_auxiliary_writes(aux):
    manager, _, _, worker = make_manager(aux, True, rank=1)
    worker.transfer_topo.tp_ratio = lambda other: 2
    assert manager.transfer_parameters("d", SimpleNamespace(remote_tp_size=1, dsa_aux={}), [[1]], [[2]]) == ([], [], [])


def test_snapshot_publication_excludes_partial_writes_and_late_capture(aux, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    manager, state, indexers, _ = make_manager(aux, True)
    manager.track_source("x", [[7]])
    manager.track_source("y", [[8]])
    indexer = next(iter(indexers.values()))
    md = SimpleNamespace(query_start_loc=torch.tensor([0, 3]), seq_lens=torch.tensor([3]),
                         block_table=torch.tensor([[7]]))
    schedule = SimpleNamespace(decode=False, spec=False,
                               requests=[SimpleNamespace(row=0, pending_row_in=-1)])
    k = torch.full((3, 1, 4), 3, dtype=torch.bfloat16)
    z = k + 1
    writing, resume = threading.Event(), threading.Event()
    copy = torch.Tensor.copy_

    def pause_before_z(dest, src, *args, **kwargs):
        if src.data_ptr() == z.data_ptr():
            writing.set()
            assert resume.wait(5)
        return copy(dest, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", pause_before_z)
    with ThreadPoolExecutor(1) as executor:
        capture = executor.submit(manager.capture, indexer, md, schedule, k, z)
        try:
            assert writing.wait(5)
            # This is the lock used by pin_source, release and rebind. Test
            # from another thread while K is written but Z is still zero.
            acquired = manager._lock.acquire(blocking=False)
            if acquired:
                manager._lock.release()
            assert not acquired
        finally:
            resume.set()
        capture.result()

    manager.prepare_send(["x"])
    # No reader is pinned yet, but a later write would miss the send fence.
    with pytest.raises(RuntimeError, match="overwrite"):
        manager.capture(indexer, md, schedule, z, k)
    source = manager.pin_source("x")
    try:
        pool = manager.pools[id(state)]
        row = pool.tensor[indexer.slot, pool.get((0, 7))]
        assert torch.equal(row[0, :3], k[:, 0])
        assert torch.equal(row[1, :3], z[:, 0])
    finally:
        manager.unpin_source(source)
    # The next generation of the same allocation remains writable.
    manager.release("x")
    manager.track_source("y", [[7]])
    manager.capture(indexer, md, schedule, z, k)


def test_snapshot_pool_never_evicts_an_unacknowledged_transfer(aux):
    pool = aux._SnapshotPool(make_state(), 1, torch.device("cpu"))
    row = pool.acquire(7)
    assert pool.acquire(7) == row
    with pytest.raises(RuntimeError, match="pool is full"):
        pool.acquire(8)
    pool.release(7)
    assert pool.acquire(8) == row


def test_missing_peer_auxiliary_state_fails_instead_of_decoding_with_empty_summaries(aux):
    manager, _, _, _ = make_manager(aux, True)
    with pytest.raises(ValueError, match="did not provide compatible"):
        manager.transfer_parameters("d", SimpleNamespace(remote_tp_size=4, dsa_aux={}), [[1]], [[2]])


@pytest.mark.parametrize("field,value", [(0, 1), (2, 999), (3, 0), (4, 0), (6, 1), (7, 2)])
def test_incompatible_auxiliary_descriptors_fail_before_any_memory_copy(aux, field, value):
    producer, _, _, _ = make_manager(aux, True)
    consumer, _, _, _ = make_manager(aux, False)
    pull = SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5, dsa_aux={})
    consumer.prepare_pull(pull)
    name = next(iter(pull.dsa_aux))
    descriptor = list(pull.dsa_aux[name])
    descriptor[field] = value
    pull.dsa_aux[name] = tuple(descriptor)
    peer = SimpleNamespace(remote_tp_size=4, dsa_aux={"d": pull.dsa_aux})
    with pytest.raises(ValueError, match="geometry|descriptor"):
        producer.transfer_parameters("d", peer, [[1]], [[2]])


@pytest.mark.parametrize("source,destination", [(100, 2), (1, 100)])
def test_auxiliary_block_bounds_are_checked(aux, source, destination):
    producer, _, _, _ = make_manager(aux, True)
    consumer, _, _, _ = make_manager(aux, False)
    pull = SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5, dsa_aux={})
    consumer.prepare_pull(pull)
    peer = SimpleNamespace(remote_tp_size=4, dsa_aux={"d": pull.dsa_aux})
    with pytest.raises(ValueError, match="exceeds its registered pool"):
        producer.transfer_parameters("d", peer, [[source]], [[destination]])


def test_auxiliary_restore_requires_prompt_length(aux):
    consumer, _, _, _ = make_manager(aux, False)
    with pytest.raises(ValueError, match="prompt token count"):
        consumer.prepare_pull(SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=0))


def test_ordinary_non_pd_prefill_does_not_consume_a_snapshot_row(aux):
    manager, state, indexers, _ = make_manager(aux, True)
    manager.capture(next(iter(indexers.values())), None, None, torch.zeros((1, 1, 4)), torch.zeros((1, 1, 4)))
    assert manager.pools[id(state)]._rows == {}


def test_imported_tail_is_not_erased_by_deferred_cleanup_of_reused_block(aux):
    manager, state, _, _ = make_manager(aux, False)
    slot = 2 * 2
    state._schedule = SimpleNamespace(completed_slots=[slot, slot + 1])
    manager.prepare_pull(SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5, dsa_aux={}))
    assert state._schedule.completed_slots == [slot + 1]
    assert slot in state.pending._row_of_slot


@pytest.mark.parametrize("action", ["resume", "cancel", "release_while_sending", "same_step"])
def test_preempted_prefill_cannot_recycle_new_owners_sending_tail(aux, action):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector as mc,
    )

    producer, state, indexers, pworker = make_manager(aux, True)
    consumer, dstate, _, dworker = make_manager(aux, False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="step5")),
        cache_config=SimpleNamespace(block_size=16),
        kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector", kv_role="kv_producer"),
        scheduler_config=SimpleNamespace(max_num_seqs=4, disable_hybrid_kv_cache_manager=True),
    )
    cache = SimpleNamespace(kv_cache_groups=[], has_mamba_layers=False)
    scheduler = mc.MooncakeConnectorScheduler(config, "p", cache)
    connector_type, _ = connector_lifecycle_methods()
    connector = connector_type()
    pworker._step5_aux = producer
    connector.connector_worker = pworker

    def bind(preempted=None, scheduled=None):
        meta = scheduler.build_connector_meta(SimpleNamespace(
            finished_req_ids=set(), preempted_req_ids=preempted,
            num_scheduled_tokens=scheduled or {},
        ))
        connector.bind_connector_metadata(SimpleNamespace(**vars(meta)))
        return meta

    def capture(name, block, value, preempted=None):
        req = SimpleNamespace(
            request_id=f"p-{name}", num_prompt_tokens=5,
            kv_transfer_params=dict(transfer_id=name, do_remote_decode=True),
        )
        blocks = SimpleNamespace(get_unhashed_block_ids_all_groups=lambda: ([block],))
        scheduler.update_state_after_alloc(req, blocks, 0)
        bind(preempted, {req.request_id: 5})
        state.step_cache.clear()
        md = SimpleNamespace(query_start_loc=torch.tensor([0, 5]),
                             seq_lens=torch.tensor([5]), block_table=torch.tensor([[block]]))
        plan = SimpleNamespace(decode=False, spec=False,
                               requests=[SimpleNamespace(row=0, pending_row_in=-1)])
        for indexer in indexers.values():
            values = torch.full((5, 1, 4), value + indexer.slot, dtype=state.dtype)
            producer.capture(indexer, md, plan, values, values + 1)
        return req

    old = capture("a", 7, 11)
    first_generation = producer._sources["a"]
    if action == "same_step":
        old = capture("a", 7, 12, {old.request_id})
        assert scheduler._snapshots[old.request_id] == "a"
        assert producer._sources["a"] is not first_generation
        producer.release("a", first_generation)
        assert producer.pools[id(state)].get((0, 7)) >= 0
    current = capture("b", 7, 22, {old.request_id})
    assert old.request_id not in scheduler._snapshots
    assert "a" not in producer._sources
    generation = producer._sources["b"]
    current.status = mc.RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler.request_finished(current, ([7],)) == (True, None)
    pworker.start_load_kv = lambda metadata: None
    bind()
    assert producer._sources["b"] is generation
    pull = SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5)
    consumer.prepare_pull(pull)
    peer = SimpleNamespace(remote_tp_size=4, remote_tp_rank=0, remote_hostname="d",
                           remote_port=1234, dsa_aux={"d": pull.dsa_aux},
                           req_blocks={"d": ("b", [[2]])})
    worker = object.__new__(mc.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker._step5_aux = producer
    worker._physical_blocks_per_logical_kv_block = 1
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())])
    worker._sender_executor = None
    entry = mc.SendBlockMeta("p-b", "b", [[7]], asyncio.Event())
    worker.reqs_need_send = {"b": entry}
    worker._retired_transfers = mc._RetiredTransfers()
    worker.finished_sending_reqs = set()
    started, resume = threading.Event(), threading.Event()

    def delayed_write(session, sources, targets, sizes):
        started.set()
        assert resume.wait(5)
        copy_registered(pworker, dworker, (sources, targets, sizes))
        return 0

    worker._send_blocks = delayed_write

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        task = asyncio.create_task(worker._send_ready_batch(
            [("d", entry)], peer, [], [], [0], mc.MooncakeXferResponseStatus.FINISH,
        ))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            if action in ("resume", "same_step"):
                capture("a", 8, 44)
            elif action == "cancel":
                old.status = mc.RequestStatus.FINISHED_ABORTED
                scheduler.request_finished(old, ())
                bind()
            else:
                producer.release("b")
            capture("c", 9, 33)
        finally:
            resume.set()
            response = await task
        assert response.ok_reqs == ["d"]
        row = dstate.pending._row_of_slot[4]
        for layer in range(2):
            for tensor, value in ((dstate.pending_key, 22), (dstate.pending_z, 23)):
                tail = tensor[layer, row]
                expected = torch.zeros_like(tail)
                expected[:5].fill_(value + layer)
                assert torch.equal(tail.view(torch.uint8), expected.view(torch.uint8))
        assert (0, 7) not in producer.pools[id(state)]._rows

    asyncio.run(run())


def test_reused_sliding_window_block_does_not_retire_an_indexer_snapshot(aux):
    manager, state, _, _ = make_manager(aux, True)
    pool = manager.pools[id(state)]
    manager.track_source("a", [[7], [10]])
    row = pool.acquire((0, 7))
    generation = manager.pin_source("a")
    try:
        # Only group zero has indexers. The SWA group can recycle block 10.
        manager.track_source("b", [[8], [10]])
        other = pool.acquire((0, 8))
        assert row != other
        assert manager._sources["a"] is generation
        manager.release("a")
        assert pool.get((0, 7)) == row
        assert pool.get((0, 8)) == other
    finally:
        manager.unpin_source(generation)
    assert (0, 7) not in pool._rows
    assert pool.get((0, 8)) == other


def test_retired_generation_cannot_read_or_release_a_reused_snapshot(aux):
    manager, state, _, _ = make_manager(aux, True)
    pool = manager.pools[id(state)]
    manager.track_source("a", [[7]])
    pool.acquire((0, 7))
    first = manager.pin_source("a")
    second = manager.pin_source("a")
    manager.release("a")
    manager.unpin_source(first)
    with pytest.raises(RuntimeError, match="during transfer"):
        manager.track_source("b", [[7]])
    manager.unpin_source(second)
    manager.track_source("a", [[7]])
    new_row = pool.acquire((0, 7))
    manager.release("a", first)
    assert pool.get((0, 7)) == new_row
    consumer, _, _, _ = make_manager(aux, False)
    pull = SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5)
    consumer.prepare_pull(pull)
    peer = SimpleNamespace(remote_tp_size=4, dsa_aux={"d": pull.dsa_aux})
    with pytest.raises(RuntimeError, match="does not belong"):
        manager.transfer_parameters("d", peer, [[7]], [[2]], generation=first)


def test_snapshot_keys_preserve_kv_group_identity(aux):
    pool = aux._SnapshotPool(make_state(), 2, torch.device("cpu"))
    first = pool.acquire((0, 7))
    second = pool.acquire((1, 7))
    assert first != second
    pool.release((0, 7))
    assert pool.get((1, 7)) == second


@pytest.mark.parametrize("total,cut", [(8, 6), (9, 7), (27, 25),
                                       (31, 15), (33, 17), (35, 19)])
def test_interleaved_dbo_microbatches_keep_the_final_raw_region(aux, total, cut):
    manager, state, indexers, _ = make_manager(aux, True)
    blocks = [7, 3, 11][:(total + 15) // 16]
    manager.track_source("x", [blocks])
    metadata = [
        SimpleNamespace(query_start_loc=torch.tensor([0, cut]),
                        seq_lens=torch.tensor([cut]),
                        block_table=torch.tensor([blocks[:(cut + 15) // 16]])),
        SimpleNamespace(query_start_loc=torch.tensor([0, total - cut]),
                        seq_lens=torch.tensor([total]), block_table=torch.tensor([blocks])),
    ]
    schedules = [
        SimpleNamespace(decode=False, spec=False,
                        requests=[SimpleNamespace(row=0, pending_row_in=-1)]),
        SimpleNamespace(decode=False, spec=False,
                        requests=[SimpleNamespace(row=0, pending_row_in=2)]),
    ]
    caches = [{}, {}]
    expected = []
    # HCU DBO alternates microbatches at each layer, restoring each one's
    # step_cache; their attention compute is ordered on one compute stream.
    for indexer in indexers.values():
        values = (torch.arange(total * 4).reshape(total, 1, 4)
                  + indexer.slot * 100).to(torch.bfloat16)
        for uid, (start, end) in enumerate(((0, cut), (cut, total))):
            state.step_cache = caches[uid]
            manager.capture(indexer, metadata[uid], schedules[uid],
                            values[start:end], values[start:end] + 1)
            if uid == 0 and cut % 8:
                # The normal first microbatch compression leaves this prefix
                # for the straddling request in the second microbatch.
                tail = values[cut - cut % 8:cut, 0]
                state.pending_key[indexer.slot, 2, :cut % 8].copy_(tail)
                state.pending_z[indexer.slot, 2, :cut % 8].copy_(tail + 1)
        expected.append(values[-((total - 1) % 8 + 1):, 0])
    row = manager.pools[id(state)].get((0, 7))
    snapshot = manager.pools[id(state)].tensor[:, row]
    for layer, values in enumerate(expected):
        assert torch.equal(snapshot[layer, 0, :len(values)], values)
        assert torch.equal(snapshot[layer, 1, :len(values)], values + 1)
    assert len(manager.pools[id(state)]._rows) == 1


@pytest.mark.parametrize("producer,enabled,owned,eager,threshold,graph,allowed", [
    (True, True, True, True, 4096, None, True),
    (True, True, False, True, 4096, None, False),
    (False, True, True, True, 4096, None, False),
    (True, True, True, False, 4096, None, False),
    (True, True, True, False, 4096, "NONE", True),
    (True, False, False, False, 0, "NONE", True),
    (True, True, False, False, 4096, "NONE", False),
    (True, True, True, False, 4096, "FULL_AND_PIECEWISE", False),
    (True, False, False, True, 0, None, True),
    (True, False, False, True, 4096, None, False),
])
def test_dbo_requires_owned_uncaptured_producer_runtime(
    aux, monkeypatch, producer, enabled, owned, eager, threshold, graph, allowed,
):
    module = ModuleType("vllm_hcu.model_executor.layers.step4_dsa")
    module._INDEXERS = {"layer": object()}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("HCU_DBO_MIN_TOKENS", str(threshold))
    sentinel = object()
    monkeypatch.setattr(aux, "Step5AuxManager", lambda *args: sentinel)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type="step5"),
                            enforce_eager=eager)
    parallel = SimpleNamespace(enable_dbo=enabled, _hcu_step5_dbo=owned)
    worker = SimpleNamespace(
        model_config=model, is_kv_producer=producer, is_kv_consumer=not producer,
        vllm_config=SimpleNamespace(
            model_config=model, parallel_config=parallel,
            compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name=graph)),
            kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector",
                kv_role="kv_producer" if producer else "kv_consumer"),
            cache_config=SimpleNamespace(enable_prefix_caching=False)),
    )
    if allowed:
        assert aux.create_step5_aux_manager(worker, {"layer": object()}) is sentinel
        # Core can enable ubatching with --ubatch-size independently of DBO.
        parallel.use_ubatching = True
        if enabled and owned:
            assert aux.create_step5_aux_manager(worker, {"layer": object()}) is sentinel
        else:
            with pytest.raises(NotImplementedError, match="DBO"):
                aux.create_step5_aux_manager(worker, {"layer": object()})
    else:
        with pytest.raises(NotImplementedError, match="DBO|eager"):
            aux.create_step5_aux_manager(worker, {"layer": object()})


@pytest.mark.parametrize("model_type,transfer", [
    ("llama", True), ("deepseek_v3", True), ("step3p5", True), ("step5", False),
])
def test_other_models_and_ifb_never_import_indexers(aux, monkeypatch, model_type, transfer):
    monkeypatch.setitem(sys.modules, "vllm_hcu.model_executor.layers.step4_dsa", None)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
    config = SimpleNamespace(model_config=model,
        kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector",
            kv_role="kv_producer") if transfer else None)
    assert aux.create_step5_aux_manager(SimpleNamespace(vllm_config=config), {}) is None


@pytest.mark.parametrize('heads,padding,split,allowed', [
    (1, 0, False, True), (1, 32, False, False),
    (4, 0, False, False), (1, 0, True, True),
])
def test_compiled_consumer_requires_affine_sparse_kv(aux, monkeypatch, heads, padding, split, allowed):
    module = ModuleType('vllm_hcu.model_executor.layers.step4_dsa')
    module._INDEXERS = {'layer': object()}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv('HCU_DBO_MIN_TOKENS', '0')
    sentinel = object()
    monkeypatch.setattr(aux, 'Step5AuxManager', lambda *args: sentinel)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type='step5'), enforce_eager=False)
    config = SimpleNamespace(model_config=model, parallel_config=SimpleNamespace(enable_dbo=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        kv_transfer_config=SimpleNamespace(kv_connector='MooncakeConnector', kv_role='kv_consumer'))
    worker = SimpleNamespace(vllm_config=config, is_kv_producer=False, is_kv_consumer=True)
    if split:
        cache = torch.empty((2, 3, 16, heads, 4), dtype=torch.uint8)
    else:
        stride = heads * 16 * 8 + padding
        cache = torch.as_strided(torch.empty(3 * stride, dtype=torch.uint8),
            (3, heads, 16, 8), (stride, 16 * 8, 8, 1))
    if allowed:
        assert aux.create_step5_aux_manager(worker, {'layer': cache}) is sentinel
        config.cache_config.enable_prefix_caching = True
        with pytest.raises(NotImplementedError, match='prefix'):
            aux.create_step5_aux_manager(worker, {'layer': cache})
    else:
        with pytest.raises(NotImplementedError, match='affine'):
            aux.create_step5_aux_manager(worker, {'layer': cache})


@pytest.mark.parametrize('field', ['summary', 'pending_key', 'pending_z'])
def test_rebound_auxiliary_allocations_reject_transfer_but_keep_cleanup_usable(aux, field):
    manager, state, _, _ = make_manager(aux, False)
    original = getattr(state, field)
    setattr(state, field, original.clone())
    with pytest.raises(RuntimeError, match='re-register'):
        manager.prepare_pull(SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5))
    cleanup = SimpleNamespace(d_req_id="d", local_block_ids=[], num_prompt_tokens=0, dsa_aux={'old': ()})
    manager.prepare_pull(cleanup)
    assert cleanup.dsa_aux == {}
    assert any(original is t for _, tensors, _ in manager._allocations.values() for t in tensors)


def test_inplace_storage_rebinding_is_rejected(aux):
    manager, state, _, _ = make_manager(aux, False)
    registered_pointer = state.pending_key.data_ptr()
    state.pending_key.set_(torch.zeros_like(state.pending_key))
    with pytest.raises(RuntimeError, match='re-register'):
        manager.prepare_pull(SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=5))
    assert any(s.data_ptr() == registered_pointer for s in manager._registered_storages)


def real_pending(capacity):
    path = Path(__file__).resolve().parents[2] / 'vllm_hcu/model_executor/layers/step4_dsa.py'
    node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                if isinstance(n, ast.ClassDef) and n.name == 'Step4PendingTable')
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    scope={};exec(compile(ast.fix_missing_locations(module),str(path),'exec'),scope)
    return scope['Step4PendingTable'](capacity)


@pytest.mark.parametrize('eager', [False, True])
def test_cancelled_import_stays_reserved_until_dma_finishes(aux,eager):
    manager,state,_,_=make_manager(aux,False,eager=eager)
    state.pending=real_pending(2)
    manager.prepare_pull(SimpleNamespace(d_req_id='request',local_block_ids=[[2]],num_prompt_tokens=5))
    owner=manager._imports['request'].owner;slot=4
    for i in range(8):
        state.pending.begin_step();state.pending.acquire(10+i)
        state.pending.retire(slot);state.pending.release(slot)
        assert state.pending.is_reserved(slot,owner)
    manager.finish_pulls(set(),{'request'})
    assert state.pending.is_reserved(slot,owner)
    assert not manager.take_released_imports()
    manager.finish_pulls({'request'},set())
    assert slot not in state.pending._row_of_slot and not manager._imports
    assert manager.take_released_imports() == {"request"}
    assert not manager.take_released_imports()


@pytest.mark.parametrize('eager', [False, True])
def test_ready_import_waits_for_consumption_and_stale_cleanup_cannot_release_reuse(aux,eager):
    manager,state,_,_=make_manager(aux,False,eager=eager)
    state.pending=real_pending(2)
    manager.prepare_pull(SimpleNamespace(d_req_id='request',local_block_ids=[[2]],num_prompt_tokens=5))
    old=manager._imports['request'].owner;slot=4
    manager.finish_pulls({'request'},set())
    assert state.pending.is_reserved(slot,old)
    assert not manager.take_released_imports()
    for i in range(4):state.pending.begin_step();state.pending.acquire(20+i)
    state.pending.get(slot)
    manager.finish_pulls(set(),set())
    assert not manager._imports
    assert manager.take_released_imports() == {"request"}
    new=object();state.pending.reserve(slot,new)
    state.pending.release_reservation(slot,old)
    assert state.pending.is_reserved(slot,new)
    with pytest.raises(RuntimeError,match='another import'):
        state.pending.reserve(slot,object())


@pytest.mark.parametrize('eager', [False, True])
def test_cancelled_ready_tail_releases_before_same_block_reuse(aux, eager):
    connector_type, _ = connector_lifecycle_methods()
    manager, state, _, worker = make_manager(aux, False, eager=eager)
    worker._step5_aux = manager
    connector = connector_type()
    connector.connector_worker = worker

    def reserve(req_id):
        manager.prepare_pull(SimpleNamespace(
            d_req_id=req_id, local_block_ids=[[2]], num_prompt_tokens=5,
        ))

    reserve("old")
    manager.finish_pulls({"old"}, set())
    connector.bind_connector_metadata(SimpleNamespace(dsa_finished={"old"}))
    reserve("new")
    manager.finish_pulls(set(), {"old"})
    assert manager.take_released_imports() == {"old"}
    assert state.pending.is_reserved(4, manager._imports["new"].owner)


@pytest.mark.parametrize('eager', [False, True])
def test_slow_import_cannot_overwrite_another_requests_tail(aux,eager):
    manager,state,_,_=make_manager(aux,False,eager=eager)
    state.pending=real_pending(2)
    pull=SimpleNamespace(d_req_id='slow',local_block_ids=[[2]],num_prompt_tokens=5)
    manager.prepare_pull(pull)
    slot=4
    import_row=state.pending._row_of_slot[slot]
    state.pending.begin_step()
    state.pending.acquire(10)
    state.pending.begin_step()
    other_row=state.pending.acquire(11)
    state.pending_key[:,other_row].fill_(3)
    # This is the address already advertised to P, even if decode advances.
    state.pending_key[:,import_row].fill_(37)
    assert bool((state.pending_key[:,other_row]==3).all())
    assert slot in state.pending._row_of_slot
    manager.finish_pulls({'slow'},set())
    assert state.pending.get(slot)==import_row
    assert bool((state.pending_key[:,import_row]==37).all())
    manager.finish_pulls(set(),set())
    assert not manager._imports


@pytest.mark.parametrize('eager', [False, True])
def test_all_consumers_fence_prior_compute_before_preparing_pulls(aux,monkeypatch,eager):
    manager,_,_,_=make_manager(aux,False,eager=eager)
    events=[]
    manager._validate_allocations=lambda:events.append('validate')
    manager._allocations={0:(None,(SimpleNamespace(is_cuda=True,device='cuda:0'),),())}
    manager.prepare_pull=lambda pull:events.append('prepare')
    fence=SimpleNamespace(record=lambda stream:events.append(('record',stream)))
    monkeypatch.setattr(torch.cuda,'is_current_stream_capturing',lambda:False)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda device:'compute-stream')
    monkeypatch.setattr(torch.cuda,'Event',lambda:fence)
    pull=SimpleNamespace(local_block_ids=[[2]])
    assert manager.prepare_pulls([pull]) is fence
    assert events==['validate',('record','compute-stream'),'prepare']


@pytest.mark.parametrize('eager', [False, True])
def test_import_reservations_and_fence_with_real_device_memory(aux,eager):
    if not torch.cuda.is_available():
        pytest.skip('GPU is required')
    _,state,indexers,worker=make_manager(aux,False,eager=eager)
    for name in ('summary','pending_key','pending_z'):
        setattr(state,name,getattr(state,name).to('cuda'))
    state.pending=real_pending(2)
    caches={name:torch.empty((13,1,16,8),dtype=torch.uint8,device='cuda')
            for name in indexers}
    manager=aux.Step5AuxManager(worker,indexers,caches)
    pull=SimpleNamespace(d_req_id='slow',local_block_ids=[[2]],num_prompt_tokens=5)
    compute,transfer=torch.cuda.Stream(),torch.cuda.Stream()
    with torch.cuda.stream(compute):
        state.pending_key.zero_()
        state.pending_z.zero_()
        readiness=manager.prepare_pulls([pull])
        assert readiness is not None
        import_row=state.pending._row_of_slot[4]
        state.pending.begin_step();state.pending.acquire(10)
        state.pending.begin_step();other_row=state.pending.acquire(11)
        state.pending_key[:,other_row].fill_(3)
    # An independent stream stands in for delayed external writes. It must
    # honor the same readiness event used by the Mooncake receiver.
    with torch.cuda.stream(transfer):
        transfer.wait_event(readiness)
        state.pending_key[:,import_row].fill_(37)
        state.pending_z[:,import_row].fill_(41)
    transfer.synchronize();compute.synchronize()
    assert bool((state.pending_key[:,other_row]==3).all())
    manager.finish_pulls({'slow'},set())
    assert state.pending.get(4)==import_row
    assert bool((state.pending_key[:,import_row]==37).all())
    assert bool((state.pending_z[:,import_row]==41).all())
    manager.finish_pulls(set(),set())
    assert not manager._imports


def test_all_reserved_rows_fail_instead_of_overwriting_live_dma():
    pending=real_pending(1);owner=object();pending.reserve(7,owner)
    pending.begin_step()
    with pytest.raises(RuntimeError,match='in use'):
        pending.acquire(8)
    assert pending.is_reserved(7,owner)
    pending.release_reservation(7,owner)
    assert pending.acquire(8)==0


@pytest.mark.parametrize('eager', [False, True])
@pytest.mark.parametrize('block',[-1,13])
def test_invalid_import_destination_does_not_reserve_a_pending_row(aux,block,eager):
    manager,state,_,_=make_manager(aux,False,eager=eager)
    state.pending=real_pending(2)
    with pytest.raises(ValueError,match='registered pool'):
        manager.prepare_pull(SimpleNamespace(d_req_id='request',local_block_ids=[[block]],num_prompt_tokens=5))
    assert state.pending._reservations=={}


@pytest.mark.parametrize('source,destination', [([3, 4, 5], [7, 8, 9]),
                                             ([5, 4, 3], [9, 8, 7])])
def test_coalesced_summary_transfer_keeps_tail_and_neighbor_bytes(aux, source, destination):
    producer, pstate, _, pworker = make_manager(aux, True)
    consumer, dstate, _, dworker = make_manager(aux, False)
    producer.track_source('x', [source])
    pool = producer.pools[id(pstate)]
    slot = pool.acquire((0, source[0]))
    pool.tensor[:, slot].fill_(17)
    pstate.summary.copy_((torch.arange(pstate.summary.numel()).reshape(pstate.summary.shape) % 31).to(pstate.summary.dtype))
    dstate.summary.view(torch.uint8).fill_(211)
    pull = SimpleNamespace(d_req_id="d", local_block_ids=[destination], num_prompt_tokens=47)
    consumer.prepare_pull(pull)
    plan = producer.transfer_parameters('d', SimpleNamespace(remote_tp_size=4, dsa_aux={'d': pull.dsa_aux}), [source], [destination])
    assert len(plan[0]) == 6  # One summary run and two tail tensors per layer.
    assert plan[2][0] == 3 * 2 * 4
    copy_registered(pworker, dworker, plan)
    for layer in range(2):
        for src, dst in zip(source, destination):
            assert torch.equal(pstate.summary[layer, src*2:(src+1)*2].view(torch.uint8),
                               dstate.summary[layer, dst*2:(dst+1)*2].view(torch.uint8))
        for block in set(range(13)) - set(destination):
            assert bool((dstate.summary[layer, block*2:(block+1)*2].view(torch.uint8) == 211).all())
        row = dstate.pending._row_of_slot[destination[-1]*2 + 1]
        assert bool((dstate.pending_key[layer, row] == 17).all())
        assert bool((dstate.pending_z[layer, row] == 17).all())


def test_receiver_waits_for_prior_compute_before_submitting_rdma():
    _,worker_type=connector_lifecycle_methods()
    events=[]
    event=SimpleNamespace(synchronize=lambda:events.append('compute-complete'))
    worker=SimpleNamespace(_remote_agents={('producer','bootstrap'):object()},
        receive_kv=lambda *args:events.append('receive'))
    pull = SimpleNamespace(remote_bootstrap_addr="bootstrap", local_block_ids=[[1]])
    asyncio.run(worker_type._start_load_kv(worker,{'producer':{'d':pull}},event))
    assert events==['compute-complete','receive']


def test_connector_reports_transfer_and_request_completion_to_import_leases(monkeypatch):
    connector_type,worker_type=connector_lifecycle_methods()
    calls=[]
    async def received():return {'received'}
    monkeypatch.setattr(asyncio,'run_coroutine_threadsafe',
        lambda coro,loop:SimpleNamespace(result=lambda:asyncio.run(coro)))
    worker=SimpleNamespace(is_kv_producer=False,is_kv_consumer=True,tp_rank=0,receiver_loop=object(),
        fetch_finished_recving_reqs=received,
        _step5_aux=SimpleNamespace(finish_pulls=lambda *args:calls.append(args)))
    worker.get_finished=worker_type.get_finished.__get__(worker)
    connector=object.__new__(connector_type);connector.connector_worker=worker
    assert connector.get_finished({'cancelled'})==(None,{'received'})
    assert calls==[({'received'},{'cancelled'})]


@pytest.mark.parametrize("source_groups,target_groups", [([], [[2]]), ([[1]], [])])
def test_missing_kv_group_is_reported_before_pointer_lookup(aux, source_groups, target_groups):
    producer, _, _, _ = make_manager(aux, True)
    consumer, _, _, _ = make_manager(aux, False)
    pull = SimpleNamespace(d_req_id="d", local_block_ids=[[2]], num_prompt_tokens=8, dsa_aux={})
    consumer.prepare_pull(pull)
    peer = SimpleNamespace(remote_tp_size=4, dsa_aux={"d": pull.dsa_aux})
    with pytest.raises(ValueError, match="group mapping"):
        producer.transfer_parameters("d", peer, source_groups, target_groups)
