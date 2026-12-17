# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU unit tests for Mooncake PD stability fixes and Qwen4Exp QSA BLHNC layout."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future as CFuture
from dataclasses import dataclass
import importlib.util
import logging
from pathlib import Path
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from hcu_vllm_das import mooncake_pd
from hcu_vllm_das import mooncake_pd_activation as activation

REPO_ROOT = Path(__file__).resolve().parents[2]
PROXY_PATH = (
    REPO_ROOT
    / "examples"
    / "disaggregated_serving_mooncake"
    / "mooncake_connector_proxy_hcu.py"
)


def _load_proxy_module():
    assert PROXY_PATH.is_file(), f"Missing HCU Mooncake proxy: {PROXY_PATH}"
    spec = importlib.util.spec_from_file_location("mooncake_connector_proxy_hcu", PROXY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_mooncake_module():
    @dataclass
    class FakeSendBlockMeta:
        p_req_id: str
        transfer_id: str
        local_block_ids: list
        ready: asyncio.Event
        expire_time: float = float("inf")

    @dataclass
    class FakePullReqMeta:
        d_req_id: str
        transfer_id: str
        local_block_ids: list
        pull_tasks_count: int = 1
        failed: bool = False

    class FakeConnector:
        def __init__(self, worker=None):
            self.connector_worker = worker

        @classmethod
        def get_required_kvcache_layout(cls, vllm_config):
            if vllm_config.model_config is None or vllm_config.model_config.use_mla:
                return None
            return "LBHNC"

        def get_finished(self, finished_req_ids: set[str]):
            return self.connector_worker.get_finished()

        def get_transfer_results(self, finished_req_ids: set[str]):
            return self.connector_worker.get_transfer_results()

    class FakeWorker:
        def __init__(self, *, is_kv_producer=False, is_kv_consumer=False):
            self.tp_rank = 0
            self.is_kv_producer = is_kv_producer
            self.is_kv_consumer = is_kv_consumer
            self.reqs_need_send = {}
            self.finished_sending_reqs = set()
            self.finished_recving_reqs = set()
            self.live_failed_calls = []
            self.receiver_loop = None
            self.sender_loop = None

        async def fetch_finished_recving_reqs(self):
            res = set(self.finished_recving_reqs)
            self.finished_recving_reqs.clear()
            return res

        async def fetch_finished_sending_reqs(self):
            res = set(self.finished_sending_reqs)
            self.finished_sending_reqs.clear()
            return res

        def get_finished(self):
            return None, None

        def get_transfer_results(self):
            return self.get_finished()

        def start_load_kv(self, metadata):
            return None

        async def _start_load_kv(self, reqs_to_recv):
            return None

        async def record_send_reqs(self, metadata):
            return None

        def _handle_failed_recv(self, pull_metas, req_ids, reason):
            self.live_failed_calls.append((list(req_ids), reason))
            for req_id in req_ids:
                pull_metas.pop(req_id, None)

        def _complete_pull_task(self, pull_meta):
            if pull_meta.pull_tasks_count > 0:
                pull_meta.pull_tasks_count -= 1
            if pull_meta.pull_tasks_count == 0 and any(pull_meta.local_block_ids):
                self.finished_recving_reqs.add(pull_meta.d_req_id)

    mod = ModuleType(mooncake_pd.TARGET_MODULE)
    mod.MooncakeConnector = FakeConnector
    mod.MooncakeConnectorWorker = FakeWorker
    mod.SendBlockMeta = FakeSendBlockMeta
    mod.PullReqMeta = FakePullReqMeta
    return mod


def test_qwen4_exp_qsa_layout_selects_blhnc(monkeypatch):
    mod = _make_fake_mooncake_module()
    assert mooncake_pd.apply_to_module(mod) is True
    assert mooncake_pd.apply_to_module(mod) is False

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_DISABLE_QSA", raising=False)

    qsa_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=False, hf_text_config=SimpleNamespace(indexer_n_heads=8)
        )
    )
    assert mod.MooncakeConnector.get_required_kvcache_layout(qsa_cfg) == "BLHNC"

    # VLLM_HCU_DISABLE_QSA=1 builds dense layers -> falls back to LBHNC.
    monkeypatch.setenv("VLLM_HCU_DISABLE_QSA", "1")
    assert mod.MooncakeConnector.get_required_kvcache_layout(qsa_cfg) == "LBHNC"
    monkeypatch.delenv("VLLM_HCU_DISABLE_QSA")

    # Non-QSA non-MLA stays LBHNC; MLA stays None; None model_config stays None.
    dense_cfg = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False, hf_text_config=SimpleNamespace())
    )
    mla_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=True, hf_text_config=SimpleNamespace(indexer_n_heads=8)
        )
    )
    assert mod.MooncakeConnector.get_required_kvcache_layout(dense_cfg) == "LBHNC"
    assert mod.MooncakeConnector.get_required_kvcache_layout(mla_cfg) is None
    assert (
        mod.MooncakeConnector.get_required_kvcache_layout(
            SimpleNamespace(model_config=None)
        )
        is None
    )


def test_watch_bg_coroutine_logs_failure(caplog):
    fut: CFuture = CFuture()
    mooncake_pd._watch_bg_coroutine(fut, "record_send_reqs")
    with caplog.at_level(logging.ERROR, logger=mooncake_pd.logger.name):
        fut.set_exception(RuntimeError("boom-bg"))
    assert "record_send_reqs" in caplog.text
    assert "boom-bg" in caplog.text


@pytest.mark.parametrize("name", ["recv", "send"])
def test_completed_poll_timeout_is_not_a_pending_poll(name):
    worker = SimpleNamespace()
    mooncake_pd._ensure_worker_state(worker)
    failed = CFuture()
    failed.set_exception(TimeoutError("transport timeout"))
    worker._hcu_pending_polls[name] = failed
    worker._hcu_poll_started_at[name] = 1.0
    worker._hcu_poll_stall_logged_at[name] = 2.0
    with pytest.raises(TimeoutError, match="transport timeout"):
        mooncake_pd._collect_poll(worker, name)
    assert not worker._hcu_pending_polls
    assert not worker._hcu_poll_started_at
    assert not worker._hcu_poll_stall_logged_at
    retry = CFuture()
    retry.set_result({"next"})
    worker._hcu_pending_polls[name] = retry
    assert mooncake_pd._collect_poll(worker, name) == {"next"}


def test_nonblocking_get_finished_reuses_pending_future_across_steps(monkeypatch):
    mod = _make_fake_mooncake_module()
    mooncake_pd.apply_to_module(mod)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        worker = mod.MooncakeConnectorWorker(is_kv_producer=False, is_kv_consumer=True)
        worker.receiver_loop = loop
        gate = threading.Event()
        calls = 0

        async def slow_fetch():
            nonlocal calls
            calls += 1
            while not gate.is_set():
                await asyncio.sleep(0.01)
            return {"req-1"}

        worker.fetch_finished_recving_reqs = slow_fetch
        # Step 1: times out, returns None without blocking forever or dropping poll.
        assert worker.get_finished() == (None, None)
        assert "recv" in worker._hcu_pending_polls
        # Step 2: reuses the SAME pending Future (does not submit a second coroutine).
        assert worker.get_finished() == (None, None)
        assert calls == 1
        # Release gate; Step 3 collects the completion and clears pending slot.
        gate.set()
        deadline = time.monotonic() + 2.0
        collected = (None, None)
        while time.monotonic() < deadline:
            collected = worker.get_finished()
            if collected[1]:
                break
            time.sleep(0.01)
        assert collected == (None, {"req-1"})
        assert "recv" not in worker._hcu_pending_polls
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_record_send_reqs_handles_missing_transfer_id_without_crashing(
    monkeypatch, caplog
):
    mod = _make_fake_mooncake_module()
    mooncake_pd.apply_to_module(mod)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)

    worker = mod.MooncakeConnectorWorker(is_kv_producer=True, is_kv_consumer=False)
    meta = SimpleNamespace(
        reqs_to_send={
            "p-req-missing": ("tid-dropped", [[1, 2]]),
            "p-req-alloc": ("tid-new", []),
        },
        reqs_not_processed={"tid-never-existed"},
    )
    with caplog.at_level(logging.WARNING, logger=mooncake_pd.logger.name):
        asyncio.run(worker.record_send_reqs(meta))

    assert "p-req-missing" in worker.finished_sending_reqs
    assert "tid-dropped" in caplog.text
    assert "tid-new" in worker.reqs_need_send


def test_stale_vs_live_recv_errors_and_abandoned_map_cap(monkeypatch):
    mod = _make_fake_mooncake_module()
    mooncake_pd.apply_to_module(mod)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)

    worker = mod.MooncakeConnectorWorker(is_kv_producer=False, is_kv_consumer=True)
    worker.get_finished = lambda: (None, None)
    connector = mod.MooncakeConnector(worker)
    worker._ABANDONED_MAX = 6

    # Record finished reqs via connector.get_transfer_results forwarding.
    connector.get_transfer_results({"d-stale-blocks", "d-stale-empty"})

    pull_metas = {
        "d-stale-blocks": mod.PullReqMeta("d-stale-blocks", "t1", [[10, 11]], 1),
        "d-stale-empty": mod.PullReqMeta("d-stale-empty", "t2", [[]], 1),
        "d-live": mod.PullReqMeta("d-live", "t3", [[20]], 1),
    }
    worker._handle_failed_recv(
        pull_metas, ["d-stale-blocks", "d-stale-empty", "d-live"], "peer timeout"
    )

    # Stale request with blocks releases blocks via finished_recving_reqs.
    assert "d-stale-blocks" in worker.finished_recving_reqs
    # Stale notify-and-free (no blocks) must NOT be reported in finished_recving_reqs.
    assert "d-stale-empty" not in worker.finished_recving_reqs
    # Only live request reaches original _handle_failed_recv.
    assert worker.live_failed_calls == [(["d-live"], "peer timeout")]

    # Hard cap keeps abandoned map bounded.
    for i in range(20):
        worker.note_finished_requests({f"req-{i}"})
    assert len(worker._hcu_abandoned_pull_reqs) <= 6


def test_finished_requests_refresh_order_and_evict_oldest(monkeypatch):
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(mooncake_pd, "time", SimpleNamespace(monotonic=clock))
    worker = SimpleNamespace(_ABANDONED_MAX=3, _hcu_abandoned_retention_s=10.0)
    mooncake_pd.note_finished_requests(worker, ["a", "b", "c"])
    clock.return_value = 15.0
    mooncake_pd.note_finished_requests(worker, ["a", "d"])
    assert list(worker._hcu_abandoned_pull_reqs) == ["c", "a", "d"]
    clock.return_value = 21.0
    mooncake_pd.note_finished_requests(worker, ())
    assert list(worker._hcu_abandoned_pull_reqs) == ["a", "d"]


def test_empty_polls_bound_expiry_work_and_ignore_expired_backlog(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(mooncake_pd, "time", SimpleNamespace(monotonic=clock))
    mod = _make_fake_mooncake_module()
    mooncake_pd.apply_to_module(mod)
    worker = mod.MooncakeConnectorWorker(is_kv_consumer=True)
    worker._hcu_abandoned_retention_s = 10.0
    worker.get_finished = lambda: (None, None)
    connector = mod.MooncakeConnector(worker)
    worker.note_finished_requests([str(index) for index in range(2048)])
    abandoned = worker._hcu_abandoned_pull_reqs
    monkeypatch.setattr(
        abandoned, "items", Mock(side_effect=AssertionError("full scan"))
    )
    connector.get_transfer_results(set())
    assert len(abandoned) == 2048
    clock.return_value = 21.0
    connector.get_finished(set())
    assert len(abandoned) == 2048 - mooncake_pd._ABANDONED_PRUNE_BATCH
    assert "2047" in abandoned
    pending = {"2047": mod.PullReqMeta("2047", "transfer", [[1]])}
    worker._handle_failed_recv(pending, ["2047"], "live timeout")
    assert worker.live_failed_calls == [(["2047"], "live timeout")]


def test_proxy_guards_decode_stream_on_prefill_failure_and_retries_bootstrap():
    proxy = _load_proxy_module()

    # 1. _stream_guarded_by_prefill cancels decode stream when prefill fails.
    async def run_guard():
        async def failing_prefill():
            await asyncio.sleep(0.01)
            raise RuntimeError("prefill-500")

        async def slow_decode():
            yield b"data: chunk0\n\n"
            await asyncio.sleep(5.0)
            yield b"data: never\n\n"

        prefill_task = asyncio.create_task(failing_prefill())
        out = []
        with pytest.raises(RuntimeError, match="prefill-500"):
            async for chunk in proxy._stream_guarded_by_prefill(
                prefill_task, slow_decode(), "req-test"
            ):
                out.append(chunk)
        return out

    chunks = asyncio.run(run_guard())
    assert chunks == [b"data: chunk0\n\n"]

    # 2. get_prefiller_info retries empty /query map until valid engine_id arrives.
    async def run_bootstrap():
        attempts = {"query": 0}
        timeouts = []

        async def fake_get(url, timeout=None):
            timeouts.append((url, timeout))
            resp = Mock()
            resp.raise_for_status = Mock()
            if url == "/health":
                return resp
            attempts["query"] += 1
            if attempts["query"] == 1:
                resp.json = Mock(return_value={})
            elif attempts["query"] == 2:
                resp.json = Mock(return_value={"0": {"engine_id": "partial"}, "1": {}})
            elif attempts["query"] == 3:
                resp.json = Mock(return_value={"1": {"engine_id": "sparse"}})
            else:
                resp.json = Mock(return_value={"0": {"engine_id": "eng-0"}})
            return resp

        client = SimpleNamespace(get=fake_get)
        prefillers = [
            {
                "url": "http://127.0.0.1:8010",
                "bootstrap_addr": "http://127.0.0.1:18998",
                "client": client,
                "dp_engine_id": {},
                "dp_size": 0,
            }
        ]
        ready = asyncio.Event()
        orig_sleep = asyncio.sleep
        asyncio.sleep = AsyncMock()
        try:
            await proxy.get_prefiller_info(prefillers, ready)
        finally:
            asyncio.sleep = orig_sleep
        return prefillers, ready.is_set(), attempts["query"], timeouts

    prefillers, is_ready, query_attempts, timeouts = asyncio.run(run_bootstrap())
    assert is_ready is True
    assert query_attempts == 4
    assert timeouts and all(
        isinstance(t, (int, float)) and t > 0 for _, t in timeouts
    )
    assert prefillers[0]["dp_size"] == 1
    assert prefillers[0]["dp_engine_id"] == {0: "eng-0"}


def test_already_failed_prefill_does_not_start_decode():
    proxy = _load_proxy_module()

    async def run():
        async def decode():
            pytest.fail("decode must not start")
            yield b"unreachable"

        failed = asyncio.get_running_loop().create_future()
        failed.set_exception(RuntimeError("already failed"))
        stream = proxy._stream_guarded_by_prefill(failed, decode(), "failed")
        with pytest.raises(RuntimeError, match="already failed"):
            await asyncio.wait_for(anext(stream), timeout=1)

    asyncio.run(run())


def test_prefill_failure_between_chunks_closes_decode_before_next_read():
    proxy = _load_proxy_module()

    async def run():
        closed = asyncio.Event()

        async def decode():
            try:
                yield b"first"
                pytest.fail("decode must not resume after prefill failure")
            finally:
                closed.set()

        prefill = asyncio.get_running_loop().create_future()
        stream = proxy._stream_guarded_by_prefill(prefill, decode(), "between-chunks")
        assert await anext(stream) == b"first"
        prefill.set_exception(RuntimeError("prefill failed between chunks"))
        with pytest.raises(RuntimeError, match="prefill failed between chunks"):
            await asyncio.wait_for(anext(stream), timeout=1)
        assert closed.is_set()

    asyncio.run(run())


def test_disabled_mooncake_does_not_require_a_visible_hcu(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    context = SimpleNamespace(vllm_version="0.33.0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    activation.extension_spec().activate(context)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    with pytest.raises(RuntimeError, match="requires the HCU platform"):
        activation.extension_spec().activate(context)


def test_extension_activation_respects_master_kill_switch(monkeypatch):
    from hcu_vllm_das import mooncake_pd_first_token
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")

    applied = []
    monkeypatch.setattr(mooncake_pd, "apply", lambda: applied.append("pd"))
    monkeypatch.setattr(
        mooncake_pd_first_token, "apply", lambda: applied.append("first-token")
    )

    spec = activation.extension_spec()
    assert spec.name == "das-hcu-mooncake-pd"
    assert "mooncake-pd-stability" in spec.capabilities
    assert "mooncake-qsa-layout" in spec.capabilities

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert applied == []

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert applied == ["pd", "first-token"]


@pytest.mark.parametrize("second_peer_ok", [True, False])
def test_stale_failed_recv_multi_peer_and_zero_count_bootstrap(monkeypatch, second_peer_ok):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnectorWorker,
    )

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    mod = _make_fake_mooncake_module()
    worker_cls = mod.MooncakeConnectorWorker
    worker_cls._complete_pull_task = MooncakeConnectorWorker._complete_pull_task
    worker_cls.process_pulling_result = MooncakeConnectorWorker.process_pulling_result
    assert mooncake_pd.apply_to_module(mod) is True
    worker = mod.MooncakeConnectorWorker(is_kv_consumer=True)

    # 1. Dual-peer pull: first peer failure must decrement 2 -> 1 without
    # marking finished (so scheduler cannot recycle KV blocks while peer 2 writes).
    worker.note_finished_requests(["req-2peer"])
    meta_2peer = SimpleNamespace(
        d_req_id="req-2peer",
        local_block_ids=[[10, 11]],
        pull_tasks_count=2,
    )
    pull_metas = {"req-2peer": meta_2peer}
    peer_two = pull_metas.copy()
    worker.process_pulling_result(
        SimpleNamespace(err_reqs=["req-2peer"], err_msg="peer-0 failed", ok_reqs=[]),
        pull_metas,
    )
    assert not pull_metas
    worker._handle_failed_recv(pull_metas, list(pull_metas), "FINISH")
    worker._handle_failed_recv(pull_metas, ["req-2peer"], "duplicate error")
    assert meta_2peer.pull_tasks_count == 1
    assert "req-2peer" not in worker.finished_recving_reqs

    if second_peer_ok:
        worker.process_pulling_result(
            SimpleNamespace(err_reqs=[], ok_reqs=["req-2peer"]), peer_two
        )
    else:
        worker._handle_failed_recv(peer_two, ["req-2peer"], "peer-1 failed")
    assert meta_2peer.pull_tasks_count == 0
    assert not peer_two
    assert "req-2peer" in worker.finished_recving_reqs

    # 2. Cancelled request whose bootstrap peer lookup failed before receive_kv
    # (pull_tasks_count == 0) with allocated KV blocks must still notify finish
    # so the scheduler releases those blocks.
    worker.note_finished_requests(["req-boot-fail"])
    meta_boot = SimpleNamespace(
        d_req_id="req-boot-fail",
        local_block_ids=[[20, 21]],
        pull_tasks_count=0,
    )
    pull_metas_boot = {"req-boot-fail": meta_boot}
    worker._handle_failed_recv(pull_metas_boot, ["req-boot-fail"], "bootstrap failed")
    assert "req-boot-fail" not in pull_metas_boot
    assert "req-boot-fail" in worker.finished_recving_reqs

    # 3. Notification-only request (no local blocks, count == 0) must NOT notify.
    worker.note_finished_requests(["req-notify-only"])
    meta_empty = SimpleNamespace(
        d_req_id="req-notify-only",
        local_block_ids=[[]],
        pull_tasks_count=0,
    )
    pull_metas_empty = {"req-notify-only": meta_empty}
    worker._handle_failed_recv(pull_metas_empty, ["req-notify-only"], "bootstrap failed")
    assert "req-notify-only" not in pull_metas_empty
    assert "req-notify-only" not in worker.finished_recving_reqs


def test_proxy_cancels_pending_prefill_on_abort_but_keeps_early_decode_success():
    proxy = _load_proxy_module()

    async def run():
        # 1. Client disconnects mid-stream -> pending prefill task is cancelled.
        cancelled_disconnect = asyncio.Event()

        async def hang_prefill_1():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled_disconnect.set()
                raise

        async def decode_1():
            yield b"chunk-0"
            await asyncio.sleep(10)

        p1 = asyncio.create_task(hang_prefill_1())
        s1 = proxy._stream_guarded_by_prefill(p1, decode_1(), "disconnect")
        assert await anext(s1) == b"chunk-0"
        await s1.aclose()
        assert cancelled_disconnect.is_set()
        assert p1.cancelled()

        # 2. Decode stream raises -> pending prefill task is cancelled.
        cancelled_err = asyncio.Event()

        async def hang_prefill_2():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled_err.set()
                raise

        async def decode_2():
            yield b"chunk-0"
            raise RuntimeError("decode-boom")

        p2 = asyncio.create_task(hang_prefill_2())
        s2 = proxy._stream_guarded_by_prefill(p2, decode_2(), "decode-err")
        assert await anext(s2) == b"chunk-0"
        with pytest.raises(RuntimeError, match="decode-boom"):
            await anext(s2)
        assert cancelled_err.is_set()
        assert p2.cancelled()

        # 3. Decode finishes cleanly before prefill -> prefill stays alive.
        finish_p3 = asyncio.Event()

        async def slow_prefill_3():
            await finish_p3.wait()

        async def decode_3():
            yield b"done"

        p3 = asyncio.create_task(slow_prefill_3())
        proxy._report_prefill_failure(p3, "early-ok")
        out = [
            chunk
            async for chunk in proxy._stream_guarded_by_prefill(
                p3, decode_3(), "early-ok"
            )
        ]
        assert out == [b"done"]
        assert not p3.done()
        assert proxy._prefill_tasks == {p3}
        finish_p3.set()
        await p3
        assert not proxy._prefill_tasks

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
def test_proxy_prefill_sanitizes_sampling_params_without_mutating_decode(endpoint):
    proxy = _load_proxy_module()
    sent = []

    class FakeResp:
        def raise_for_status(self):
            pass

        async def aclose(self):
            pass

    async def fake_post(url, json, headers):
        sent.append((url, json, headers))
        return FakeResp()

    req_data = {
        "model": "qwen4",
        "prompt": "hello",
        "max_tokens": 8,
        "min_tokens": 4,
        "stop": ["END"],
        "stop_token_ids": [42],
        "ignore_eos": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    original = dict(req_data)
    client_info = {"client": SimpleNamespace(post=fake_post)}
    asyncio.run(
        proxy.send_request_to_service(client_info, 0, endpoint, req_data, "req-1")
    )
    assert req_data == original
    assert len(sent) == 1
    _, p_body, _ = sent[0]
    assert p_body["max_tokens"] == 1
    assert p_body["min_tokens"] == 1
    assert p_body["ignore_eos"] is True
    assert "stop" not in p_body
    assert "stop_token_ids" not in p_body
    assert "stream_options" not in p_body


@pytest.mark.parametrize(
    ("api", "payload"),
    [
        ("/v1/completions", {"prompt": "hi", "n": 2}),
        ("/v1/chat/completions", {"messages": [], "n": 2}),
        ("/v1/completions", {"prompt": "hi", "best_of": 2}),
        ("/v1/completions", {"prompt": "hi", "n": 0}),
        ("/v1/completions", {"prompt": ["a", "b"]}),
        ("/v1/completions", {"prompt_embeds": ["e0", "e1"]}),
        ("/v1/completions", {"prompt": "hi", "prompt_embeds": "e0"}),
        ("/v1/completions", {"prompt": [1, 2], "prompt_embeds": ["e0"]}),
        ("/v1/completions", {"prompt": [[1, 2], [3, 4]]}),
    ],
)
def test_proxy_rejects_multi_request_fanout(api, payload):
    proxy = _load_proxy_module()
    proxy.app.state.ready = asyncio.Event()
    proxy.app.state.ready.set()
    proxy.get_next_client = Mock()
    request = SimpleNamespace(app=proxy.app, json=AsyncMock(return_value=payload))
    with pytest.raises(proxy.HTTPException) as exc_info:
        asyncio.run(proxy._handle_completions(api, request))
    assert exc_info.value.status_code == 400
    proxy.get_next_client.assert_not_called()


@pytest.mark.parametrize(
    ("api", "payload"),
    [
        ("/v1/completions", {"prompt": "hi", "n": 1}),
        ("/v1/completions", {"prompt": [1, 2, 3]}),
        ("/v1/completions", {"prompt_embeds": "e0"}),
        ("/v1/completions", {"prompt_embeds": ["e0"]}),
        ("/v1/completions", {"prompt": ["only-one"]}),
        ("/v1/completions", {"prompt": [[1, 2, 3]]}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "n": 1}),
    ],
)
def test_proxy_allows_single_request(api, payload):
    proxy = _load_proxy_module()
    proxy._validate_single_request(api, payload)
