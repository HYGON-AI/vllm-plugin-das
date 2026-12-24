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
    worker._ABANDONED_PRUNE_AT = 4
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


def test_proxy_guards_decode_stream_on_prefill_failure_and_retries_bootstrap():
    proxy = _load_proxy_module()

    # 1. A late prefill failure interrupts the active decode stream.
    async def run_guard():
        sent = asyncio.Event()

        async def failing_prefill():
            await sent.wait()
            raise RuntimeError("prefill-500")

        async def slow_decode():
            yield b"data: chunk0\n\n"
            await asyncio.sleep(5.0)
            yield b"data: never\n\n"

        out = []

        async def send(message):
            if message["type"] == "http.response.body":
                out.append(message["body"])
                sent.set()

        response = proxy.PairedResponse(
            failing_prefill, slow_decode(), "req-test", "test", "text/event-stream", AsyncMock()
        )
        with pytest.raises(RuntimeError, match="prefill-500"):
            await asyncio.wait_for(response.stream_response(send), timeout=2)
        return out

    chunks = asyncio.run(run_guard())
    assert chunks == [b"data: chunk0\n\n"]

    # 2. get_prefiller_info retries empty /query map until valid engine_id arrives.
    async def run_bootstrap():
        attempts = {"query": 0}

        async def fake_get(url):
            resp = Mock()
            resp.raise_for_status = Mock()
            if url == "/health":
                return resp
            attempts["query"] += 1
            if attempts["query"] == 1:
                resp.json = Mock(return_value={})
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
        return prefillers, ready.is_set(), attempts["query"]

    prefillers, is_ready, query_attempts = asyncio.run(run_bootstrap())
    assert is_ready is True
    assert query_attempts == 2
    assert prefillers[0]["dp_size"] == 1
    assert prefillers[0]["dp_engine_id"] == {0: "eng-0"}


def test_extension_activation_respects_master_kill_switch(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")

    applied = []
    monkeypatch.setattr(mooncake_pd, "apply", lambda: applied.append(True))

    spec = activation.extension_spec()
    assert spec.name == "das-hcu-mooncake-pd"
    assert "mooncake-pd-stability" in spec.capabilities
    assert "mooncake-qsa-layout" in spec.capabilities

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert applied == []

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert applied == [True]


def test_proxy_keep_alive_default_and_override():
    proxy = _load_proxy_module()

    default_args = proxy.parse_args(
        ["--prefill", "http://127.0.0.1:8010", "18990", "--decode", "http://127.0.0.1:8011"]
    )
    assert default_args.timeout_keep_alive == proxy.DEFAULT_TIMEOUT_KEEP_ALIVE
    assert default_args.timeout_keep_alive == 65
    assert proxy.uvicorn_run_kwargs(default_args) == {
        "host": "127.0.0.1",
        "port": 8000,
        "timeout_keep_alive": 65,
    }

    custom_args = proxy.parse_args(
        [
            "--host", "0.0.0.0",
            "--port", "9645",
            "--timeout-keep-alive", "120",
            "--prefill", "http://127.0.0.1:8010",
            "--decode", "http://127.0.0.1:8011",
        ]
    )
    assert proxy.uvicorn_run_kwargs(custom_args) == {
        "host": "0.0.0.0",
        "port": 9645,
        "timeout_keep_alive": 120,
    }

    with pytest.raises(SystemExit):
        proxy.parse_args(["--timeout-keep-alive", "-1"])


@pytest.mark.parametrize('phase', ['receiving', 'sending', 'finished', 'send_error'])
def test_disconnect_relay_closes_decode_iterator(phase, monkeypatch):
    monkeypatch.setenv("DAS_MOONCAKE_DISCONNECT_RELAY", "1")
    proxy = _load_proxy_module()

    async def run():
        disconnect = asyncio.Event()
        closed = asyncio.Event()
        parked = asyncio.Event()
        output = []

        async def decode():
            try:
                if phase == 'receiving':
                    disconnect.set()
                    await parked.wait()
                yield b'first'
                yield b'second'
            finally:
                closed.set()

        async def receive():
            await disconnect.wait()
            return {'type': 'http.disconnect'}

        async def send(message):
            if message['type'] != 'http.response.body':
                return
            output.append(message['body'])
            if phase == 'sending':
                disconnect.set()
                await parked.wait()
            if phase == 'send_error':
                raise OSError('client closed')

        response = proxy.PairedResponse(
            AsyncMock(return_value=False), decode(), "fake-id", "test",
            "application/json", AsyncMock(),
        )
        operation = asyncio.wait_for(response({'type': 'http'}, receive, send), timeout=2)
        if phase == 'send_error':
            with pytest.raises(OSError, match='client closed'):
                await operation
        else:
            await operation
        assert closed.is_set()
        if phase == 'finished':
            assert output == [b'first', b'second', b'']
        else:
            assert output == ([] if phase == 'receiving' else [b'first'])

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure, status, release",
    [
        ("ok", 200, False),
        ("empty", 502, False),
        ("prefill", 502, False),
        ("status", 429, False),
        ("prefill_status", 503, False),
        ("invalid_prefill", 502, False),
        ("read", 502, False),
        ("timeout", 504, False),
        ("connect", 502, True),
        ("connect_timeout", 504, True),
        ("not_pinned", 502, False),
        ("cancel", None, False),
    ],
)
def test_proxy_paired_requests(monkeypatch, failure, status, release):
    import json

    import httpx

    proxy = _load_proxy_module()

    async def run():
        entered = {host: asyncio.Event() for host in ("p", "d")}
        closed = set()
        requests = {}
        releases = []
        messages = []

        async def upstream(request):
            body = json.loads(request.content)
            if request.url.path == "/v1/completions":
                releases.append(body)
                return httpx.Response(400)
            host = request.url.host
            assert host not in requests  # No retries, even for ambiguous read errors.
            requests[host] = body
            entered[host].set()
            try:
                await entered["d" if host == "p" else "p"].wait()
                if failure == "cancel":
                    await asyncio.Event().wait()
                if host == "p":
                    if failure == "prefill":
                        raise httpx.ReadError("prefill failed")
                    if failure == "prefill_status":
                        return httpx.Response(503)
                    if failure == "invalid_prefill":
                        return httpx.Response(200, content=b"not json")
                    reason = "stop" if failure == "not_pinned" else "length"
                    return httpx.Response(200, json={"choices": [{"finish_reason": reason}]})
                if failure in ("prefill", "prefill_status", "invalid_prefill"):
                    await asyncio.Event().wait()
                if failure in ("connect", "not_pinned"):
                    raise httpx.ConnectError("connect failed")
                if failure == "connect_timeout":
                    raise httpx.ConnectTimeout("connect timed out")
                if failure == "read":
                    raise httpx.ReadError("ambiguous failure")
                if failure == "timeout":
                    raise httpx.ReadTimeout("timed out")
                if failure == "status":
                    return httpx.Response(429)
                return httpx.Response(200, content=b"" if failure == "empty" else b"first")
            finally:
                closed.add(host)

        async def send(message):
            messages.append(message)

        def client(host):
            return httpx.AsyncClient(
                base_url=f"http://{host}", transport=httpx.MockTransport(upstream)
            )

        async with client("p") as p, client("d") as d:
            prefill = dict(
                url="http://p", client=p, bootstrap_addr="http://p:8998",
                dp_engine_id={2: "engine"},
            )
            monkeypatch.setattr(
                proxy, "get_next_client", Mock(side_effect=[(prefill, 2), {"client": d}])
            )
            proxy.app.state.ready = asyncio.Event()
            proxy.app.state.ready.set()
            data = {"model": "test", "stream": True, "max_tokens": 32}
            request = SimpleNamespace(app=proxy.app, json=AsyncMock(return_value=data))
            response = await proxy._handle_completions("/v1/chat/completions", request)
            task = asyncio.create_task(response.stream_response(send))
            if failure == "cancel":
                await asyncio.gather(*(event.wait() for event in entered.values()))
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not messages
            else:
                await task
                assert [msg["status"] for msg in messages if "status" in msg] == [status]
                if status == 200:
                    assert messages[1]["body"] == b"first"
                    assert not messages[-1]["more_body"]
                else:
                    error = json.loads(messages[1]["body"])["error"]
                    assert error["request_id"] == response.headers["x-request-id"]
            assert closed == {"p", "d"}
            assert "kv_transfer_params" not in data
            assert requests["p"]["max_tokens"] == 1 and requests["d"]["max_tokens"] == 32
            transfer = requests["p"]["kv_transfer_params"]["transfer_id"]
            assert requests["d"]["kv_transfer_params"]["transfer_id"] == transfer
            assert len(releases) == int(release)
            if release:
                kv = releases[0]["kv_transfer_params"]
                assert kv["transfer_id"] == transfer
                assert kv["remote_engine_id"] == "engine"
                assert kv["hcu_first_token"]["release_only"] is True

    asyncio.run(asyncio.wait_for(run(), timeout=3))
