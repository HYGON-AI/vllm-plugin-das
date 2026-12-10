# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the first-token handoff's HTTP and output contracts."""

import asyncio
from itertools import cycle
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError

from hcu_vllm_das import mooncake_first_token as protocol
from hcu_vllm_das import mooncake_first_token_frontend as frontend
from hcu_vllm_das import mooncake_first_token_proxy as proxy
from hcu_vllm_das import mooncake_rejection_receipt


ENDPOINT = "/v1/completions"
ROUTER_SCRIPT = Path(__file__).resolve().parents[2] / "tools/mooncake_first_token_proxy.py"
HANDOFF = {"version": 1, "token_id": 17, "prompt_tokens": 2}
REQUEST = {"prompt": [13, 14], "model": "dsv41", "stream": True,
           "max_tokens": 2, "temperature": 0, "return_token_ids": True,
           "stream_options": {"include_usage": True}}


def prefill_reply(prompt=None, *, engine_id="p-engine"):
    prompt = [13, 14] if prompt is None else prompt
    return httpx.Response(200, json={
        "id": "cmpl-p", "created": 100, "model": "dsv41",
        "kv_transfer_params": {protocol.FIRST_TOKEN_KEY: dict(
            HANDOFF, prompt_tokens=len(prompt), terminal=False, producer_engine_id=engine_id,
        )},
        "choices": [{"text": "", "prompt_token_ids": prompt, "token_ids": [17],
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": len(prompt), "completion_tokens": 1, "total_tokens": len(prompt) + 1},
    })


def frame(chunk):
    return json.loads(chunk.split("data: ", 1)[1])


def install_router_clients(prefill, decode):
    return ({"client": prefill, "bootstrap_addr": "http://p:8998",
             "dp_engine_id": {0: "p-engine"}}, {"client": decode})


def wire_router(app, prefill, decode, *, decode_limit=262144):
    prefill, decode = install_router_clients(prefill, decode)
    if decode_limit is not None:
        decode["model_contexts"] = ({"dsv41": decode_limit}, float("inf"))
    app.state.ready = asyncio.Event()
    app.state.ready.set()
    app.state.prefill_tasks = set()
    app.state.kv_release_tasks = set()
    app.state.prefill_iterator = cycle([(prefill, 0)])
    app.state.decode_iterator = cycle([0])
    app.state.decode_clients = [decode]


@pytest.fixture
def completion_request():
    class CompletionRequest(NS):
        def to_sampling_params(self, max_tokens, *args, **kwargs):
            return NS(max_tokens=max_tokens)

    return CompletionRequest


def test_gate(monkeypatch):
    monkeypatch.delenv(protocol.FLAG, raising=False)
    assert proxy.eligible(ENDPOINT, REQUEST)
    monkeypatch.setenv(protocol.FLAG, "0")
    assert not proxy.eligible(ENDPOINT, REQUEST)
    monkeypatch.setenv(protocol.FLAG, "1")
    assert proxy.eligible(ENDPOINT, REQUEST)
    assert not proxy.eligible("/v1/chat/completions", REQUEST)
    assert not proxy.eligible(ENDPOINT, {**REQUEST, "seed": 4, "temperature": 0.7})
    assert not proxy.eligible(ENDPOINT, {**REQUEST, "stream": False})
    assert not proxy.eligible(ENDPOINT, {**REQUEST, "return_weight_versions": True})
    assert proxy.eligible(ENDPOINT, {**REQUEST, "return_weight_versions": False})
    assert not proxy.eligible(ENDPOINT, {**REQUEST, "min_tokens": "1"})
    assert not proxy.eligible(ENDPOINT, {**REQUEST, "min_tokens": "invalid"})


@pytest.mark.parametrize("flag, expected", [("false", False), ("0", False), ("true", True), ("invalid", None)])
def test_non_boolean_return_token_ids_uses_native_validation(flag, expected):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    decode_values = []
    native_flag = TypeAdapter(bool | None)

    def send_d(request):
        body = json.loads(request.content)
        params = body["kv_transfer_params"]
        if protocol.FIRST_TOKEN_KEY in params:
            assert params[protocol.FIRST_TOKEN_KEY]["release_only"]
            return httpx.Response(200, json={})
        decode_values.append(body["return_token_ids"])
        try:
            include = native_flag.validate_python(body["return_token_ids"])
        except ValidationError:
            return httpx.Response(400, json={"error": {"param": "return_token_ids"}})
        choice = {"text": "B"}
        if include:
            choice.update(prompt_token_ids=[13, 14], token_ids=[17])
        return httpx.Response(200, text=proxy._sse({"choices": [choice]}) + "data: [DONE]\n\n",
                              headers={"content-type": "text/event-stream"})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(lambda _: prefill_reply())) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={**REQUEST, "return_token_ids": flag})
            await asyncio.gather(*app.state.prefill_tasks, *app.state.kv_release_tasks)
            assert decode_values == [flag]
            if expected is None:
                assert response.status_code == 400
                assert response.json()["error"]["param"] == "return_token_ids"
            else:
                assert response.status_code == 200
                first = frame(response.text.split("\n\n")[0])
                assert protocol.FIRST_TOKEN_KEY not in first
                assert ("prompt_token_ids" in first["choices"][0]) is expected
                assert ("token_ids" in first["choices"][0]) is expected

    asyncio.run(run())


@pytest.mark.parametrize("key", [None, "", "test-key"])
@pytest.mark.parametrize("seeded", [False, True])
def test_router_requires_configured_key_before_forwarding(monkeypatch, key, seeded):
    if key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    headers = {}

    def capture(request):
        headers[request.url.host] = request.headers.get("authorization")
        if seeded and request.url.host == "p":
            return prefill_reply()
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(capture)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(capture)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            data = {**REQUEST, "stream": seeded, "stream_options": None, "max_tokens": 1}
            expected = f"Bearer {key}" if key else None
            if key:
                for endpoint in (ENDPOINT, "/v1/chat/completions"):
                    for credential in ({}, {"Authorization": "Bearer wrong"}):
                        rejected = await router.post(endpoint, json=data, headers=credential)
                        assert rejected.status_code == 401 and rejected.headers["WWW-Authenticate"] == "Bearer"
                assert not headers
            credential = {"Authorization": expected} if expected else {}
            assert (await router.post(ENDPOINT, json=data, headers=credential)).status_code == 200
            await asyncio.gather(*app.state.prefill_tasks, *app.state.kv_release_tasks)
            assert headers == {"p": expected, "d": expected}

    asyncio.run(run())


@pytest.mark.parametrize("endpoint, overrides, field", [
    (ENDPOINT, {"prompt": ["one", "two"]}, "prompt"),
    (ENDPOINT, {"prompt": [[13], [14]]}, "prompt"),
    (ENDPOINT, {"n": 2}, "n"),
    ("/v1/chat/completions", {"n": "2"}, "n"),
    (ENDPOINT, {"prompt_embeds": ["one", "two"]}, "prompt_embeds"),
    (ENDPOINT, {"prompt": "", "prompt_embeds": "ZW1iZWRkaW5n"}, "prompt_embeds"),
    (ENDPOINT, {"use_beam_search": True}, "use_beam_search"),
])
def test_router_rejects_multiple_kv_lifetimes_before_dispatch(endpoint, overrides, field):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]

    def unexpected(_):
        pytest.fail("Unsupported PD fanout must not allocate KV on P or D")

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(unexpected)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(unexpected)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(endpoint, json={**REQUEST, **overrides})
            assert response.status_code == 400 and response.json()["error"]["param"] == field
            assert not app.state.prefill_tasks and not app.state.kv_release_tasks

    asyncio.run(run())


def test_router_accepts_one_embedding_without_text():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    seen = []

    def send(request):
        body = json.loads(request.content)
        assert body["prompt_embeds"] == "ZW1iZWRkaW5n" and body.get("prompt") is None
        seen.append(body["kv_transfer_params"]["transfer_id"])
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={"prompt_embeds": "ZW1iZWRkaW5n", "max_tokens": 1})
            await asyncio.gather(*app.state.prefill_tasks)
            assert response.status_code == 200 and len(seen) == 2 and seen[0] == seen[1]

    asyncio.run(run())


@pytest.mark.parametrize("cached_at_p", [0, 1])
def test_router_yields_prefill_token_before_opening_decode_stream(monkeypatch, cached_at_p):
    monkeypatch.delenv(protocol.FLAG, raising=False)
    calls = []

    def send_p(request):
        body = json.loads(request.content)
        assert "vllm_xargs" not in body
        assert body["max_tokens"] == REQUEST["max_tokens"] and not body["stream"]
        assert body["return_token_ids"]
        assert body["kv_transfer_params"]["do_remote_decode"]
        calls.append("prefill")
        result = prefill_reply().json()
        result["usage"]["prompt_tokens_details"] = {"cached_tokens": cached_at_p}
        return httpx.Response(200, json=result)

    def send_d(request):
        body = json.loads(request.content)
        assert body["vllm_xargs"] == {protocol.ROUTER_RELEASE_BEFORE_ALLOC: body["kv_transfer_params"]["transfer_id"]}
        assert body["prompt"] == [13, 14]
        assert body["max_tokens"] == 2 and not body["add_special_tokens"]
        assert protocol.identity(body["kv_transfer_params"][protocol.FIRST_TOKEN_KEY]) == HANDOFF
        assert body["kv_transfer_params"]["remote_prefill_cached_tokens"] == cached_at_p
        calls.append("decode")
        second = {"id": "cmpl-d", "choices": [{"text": "B", "token_ids": [18],
                   "prompt_token_ids": [13, 14], "finish_reason": "length"}],
                  protocol.FIRST_TOKEN_KEY: HANDOFF}
        # D reports the remote Prefill count instead of its own local hit of 2.
        cached = body["kv_transfer_params"].get("remote_prefill_cached_tokens", 2)
        usage = {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1,
                                          "total_tokens": 3, "prompt_tokens_details": {"cached_tokens": cached}}}
        return httpx.Response(200, text=proxy._sse(second) + proxy._sse(usage)
                                           + "data: [DONE]\n\n")

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
        ):
            prefill, decode = install_router_clients(p, d)
            stream = proxy.stream_first_token(prefill, 0, decode, ENDPOINT, REQUEST, "req")
            first = frame(await anext(stream))
            assert calls == ["prefill"]
            assert first["choices"][0]["text"] == ""
            assert first[protocol.FIRST_TOKEN_KEY] == HANDOFF
            second = frame(await anext(stream))
            assert calls == ["prefill", "decode"]
            assert second["id"] == first["id"]
            assert second["choices"][0]["token_ids"] == [18]
            assert "prompt_token_ids" not in second["choices"][0]
            assert protocol.FIRST_TOKEN_KEY not in second
            assert frame(await anext(stream))["usage"] == {
                "prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": cached_at_p},
            }
            assert await anext(stream) == "data: [DONE]\n\n"
            with pytest.raises(StopAsyncIteration):
                await anext(stream)

    asyncio.run(run())


def test_standalone_router_cli_serves_first_token_and_legacy_requests(monkeypatch):
    import uvicorn

    monkeypatch.setattr(sys, "argv", [str(ROUTER_SCRIPT), "--prefill", "http://p:8080", "8998",
                                      "--decode", "http://d:8081", "--port", "10470"])
    monkeypatch.delenv(protocol.FLAG, raising=False)
    cli = {}

    def capture_launch(app, *, host, port):
        assert (host, port) == ("127.0.0.1", 10470)
        cli["app"] = app

    monkeypatch.setattr(uvicorn, "run", capture_launch)
    runpy.run_path(str(ROUTER_SCRIPT), run_name="__main__")
    app = cli["app"]

    async def run():
        prefill_called = asyncio.Event()
        prefill_requests = []
        decode_requests = []

        def send_p(request):
            body = json.loads(request.content)
            first_token = protocol.FIRST_TOKEN_KEY in body["kv_transfer_params"]
            assert body["max_tokens"] == 1
            prefill_requests.append(body)
            prefill_called.set()
            return prefill_reply()

        async def send_d(request):
            await asyncio.wait_for(prefill_called.wait(), timeout=2)
            body = json.loads(request.content)
            decode_requests.append(body)
            params = body["kv_transfer_params"]
            assert params["remote_bootstrap_addr"] == "http://p:8998"
            assert params["remote_engine_id"] == "p-engine"
            chunk = {"id": "cmpl-d", "choices": [{"text": "B", "token_ids": [18],
                                                    "finish_reason": "length"}]}
            if protocol.FIRST_TOKEN_KEY in params:
                chunk[protocol.FIRST_TOKEN_KEY] = HANDOFF
            return httpx.Response(200, text=proxy._sse(chunk) + "data: [DONE]\n\n")

        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)

            response = await router.post(ENDPOINT, json=REQUEST)
            response.raise_for_status()
            events = response.text.split("\n\n")
            assert frame(events[0])[protocol.FIRST_TOKEN_KEY] == HANDOFF
            assert frame(events[1])["choices"][0]["token_ids"] == [18]
            assert events[2] == "data: [DONE]"

            monkeypatch.setenv(protocol.FLAG, "0")
            prefill_called.clear()
            response = await router.post(ENDPOINT, json=REQUEST)
            response.raise_for_status()
            events = response.text.split("\n\n")
            assert frame(events[0])["choices"][0]["token_ids"] == [18]
            assert events[1] == "data: [DONE]"

            monkeypatch.delenv(protocol.FLAG)
            prefill_called.clear()
            response = await router.post(ENDPOINT, json={**REQUEST, "max_tokens": 8, "min_tokens": 8})
            response.raise_for_status()
            assert response.text.endswith("data: [DONE]\n\n")
            assert prefill_requests[-1]["min_tokens"] == 1
            assert decode_requests[-1]["min_tokens"] == decode_requests[-1]["max_tokens"] == 8
            assert [protocol.FIRST_TOKEN_KEY in body["kv_transfer_params"]
                    for body in prefill_requests] == [True, False, False]

    asyncio.run(run())


@pytest.mark.parametrize("endpoint, request_overrides, p_status, d_status", [
    (ENDPOINT, {"stream": False, "stream_options": None}, 200, 404),
    ("/v1/chat/completions", {"stream": True}, 200, 400),
    (ENDPOINT, {"min_tokens": "invalid"}, 400, 400),
    (ENDPOINT, {"stream": False, "stream_options": None}, 200, 307),
    (ENDPOINT, {"stream": True, "min_tokens": "1"}, 200, 308),
    (ENDPOINT, {"stream": False, "stream_options": None}, "body_lost", 503),
])
def test_legacy_router_preserves_decode_error_and_releases_completed_prefill(
    endpoint, request_overrides, p_status, d_status,
):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    error = {"error": {"message": "Decode rejected the request", "code": d_status}}

    async def run():
        prefill_started = asyncio.Event()
        finish_prefill = asyncio.Event()
        producer_params = {}
        releases = []
        closed = asyncio.Event()

        class DroppedPrefillBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                await finish_prefill.wait()
                raise httpx.ReadError("lost body after Prefill HTTP 200")
                yield

            async def aclose(self):
                closed.set()

        async def send_p(request):
            producer_params.update(json.loads(request.content)["kv_transfer_params"])
            prefill_started.set()
            if p_status == "body_lost":
                return httpx.Response(200, stream=DroppedPrefillBody())
            await finish_prefill.wait()
            return httpx.Response(p_status, json={})

        async def send_d(request):
            body = json.loads(request.content)
            params = body["kv_transfer_params"]
            if protocol.FIRST_TOKEN_KEY not in params:
                assert request.url.path == endpoint
                await prefill_started.wait()
                assert params["transfer_id"] == producer_params["transfer_id"]
                headers = {"Location": "/other"} if d_status in (307, 308) else {}
                return httpx.Response(d_status, json=error, headers=headers)

            assert finish_prefill.is_set()
            assert request.url.path == ENDPOINT
            assert "model" not in body and "stream_options" not in body
            assert params == {
                "do_remote_decode": False,
                "do_remote_prefill": True,
                "remote_bootstrap_addr": "http://p:8998",
                "remote_engine_id": "p-engine",
                "transfer_id": producer_params["transfer_id"],
                protocol.FIRST_TOKEN_KEY: {"version": 1, "release_only": True},
            }
            releases.append(params["transfer_id"])
            return httpx.Response(200, json={})

        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(endpoint, json={**REQUEST, **request_overrides})
            assert response.headers["content-type"] == "application/json"
            if d_status in (307, 308):
                assert response.status_code == 502 and "redirect" in response.json()["error"]["message"]
            else:
                assert response.status_code == d_status and response.json() == error
            task, = app.state.kv_release_tasks
            assert not task.done() and not releases
            finish_prefill.set()
            await task
            assert releases == ([producer_params["transfer_id"]] if p_status in (200, "body_lost") else [])
            assert closed.is_set() == (p_status == "body_lost")
            assert not app.state.prefill_tasks and not app.state.kv_release_tasks

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("failure, release_failure, expected_release_attempts, status, after_headers", [
    (httpx.ConnectError, httpx.ConnectError, 2, 502, False),
    (httpx.ConnectTimeout, None, 1, 502, False),
    (httpx.PoolTimeout, httpx.ReadTimeout, 1, 502, False),
    (httpx.ProxyError, httpx.ProxyError, 2, 502, False),
    (httpx.ReadTimeout, None, 0, 504, False),
    (httpx.WriteError, None, 0, 502, False),
    (httpx.RemoteProtocolError, None, 0, 502, False),
    (httpx.ReadTimeout, None, 0, 504, True),
    (httpx.RemoteProtocolError, None, 0, 502, True),
])
def test_legacy_decode_transport_failure(failure, release_failure, expected_release_attempts, status, after_headers):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    started, finish_p = asyncio.Event(), asyncio.Event()
    producer_ids, decode_ids, release_ids = [], [], []
    body_closed = asyncio.Event()

    class BrokenBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise failure("decode body transport failed")
            yield

        async def aclose(self):
            body_closed.set()

    async def send_p(request):
        producer_ids.append(json.loads(request.content)["kv_transfer_params"]["transfer_id"])
        started.set()
        await finish_p.wait()
        return httpx.Response(200, json={})

    async def send_d(request):
        params = json.loads(request.content)["kv_transfer_params"]
        if protocol.FIRST_TOKEN_KEY not in params:
            await started.wait()
            decode_ids.append(params["transfer_id"])
            if after_headers:
                return httpx.Response(200, stream=BrokenBody())
            raise failure("decode transport failed", request=request)
        assert params[protocol.FIRST_TOKEN_KEY]["release_only"] is True and finish_p.is_set()
        release_ids.append(params["transfer_id"])
        if release_failure and len(release_ids) == 1:
            raise release_failure("release transport failed", request=request)
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(
                app=app, raise_app_exceptions=False)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={**REQUEST, "min_tokens": "1"})
            assert response.status_code == response.json()["error"]["code"] == status
            assert body_closed.is_set() is after_headers
            assert not release_ids
            assert len(app.state.kv_release_tasks) == int(bool(expected_release_attempts))
            finish_p.set()
            await asyncio.gather(*app.state.prefill_tasks, *app.state.kv_release_tasks)
            assert decode_ids == producer_ids and len(producer_ids) == 1
            assert release_ids == producer_ids * expected_release_attempts

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("decode_wait", ["headers", "nonstream_body", "stream_body"])
def test_legacy_router_returns_prefill_rejection_without_waiting_for_decode(decode_wait):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    error = {"error": {"message": "Prefill is paused", "code": 503}}
    decode_waiting = asyncio.Event()
    decode_cancelled = asyncio.Event()
    decode_closed = asyncio.Event()

    async def wait_for_kv():
        decode_waiting.set()
        try:
            await asyncio.Event().wait()
        finally:
            decode_cancelled.set()

    class WaitingBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            await wait_for_kv()
            yield b"unreachable"

        async def aclose(self):
            decode_closed.set()

    async def send_p(_):
        await decode_waiting.wait()
        return httpx.Response(503, json=error, headers={"Retry-After": "2"})

    async def send_d(request):
        params = json.loads(request.content)["kv_transfer_params"]
        assert protocol.FIRST_TOKEN_KEY not in params
        if decode_wait == "headers":
            await wait_for_kv()
        return httpx.Response(200, stream=WaitingBody())

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            request = {**REQUEST, "stream": decode_wait == "stream_body", "stream_options": None}
            endpoint = "/v1/chat/completions" if request["stream"] else ENDPOINT
            response = await router.post(endpoint, json=request)
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "2"
            assert response.json() == error
            assert decode_cancelled.is_set()
            assert decode_closed.is_set() == (decode_wait != "headers")
            assert not app.state.prefill_tasks and not app.state.kv_release_tasks

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("prefill_completed", [False, True])
def test_legacy_router_disconnect_closes_decode_before_first_chunk(spec_version, prefill_completed):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    decode_reading = asyncio.Event()
    decode_cancelled = asyncio.Event()
    decode_closed = asyncio.Event()
    finish_prefill = asyncio.Event()
    received = asyncio.Queue()
    sent = []
    received.put_nowait({"type": "http.request", "body": json.dumps(REQUEST).encode()})

    async def send_p(_):
        await finish_prefill.wait()
        return httpx.Response(200, json={})

    class WaitingBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            decode_reading.set()
            try:
                await asyncio.Event().wait()
                yield b"unreachable"
            finally:
                decode_cancelled.set()

        async def aclose(self):
            decode_closed.set()

    async def send(message):
        sent.append(message)

    async def run():
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec_version},
                 "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                 "query_string": b"", "headers": [(b"content-type", b"application/json")]}
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", timeout=None, transport=httpx.MockTransport(
                lambda _: httpx.Response(200, stream=WaitingBody()))) as d,
        ):
            wire_router(app, p, d)
            app.state.kv_cleanup_timeout = 0.05
            request = asyncio.create_task(app(scope, received.get, send))
            try:
                await asyncio.wait_for(decode_reading.wait(), timeout=2)
                prefill_task, = app.state.prefill_tasks
                if prefill_completed:
                    finish_prefill.set()
                    await prefill_task
                received.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(asyncio.shield(request), timeout=2)
                assert decode_cancelled.is_set() and decode_closed.is_set()
                assert not sent
                assert prefill_task.done() is prefill_completed
                if not prefill_completed:
                    await asyncio.wait_for(asyncio.gather(prefill_task, return_exceptions=True), timeout=2)
                    assert prefill_task.cancelled() and not app.state.kv_release_tasks
            finally:
                request.cancel()
                finish_prefill.set()
                await asyncio.gather(request, *app.state.prefill_tasks, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("blocked_at,prefill_completed,proxy_scheme", [
    ("connect", True, None), ("connect", False, None),
    ("tls", True, None), ("tls", False, None),
    ("write", True, None), ("read", True, None),
    ("tunnel_response", True, "http"),
    ("tls", True, "http"), ("tls", False, "https"),
    ("write", True, "http"), ("read", True, "https"),
])
def test_legacy_disconnect_releases_only_if_decode_was_not_delivered(
    monkeypatch, blocked_at, prefill_completed, proxy_scheme,
):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    blocked, cancelled, finish_prefill = asyncio.Event(), asyncio.Event(), asyncio.Event()
    received = asyncio.Queue()
    data = {**REQUEST, "stream": False, "stream_options": None}
    received.put_nowait({"type": "http.request", "body": json.dumps(data).encode()})
    producer_ids, decode_writes, release_writes, sent = [], [], [], []
    tunnel_requests = []
    connections = 0

    async def block():
        blocked.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    class Wire:
        def __init__(self, is_release):
            self.is_release = is_release
            self.tunnel_open = not proxy_scheme

        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            if server_hostname == "proxy.test":
                assert proxy_scheme == "https"
                return self
            assert server_hostname == "d"
            if not self.is_release and blocked_at == "tls":
                await block()
            return self

        async def write(self, buffer, timeout=None):
            if not self.tunnel_open:
                if buffer:
                    tunnel_requests.append(buffer)
                return
            (release_writes if self.is_release else decode_writes).append(buffer)
            if not self.is_release and blocked_at == "write":
                await block()

        async def read(self, max_bytes, timeout=None):
            if not self.tunnel_open:
                if not self.is_release and blocked_at == "tunnel_response":
                    await block()
                self.tunnel_open = True
                return b"HTTP/1.1 200 Connection Established\r\n\r\n"
            if not self.is_release:
                await block()
            return b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"

        async def aclose(self):
            pass

        def get_extra_info(self, name):
            return None

    async def connect_tcp(**kwargs):
        nonlocal connections
        assert kwargs["host"] == ("proxy.test" if proxy_scheme else "d")
        connections += 1
        if connections == 1 and blocked_at == "connect":
            await block()
        return Wire(is_release=connections > 1)

    async def send_p(request):
        producer_ids.append(json.loads(request.content)["kv_transfer_params"]["transfer_id"])
        await finish_prefill.wait()
        return httpx.Response(200, json={})

    async def send(message):
        sent.append(message)

    async def run():
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                 "method": "POST", "scheme": "http", "path": ENDPOINT, "query_string": b"",
                 "headers": [(b"content-type", b"application/json")]}
        # Use the real HTTPX transport and httpcore state machine. Only the
        # network backend is substituted, so actual delivery traces are used.
        if proxy_scheme:
            monkeypatch.delenv("https_proxy", raising=False)
            monkeypatch.delenv("no_proxy", raising=False)
            monkeypatch.setenv("HTTPS_PROXY", f"{proxy_scheme}://proxy.test:3128")
            monkeypatch.setenv("NO_PROXY", "")
        transport = None if proxy_scheme else httpx.AsyncHTTPTransport()
        decode_url = "https://d" if proxy_scheme or blocked_at == "tls" else "http://d"
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url=decode_url, timeout=None, transport=transport) as d,
        ):
            backend = d._transport_for_url(httpx.URL(decode_url))._pool._network_backend
            monkeypatch.setattr(backend, "connect_tcp", connect_tcp)
            wire_router(app, p, d)
            request = asyncio.create_task(app(scope, received.get, send))
            try:
                await asyncio.wait_for(blocked.wait(), timeout=2)
                prefill_task, = app.state.prefill_tasks
                if prefill_completed:
                    finish_prefill.set()
                    await prefill_task
                received.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(asyncio.shield(request), timeout=2)
                assert cancelled.is_set() and not sent
                assert prefill_task.done() is prefill_completed
                finish_prefill.set()
                await asyncio.wait_for(asyncio.gather(prefill_task, *app.state.kv_release_tasks), timeout=2)
                if blocked_at in ("connect", "tunnel_response", "tls"):
                    assert not decode_writes and connections == 2
                    headers, _, body = b"".join(release_writes).partition(b"\r\n\r\n")
                    assert headers.startswith(b"POST /v1/completions HTTP/1.1\r\n")
                    params = json.loads(body)["kv_transfer_params"]
                    assert producer_ids == [params["transfer_id"]]
                    assert params[protocol.FIRST_TOKEN_KEY]["release_only"]
                else:
                    assert decode_writes and connections == 1 and not release_writes
                assert len(tunnel_requests) == (connections if proxy_scheme else 0)
                assert all(data.startswith(b"CONNECT d:443 HTTP/1.1\r\n") for data in tunnel_requests)
            finally:
                request.cancel()
                finish_prefill.set()
                await asyncio.gather(request, *app.state.prefill_tasks, *app.state.kv_release_tasks,
                                     return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("proxy_side,closed_at,failed_tunnels", [
    ("decode", "connect", 1), ("decode", "connect", 2),
    ("prefill", "connect", 1), ("decode", "post", 0), ("prefill", "post", 0),
])
def test_legacy_router_handles_proxy_eof_before_and_after_post(
    monkeypatch, proxy_side, closed_at, failed_tunnels,
):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    decode_started, decode_cancelled, prefill_finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    origin = "d" if proxy_side == "decode" else "p"
    wires, producer_ids, consumer_ids = [], [], []

    class Wire:
        def __init__(self, tunnel_fails):
            self.tunnel_fails = tunnel_fails
            self.tunnel_open = False
            self.connect_writes = []
            self.post_writes = []

        async def write(self, buffer, timeout=None):
            (self.post_writes if self.tunnel_open else self.connect_writes).append(buffer)

        async def read(self, max_bytes, timeout=None):
            if not self.tunnel_open:
                if self.tunnel_fails:
                    if proxy_side == "prefill":
                        await decode_started.wait()
                    else:
                        await prefill_finished.wait()
                    return b""
                self.tunnel_open = True
                return b"HTTP/1.1 200 Connection Established\r\n\r\n"
            if closed_at == "post":
                return b""
            return b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"

        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            assert server_hostname == origin
            return self

        async def aclose(self):
            pass

        def get_extra_info(self, name):
            return None

    async def connect_tcp(**kwargs):
        assert kwargs["host"] == "proxy.test"
        wire = Wire(len(wires) < failed_tunnels)
        wires.append(wire)
        return wire

    async def other_backend(request):
        params = json.loads(request.content)["kv_transfer_params"]
        if proxy_side == "decode":
            producer_ids.append(params["transfer_id"])
            prefill_finished.set()
            return httpx.Response(200, json={})
        assert protocol.FIRST_TOKEN_KEY not in params
        consumer_ids.append(params["transfer_id"])
        decode_started.set()
        if closed_at == "post":
            await asyncio.gather(*app.state.prefill_tasks, return_exceptions=True)
            return httpx.Response(200, json={"choices": []})
        try:
            await asyncio.Event().wait()
        finally:
            decode_cancelled.set()

    async def run():
        monkeypatch.delenv("https_proxy", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:3128")
        monkeypatch.setenv("NO_PROXY", "")
        url = f"https://{origin}"
        async with (
            httpx.AsyncClient(base_url=url, timeout=None) as proxied,
            httpx.AsyncClient(base_url="http://other", transport=httpx.MockTransport(other_backend)) as other,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            backend = proxied._transport_for_url(httpx.URL(url))._pool._network_backend
            monkeypatch.setattr(backend, "connect_tcp", connect_tcp)
            p, d = (other, proxied) if proxy_side == "decode" else (proxied, other)
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={**REQUEST, "stream": False, "stream_options": None})
            await asyncio.gather(*app.state.kv_release_tasks)
            posts = []
            for wire in wires:
                assert b"".join(wire.connect_writes).startswith(f"CONNECT {origin}:443 HTTP/1.1\r\n".encode())
                if wire.post_writes:
                    headers, _, body = b"".join(wire.post_writes).partition(b"\r\n\r\n")
                    assert headers.startswith(b"POST /v1/completions HTTP/1.1\r\n")
                    posts.append(json.loads(body)["kv_transfer_params"])
            if proxy_side == "decode":
                assert response.status_code == response.json()["error"]["code"] == 502
                assert len(posts) == 1 and producer_ids == [posts[0]["transfer_id"]]
                assert len(wires) == failed_tunnels + 1
                if closed_at == "connect":
                    assert posts[0][protocol.FIRST_TOKEN_KEY]["release_only"] is True
                else:
                    assert protocol.FIRST_TOKEN_KEY not in posts[0]
            else:
                assert len(wires) == 1 and len(consumer_ids) == 1
                if closed_at == "connect":
                    assert response.status_code == response.json()["error"]["code"] == 502
                    assert decode_cancelled.is_set() and not posts
                else:
                    assert response.status_code == 200 and response.json() == {"choices": []}
                    assert len(posts) == 1 and consumer_ids == [posts[0]["transfer_id"]]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_router_disconnect_closes_decode_after_first_chunk(seeded, spec_version):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    decode_waiting, decode_closed = asyncio.Event(), asyncio.Event()
    received = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": json.dumps(REQUEST).encode()})
    producer_ids, releases, sent = [], [], []

    def send_p(request):
        producer_ids.append(json.loads(request.content)["kv_transfer_params"]["transfer_id"])
        return prefill_reply()

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            if not seeded:
                yield b'data: {"choices":[{"text":"A"}]}\n\n'
            decode_waiting.set()
            await asyncio.Event().wait()
            yield b"unreachable"

        async def aclose(self):
            decode_closed.set()

    def send_d(request):
        params = json.loads(request.content)["kv_transfer_params"]
        if params.get(protocol.FIRST_TOKEN_KEY, {}).get("release_only"):
            releases.append(params["transfer_id"])
            return httpx.Response(200, json={})
        return httpx.Response(200, stream=Body())

    async def send(message):
        sent.append(message)

    async def run():
        endpoint = ENDPOINT if seeded else "/v1/chat/completions"
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec_version},
                 "method": "POST", "scheme": "http", "path": endpoint, "query_string": b"",
                 "headers": [(b"content-type", b"application/json")]}
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", timeout=None, transport=httpx.MockTransport(send_d)) as d,
        ):
            wire_router(app, p, d)
            request = asyncio.create_task(app(scope, received.get, send))
            try:
                await asyncio.wait_for(decode_waiting.wait(), timeout=2)
                assert [message["type"] for message in sent] == ["http.response.start", "http.response.body"]
                assert sent[1]["body"].startswith(b"data: ")
                received.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(asyncio.shield(request), timeout=2)
                assert decode_closed.is_set()
                await asyncio.wait_for(asyncio.gather(*app.state.kv_release_tasks), timeout=2)
                assert len(producer_ids) == 1
                assert releases == (producer_ids if seeded else [])
            finally:
                request.cancel()
                await asyncio.gather(request, *app.state.prefill_tasks, *app.state.kv_release_tasks,
                                     return_exceptions=True)

    asyncio.run(run())


def test_legacy_stream_can_finish_before_prefill_http_response():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    finish_prefill = asyncio.Event()
    decode_closed = asyncio.Event()

    async def send_p(_):
        await finish_prefill.wait()
        return httpx.Response(200, json={})

    class DecodeBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"text":"A"}]}\n\n'
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            decode_closed.set()

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(
                lambda _: httpx.Response(200, stream=DecodeBody()))) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            try:
                response = await router.post("/v1/chat/completions", json=REQUEST)
                assert response.status_code == 200
                first, done = response.text.strip().split("\n\n")
                assert frame(first)["choices"][0]["text"] == "A"
                assert done == "data: [DONE]" and decode_closed.is_set()
                task, = app.state.prefill_tasks
                assert not task.done()
            finally:
                finish_prefill.set()
                await asyncio.gather(*app.state.prefill_tasks)

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("endpoint, notify_fails, handler_raises", [
    (ENDPOINT, False, False),
    ("/v1/chat/completions", False, False),
    (ENDPOINT, True, False),
    (ENDPOINT, False, True),
])
def test_native_rejection_cleanup_has_one_owner(endpoint, notify_fails, handler_raises):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.v1.engine.async_llm import AsyncLLM

    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    backend = FastAPI()
    native_ids, fallback_ids, producer_ids = [], [], []
    finish_p = asyncio.Event()

    async def submit(engine_request):
        assert engine_request.abort_immediately
        if notify_fails:
            raise RuntimeError("engine rejected the cleanup notification")
        params = engine_request.sampling_params.extra_args["kv_transfer_params"]
        native_ids.append(params["transfer_id"])

    class Engine:
        notify_kv_transfer_request_rejected = AsyncLLM.notify_kv_transfer_request_rejected
        engine_core = NS(add_request_async=submit)

    launcher = NS(init_entrypoints_middleware=lambda *args: None)
    mooncake_rejection_receipt.install(launcher, Engine)
    launcher.init_entrypoints_middleware(None, backend, ("generate",))
    serving = object.__new__(OpenAIServingCompletion)
    serving.has_kv_connector = True
    serving.engine_client = Engine()
    serving.request_logger = None
    serving.models = NS(is_base_model=lambda _: False, lora_requests={}, base_model_paths=[])

    @backend.post("/v1/chat/completions")
    @backend.post(ENDPOINT)
    async def decode(raw_request: Request):
        body = await raw_request.json()
        params = body["kv_transfer_params"]
        if params.get(protocol.FIRST_TOKEN_KEY, {}).get("release_only"):
            fallback_ids.append(params["transfer_id"])
            return {}
        model = CompletionRequest if endpoint == ENDPOINT else ChatCompletionRequest
        request = model.model_validate(body)

        async def reject():
            if handler_raises:
                raise RuntimeError("test unhandled backend exception")
            return await serving._check_model(request)

        result = await serving._with_kv_transfer_rejection_cleanup(reject(), request, raw_request)
        return JSONResponse(result.model_dump(), status_code=result.error.code)

    async def send_p(request):
        producer_ids.append(json.loads(request.content)["kv_transfer_params"]["transfer_id"])
        await finish_p.wait()
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.ASGITransport(
                app=backend, raise_app_exceptions=False)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            prompt = {"prompt": [13]} if endpoint == ENDPOINT else {"messages": [{"role": "user", "content": "hello"}]}
            response = await router.post(endpoint, json={"model": "missing", **prompt})
            assert response.status_code == (500 if handler_raises else 404)
            if not handler_raises:
                assert response.json()["error"]["param"] == "model"
            assert protocol.KV_CLEANUP_HEADER not in response.headers
            assert len(app.state.kv_release_tasks) == int(notify_fails)
            finish_p.set()
            await asyncio.gather(*app.state.prefill_tasks, *app.state.kv_release_tasks)
            assert len(producer_ids) == 1
            assert native_ids == ([] if notify_fails else producer_ids)
            assert fallback_ids == (producer_ids if notify_fails else [])

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_cleanup_receipt_is_scoped_to_one_request():
    backend = FastAPI()
    launcher = NS(init_entrypoints_middleware=lambda *args: None)
    submitted, other_returned = asyncio.Event(), asyncio.Event()

    class Engine:
        async def notify_kv_transfer_request_rejected(self, request_id, kv_transfer_params):
            pass

    mooncake_rejection_receipt.install(launcher, Engine)
    launcher.init_entrypoints_middleware(None, backend, ("generate",))

    @backend.post(ENDPOINT)
    async def reject(request: Request):
        transfer_id = request.headers[protocol.KV_CLEANUP_HEADER]
        if transfer_id == "xfer-a":
            await asyncio.create_task(Engine().notify_kv_transfer_request_rejected(
                "a", {"do_remote_prefill": True, "transfer_id": transfer_id},
            ))
            submitted.set()
            await other_returned.wait()
        else:
            await submitted.wait()
        return JSONResponse({}, status_code=404)

    async def run():
        async with httpx.AsyncClient(base_url="http://d", transport=httpx.ASGITransport(app=backend)) as d:
            first = asyncio.create_task(d.post(ENDPOINT, headers={protocol.KV_CLEANUP_HEADER: "xfer-a"}))
            try:
                other = await d.post(ENDPOINT, headers={protocol.KV_CLEANUP_HEADER: "xfer-b"})
                assert protocol.KV_CLEANUP_HEADER not in other.headers
            finally:
                other_returned.set()
            assert (await first).headers[protocol.KV_CLEANUP_HEADER] == "xfer-a"

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("max_tokens,prompt_length,prefill_limit,status", [
    (257, 2, 128, 400), (160, 2, 128, 200), (2, 2, 128, 200),
    (2, 128, 128, 400), (2, 256, 512, 400),
])
def test_prefill_and_decode_context_are_validated_separately(
    completion_request, max_tokens, prompt_length, prefill_limit, status,
):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    prompt = [13, 14] if prompt_length == 2 else [13] * prompt_length
    sampled, continued, releases = [], [], []

    class Completion:
        enable_force_include_usage = False
        engine_client = NS(vllm_config=NS(use_v2_model_runner=True, kv_transfer_config=NS(
            kv_connector="HcuLayerSplitMooncakeConnector", kv_role="kv_producer",
        )))

        async def create_completion(self, request):
            if request.max_tokens > prefill_limit or len(request.prompt) >= prefill_limit:
                return NS(status=400, body={"error": {"param": "prompt", "code": 400}})
            sampled.append(request.to_sampling_params(request.max_tokens).max_tokens)
            body = prefill_reply(prompt).json()
            if max_tokens == 2 and prompt_length == 2:
                body["kv_transfer_params"][protocol.FIRST_TOKEN_KEY]["terminal"] = True
                body["choices"][0]["finish_reason"] = "stop"
            return NS(status=200, body=body)

        async def completion_stream_generator(self, *args):
            pytest.fail("P must return a nonstreaming completion")
            yield

    class OutputProcessor:
        def add_request(self, request):
            pytest.fail("Unexpected output processor request")

    frontend.install(Completion, OutputProcessor, lambda *args: 1, completion_request)

    async def send_p(request):
        body = json.loads(request.content)
        assert body["max_tokens"] == 1
        defaults = dict(n=1, stop=None, echo=False, logprobs=None, prompt_logprobs=None,
                        return_weight_versions=False, min_tokens=0)
        response = await Completion().create_completion(completion_request(**{**defaults, **body}))
        return httpx.Response(response.status, json=response.body)

    def send_d(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "dsv41", "max_model_len": 256}]})
        body = json.loads(request.content)
        params = body["kv_transfer_params"]
        if params[protocol.FIRST_TOKEN_KEY].get("release_only"):
            releases.append(params["transfer_id"])
            return httpx.Response(200, json={})
        continued.append(body["max_tokens"])
        chunk = {"choices": [{"text": "B"}], protocol.FIRST_TOKEN_KEY: HANDOFF}
        return httpx.Response(200, text=proxy._sse(chunk) + "data: [DONE]\n\n")

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d, decode_limit=None)
            response = await router.post(ENDPOINT, json={**REQUEST, "max_tokens": max_tokens, "prompt": prompt})
            assert response.status_code == status
            if status == 400:
                assert response.json()["error"]["param"] == ("max_tokens" if max_tokens > 256 else "prompt")
                assert sampled == ([1] if prompt_length == 256 else [])
            else:
                assert sampled == [1]
                first = frame(response.text.split("\n\n")[0])
                assert first["choices"][0]["finish_reason"] == ("stop" if max_tokens == 2 else None)
            await asyncio.gather(*app.state.kv_release_tasks)
            assert continued == ([160] if max_tokens == 160 else [])
            assert len(releases) == int(prompt_length == 256)
            assert not app.state.kv_release_tasks

    asyncio.run(run())


@pytest.mark.parametrize("truncate,count,status", [(-1, 80, 200), (100, 2, 400)])
def test_first_token_uses_decode_truncation_before_prefill(truncate, count, status):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    prompt = list(range(count))
    sampled, releases = [], []

    class RequestModel(CompletionRequest):
        pass

    class Completion:
        model_config = NS(max_model_len=128)
        enable_force_include_usage = False
        engine_client = NS(vllm_config=NS(use_v2_model_runner=True, kv_transfer_config=NS(
            kv_connector="HcuLayerSplitMooncakeConnector", kv_role="kv_producer",
        )))

        def create_error_response(self, message, param=None):
            return httpx.Response(400, json={"error": {"param": param, "message": str(message)}})

        def _extract_prompt_len(self, inputs):
            return len(inputs["prompt_token_ids"])

        async def render_completion_request(self, request):
            params = request.build_tok_params(self.model_config)
            return [params.apply_post_tokenization(None, {"prompt_token_ids": request.prompt})]

        async def create_completion(self, request):
            rendered = await self.render_completion_request(request)
            if isinstance(rendered, httpx.Response):
                return rendered
            assert request.max_tokens == 1
            sampled.append(rendered[0]["prompt_token_ids"])
            return prefill_reply(sampled[-1])

        async def completion_stream_generator(self, *args):
            pytest.fail("P must respond with a single completion")
            yield

    class OutputProcessor:
        def add_request(self, request):
            pytest.fail("Unexpected real generation")

    frontend.install(Completion, OutputProcessor, lambda *args: 1, RequestModel)

    async def send_p(request):
        body = json.loads(request.content)
        assert body["prompt"] == prompt and body["truncate_prompt_tokens"] == truncate
        return await Completion().create_completion(RequestModel.model_validate(body))

    def send_d(request):
        body = json.loads(request.content)
        params = body["kv_transfer_params"]
        assert params[protocol.FIRST_TOKEN_KEY]["release_only"]
        releases.append(params["transfer_id"])
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d, decode_limit=64)
            response = await router.post(ENDPOINT, json={
                **REQUEST, "max_tokens": 1, "prompt": prompt, "truncate_prompt_tokens": truncate,
                "truncation_side": "left",
            })
            await asyncio.gather(*app.state.kv_release_tasks)
            assert response.status_code == status
            if status == 400:
                assert response.json()["error"]["param"] == "truncate_prompt_tokens"
                assert not sampled and not releases
            else:
                assert sampled == [prompt[-63:]] and len(releases) == 1
                first = frame(response.text.split("\n\n")[0])
                assert first["choices"][0]["prompt_token_ids"] == prompt[-63:]

    asyncio.run(run())


@pytest.mark.parametrize("model,budget,status", [
    ("missing", 1, 404), ("missing", 2, 404), ("adapter", 1, 200),
    ("runtime-adapter", 2, 200), (None, 1, 200), ("", 1, 200),
])
def test_first_token_checks_decode_model_or_adapter_before_prefill(model, budget, status):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    calls = []

    def send_p(request):
        calls.append(("prefill", json.loads(request.content).get("model")))
        return prefill_reply()

    def send_d(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "dsv41", "max_model_len": 256}, {"id": "adapter", "parent": "dsv41"},
            ]})
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            calls.append(("validate", body["model"]))
            if model in ("runtime-adapter", "adapter"):
                return httpx.Response(200, json={"max_model_len": 256, "tokens": [5], "count": 1})
            return httpx.Response(404, json={"error": {"param": "model", "message": "Model missing on D"}})
        if body["kv_transfer_params"][protocol.FIRST_TOKEN_KEY].get("release_only"):
            return httpx.Response(200, json={})
        calls.append(("decode", body["model"]))
        chunk = {"choices": [{"text": "B"}], protocol.FIRST_TOKEN_KEY: HANDOFF}
        return httpx.Response(200, text=proxy._sse(chunk) + "data: [DONE]\n\n")

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d, decode_limit=None)
            response = await router.post(ENDPOINT, json={**REQUEST, "model": model, "max_tokens": budget})
            await asyncio.gather(*app.state.kv_release_tasks)
            assert response.status_code == status
            if status == 404:
                assert response.json()["error"]["param"] == "model"
                assert calls == [("validate", model)]
            elif model == "adapter":
                assert calls == [("validate", model), ("prefill", model)]
            elif model == "runtime-adapter":
                assert calls == [("validate", model), ("prefill", model), ("decode", model)]
            else:
                assert calls == [("prefill", model)]

    asyncio.run(run())


@pytest.mark.parametrize("stream,flag,side", [(False, "1", "left"), (True, "0", "right")])
@pytest.mark.parametrize("truncate,status", [(-1, 200), (100, 400)])
def test_legacy_truncation_uses_native_decode_tokens(monkeypatch, stream, flag, side, truncate, status):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
    from vllm.renderers.online_renderer import OnlineRenderer
    from hcu_vllm_das import mooncake_legacy_prompt

    monkeypatch.setenv(protocol.FLAG, flag)
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    backend = FastAPI()
    backend.state.args = NS(log_error_stack=False)
    init_exception_handler(backend)
    mooncake_legacy_prompt.attach_routes(backend)
    seen = {}
    data = {**REQUEST, "prompt": list(range(80)), "stream": stream, "stream_options": None,
            "truncate_prompt_tokens": truncate, "truncation_side": side}

    def render(request, limit):
        tok = request.build_tok_params(NS(max_model_len=limit))
        return tok.apply_post_tokenization(None, {"type": "token", "prompt_token_ids": request.prompt})

    class Renderer:
        create_error_response = OnlineRenderer.create_error_response

        async def render_completion(self, request):
            return [render(request, 64)]

        async def render_chat(self, request):
            raise AssertionError("Unexpected chat request")

        async def render_completion_request(self, request):
            return await self.render_completion(request)

    mooncake_legacy_prompt.install_render_checks(Renderer)
    renderer = backend.state.openai_serving_completion = Renderer()

    @backend.post(ENDPOINT)
    async def decode(raw: Request):
        request = CompletionRequest.model_validate(await raw.json())
        result = await renderer.render_completion_request(request)
        if isinstance(result, ErrorResponse):
            return JSONResponse(result.model_dump(), status_code=result.error.code)
        seen["d"] = result[0]["prompt_token_ids"]
        return {"ok": True}

    def prefill(raw):
        request = CompletionRequest.model_validate_json(raw.content)
        assert request.max_tokens == 1 and request.truncate_prompt_tokens is None
        assert not request.add_special_tokens
        seen["p"] = render(request, 128)["prompt_token_ids"]
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(prefill)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.ASGITransport(app=backend)) as d,
            httpx.AsyncClient(base_url="http://r", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json=data)
            await asyncio.gather(*app.state.prefill_tasks)
            assert response.status_code == status
            if status == 400:
                assert not seen and response.json()["error"]["param"] == "truncate_prompt_tokens"
                return
            native_ids = render(CompletionRequest.model_validate(data), 64)["prompt_token_ids"]
            assert native_ids == (list(range(17, 80)) if side == "left" else list(range(63)))
            assert seen == {"p": native_ids, "d": native_ids}
            different = await d.post(ENDPOINT, json={**data, "prompt": [99], "kv_transfer_params": {
                "do_remote_prefill": True, protocol.PROMPT_DIGEST_KEY: protocol.prompt_digest(native_ids),
            }})
            assert different.status_code == 400

    asyncio.run(run())


def test_truncated_legacy_chat_uses_rendered_ids_and_rejects_multimodal_before_dispatch():
    pytest.importorskip("vllm")
    from vllm.renderers.online_renderer import OnlineRenderer
    from hcu_vllm_das import mooncake_legacy_prompt

    router_app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    backend = FastAPI()
    mooncake_legacy_prompt.attach_routes(backend)
    reserved = []

    class Chat:
        create_error_response = OnlineRenderer.create_error_response

        async def render_chat_request(self, request):
            return [], [{"type": self.kind, "prompt_token_ids": [1, 2, 3]}]

    chat = backend.state.openai_serving_chat = Chat()

    @backend.post("/v1/chat/completions")
    async def decode(raw: Request):
        data = await raw.json()
        assert data["messages"] and data["kv_transfer_params"][protocol.PROMPT_DIGEST_KEY] == protocol.prompt_digest([1, 2, 3])
        return {"choices": []}

    def prefill(raw):
        assert raw.url.path == ENDPOINT
        reserved.append(json.loads(raw.content)["prompt"])
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(prefill)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.ASGITransport(app=backend)) as d,
            httpx.AsyncClient(base_url="http://r", transport=httpx.ASGITransport(app=router_app)) as router,
        ):
            wire_router(router_app, p, d)
            for chat.kind, status in (("token", 200), ("multimodal", 400)):
                response = await router.post("/v1/chat/completions", json={
                    "messages": [{"role": "user", "content": "hello"}], "truncate_prompt_tokens": -1,
                })
                assert response.status_code == status
                await asyncio.gather(*router_app.state.prefill_tasks)
            assert reserved == [[1, 2, 3]]

    asyncio.run(run())


def test_disconnect_during_legacy_prompt_render_cancels_before_kv_allocation():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]

    async def run():
        entered, closed = asyncio.Event(), asyncio.Event()
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": json.dumps({
            "prompt": [1, 2], "truncate_prompt_tokens": -1,
        }).encode()})

        async def render(raw):
            assert raw.url.path == ENDPOINT + "/mooncake-prompt"
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        def unexpected(_):
            pytest.fail("Dispatch or client response after disconnect")

        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(unexpected)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(render)) as d,
        ):
            wire_router(app, p, d)
            scope = {"type": "http", "method": "POST", "path": ENDPOINT, "query_string": b"",
                     "headers": [(b"content-type", b"application/json")]}
            request = asyncio.create_task(app(scope, incoming.get, unexpected))
            await entered.wait()
            incoming.put_nowait({"type": "http.disconnect"})
            await request
            assert closed.is_set() and not app.state.prefill_tasks and not app.state.kv_release_tasks

    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize("rank,width", [(0, 1), (1, 2)])
def test_legacy_restart_rejects_stale_producer_before_allocation(rank, width):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    p_app = FastAPI()
    transfer = NS(engine_id="old", is_kv_producer=True)
    p_app.state.vllm_config = NS(kv_transfer_config=transfer, parallel_config=NS(data_parallel_size=width))
    p_app.add_middleware(mooncake_rejection_receipt.ProducerIdentityMiddleware)
    allocated, pulls, releases = [], [], []

    @p_app.post(ENDPOINT)
    async def reserve(raw: Request):
        body = await raw.json()
        allocated.append(body["kv_transfer_params"]["transfer_id"])
        return {}

    class RestartOnPost(httpx.ASGITransport):
        async def handle_async_request(self, request):
            transfer.engine_id = "new"
            return await super().handle_async_request(request)

    async def run():
        first = True

        async def decode(raw):
            params = json.loads(raw.content)["kv_transfer_params"]
            if protocol.FIRST_TOKEN_KEY in params:
                releases.append(params["transfer_id"])
            else:
                pulls.append(params["remote_engine_id"])
                if first:
                    await asyncio.Event().wait()
            return httpx.Response(200, json={})

        async with (
            httpx.AsyncClient(base_url="http://p", transport=RestartOnPost(app=p_app)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(decode)) as d,
            httpx.AsyncClient(base_url="http://r", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            prefill = next(app.state.prefill_iterator)[0]
            app.state.prefill_iterator = cycle([(prefill, rank)])
            suffix = f"_dp{rank}" if width > 1 else ""
            data = {**REQUEST, "stream": False, "stream_options": None}
            prefill["dp_engine_id"] = {rank: "old" + suffix}
            response = await router.post(ENDPOINT, json=data)
            assert response.status_code == 409 and not allocated
            await asyncio.gather(*app.state.kv_release_tasks)
            assert not releases
            first = False
            prefill["dp_engine_id"] = {rank: "new" + suffix}
            assert (await router.post(ENDPOINT, json=data)).status_code == 200
            await asyncio.gather(*app.state.prefill_tasks)
            assert len(allocated) == 1 and pulls[-1] == "new" + suffix

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_decode_adapter_unload_and_reload_with_cached_catalog():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    probes, samples, catalogs = [], [], []

    async def run():
        loaded = True

        def prefill(request):
            samples.append(json.loads(request.content)["model"])
            return prefill_reply()

        def decode(request):
            if request.url.path == "/v1/models":
                catalogs.append(1)
                return httpx.Response(200, json={"data": [
                    {"id": "base", "max_model_len": 64},
                    {"id": "adapter", "max_model_len": 64, "parent": "base"},
                ]})
            if request.url.path == "/tokenize":
                probes.append(loaded)
                return httpx.Response(200, json={"max_model_len": 64}) if loaded else httpx.Response(
                    404, json={"error": {"param": "model"}})
            return httpx.Response(200, json={})

        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(prefill)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(decode)) as d,
            httpx.AsyncClient(base_url="http://r", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d, decode_limit=None)
            for loaded in (True, False, True):
                response = await router.post(ENDPOINT, json={**REQUEST, "model": "adapter", "max_tokens": 1})
                assert response.status_code == (200 if loaded else 404)
                await asyncio.gather(*app.state.kv_release_tasks)
            assert catalogs == [1] and probes == [True, False, True] and samples == ["adapter", "adapter"]

    asyncio.run(run())


@pytest.mark.parametrize("prompt", [[13.0, 14.0], ["13", "14"], [[13], [14]]])
def test_prompt_count_matches_native_integer_union(prompt):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    normalized = CompletionRequest(prompt=prompt).prompt
    fanout = runpy.run_path(str(ROUTER_SCRIPT))["pd_fanout_field"](ENDPOINT, {"prompt": prompt})
    assert fanout == (None if isinstance(normalized[0], int) else "prompt")


def test_first_token_router_preserves_prefill_404_before_streaming():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    error = {"error": {"message": "Model missing-model does not exist", "code": 404}}

    def send_p(request):
        assert json.loads(request.content)["model"] == "missing-model"
        return httpx.Response(404, json=error)

    def send_d(_):
        pytest.fail("D must not receive a rejected P request")

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            app.state.decode_clients[0]["model_contexts"] = ({"missing-model": 262144}, float("inf"))
            response = await router.post(ENDPOINT, json={**REQUEST, "model": "missing-model"})
            assert response.status_code == 404
            assert response.headers["content-type"] == "application/json"
            assert response.json() == error
            assert not app.state.kv_release_tasks

    asyncio.run(run())


@pytest.mark.parametrize("status", [307, 308])
@pytest.mark.parametrize("seeded", [False, True])
def test_router_rejects_prefill_redirects_in_both_paths(status, seeded):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    calls = []

    def send_p(request):
        calls.append(request.url.path)
        return httpx.Response(status, headers={"Location": "/unexpected-generation-target"})

    async def send_d(request):
        params = json.loads(request.content)["kv_transfer_params"]
        if params.get(protocol.FIRST_TOKEN_KEY, {}).get("release_only"):
            return httpx.Response(200, json={})
        assert not seeded
        await asyncio.Event().wait()

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p), follow_redirects=True) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={**REQUEST, "stream": seeded, "stream_options": None})
            assert response.status_code == 502 and "redirect" in response.json()["error"]["message"]
            await asyncio.gather(*app.state.kv_release_tasks)
            assert calls == [ENDPOINT]

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_decode_discovery_shares_one_failure_and_retries_after_recovery():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    fetch_started, finish_fetch = asyncio.Event(), asyncio.Event()
    fetches, prefill_requests = [], []

    def send_p(request):
        prefill_requests.append(request)
        return prefill_reply()

    async def send_d(request):
        if request.url.path == "/v1/models":
            fetches.append(request)
            if len(fetches) == 1:
                fetch_started.set()
                await finish_fetch.wait()
                return httpx.Response(503)
            return httpx.Response(200, json={"data": [{"id": "dsv41", "max_model_len": 128}]})
        params = json.loads(request.content)["kv_transfer_params"]
        assert params[protocol.FIRST_TOKEN_KEY]["release_only"]
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d, decode_limit=None)
            data = {**REQUEST, "max_tokens": 1}
            requests = [asyncio.create_task(router.post(ENDPOINT, json=data)) for _ in range(6)]
            try:
                await fetch_started.wait()
                while app.state.decode_clients[0].get("model_context_waiters") != 6:
                    await asyncio.sleep(0.01)
                assert len(fetches) == 1
                finish_fetch.set()
                assert all(response.status_code == 502 for response in await asyncio.gather(*requests))
                assert len(fetches) == 1 and not prefill_requests
                assert "model_context_query" not in app.state.decode_clients[0]
                assert (await router.post(ENDPOINT, json=data)).status_code == 200
                assert len(fetches) == 2 and len(prefill_requests) == 1
                await asyncio.gather(*app.state.kv_release_tasks)
            finally:
                finish_fetch.set()
                for task in requests:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*requests, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("stage,finish_after_disconnect", [
    ("prefill", True), ("prefill", False), ("decode_metadata", False),
])
def test_first_token_router_disconnects_before_first_token(stage, finish_after_disconnect):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]

    async def run():
        prefill_started = asyncio.Event()
        finish_prefill = asyncio.Event()
        prefill_cancelled = asyncio.Event()
        decode_requests = []
        receive_queue = asyncio.Queue()
        receive_queue.put_nowait({"type": "http.request", "body": json.dumps(REQUEST).encode()})
        sent = []

        async def send_p(_):
            assert stage == "prefill"
            prefill_started.set()
            try:
                await finish_prefill.wait()
            except asyncio.CancelledError:
                prefill_cancelled.set()
                raise
            return prefill_reply()

        async def send_d(request):
            if request.url.path == "/v1/models":
                assert stage == "decode_metadata"
                prefill_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    prefill_cancelled.set()
            decode_requests.append(json.loads(request.content))
            return httpx.Response(200, json={})

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "method": "POST", "scheme": "http", "path": ENDPOINT, "query_string": b"",
                 "headers": [(b"content-type", b"application/json")]}
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
        ):
            wire_router(app, p, d, decode_limit=None if stage == "decode_metadata" else 262144)
            app.state.kv_cleanup_timeout = 1 if finish_after_disconnect else 0.05
            request = asyncio.create_task(app(scope, receive_queue.get, send))
            await asyncio.wait_for(prefill_started.wait(), timeout=2)
            receive_queue.put_nowait({"type": "http.disconnect"})
            try:
                await asyncio.wait_for(request, timeout=2)
                assert not sent and not decode_requests
                assert len(app.state.kv_release_tasks) == int(stage == "prefill")
            finally:
                if finish_after_disconnect:
                    finish_prefill.set()
                await asyncio.wait_for(asyncio.gather(*app.state.kv_release_tasks), timeout=2)
            assert not app.state.kv_release_tasks
            assert prefill_cancelled.is_set() is not finish_after_disconnect
            if finish_after_disconnect:
                assert len(decode_requests) == 1
                assert decode_requests[0]["kv_transfer_params"][protocol.FIRST_TOKEN_KEY]["release_only"]
            else:
                assert not decode_requests

    asyncio.run(run())


@pytest.mark.parametrize("scenario,status", [("connect", 502), ("reject", 401), ("gateway", 504)])
@pytest.mark.parametrize("disconnect", [False, True])
def test_seeded_cleanup_distinguishes_prefill_delivery_and_rejection(scenario, status, disconnect):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    reserved, releases = set(), []
    prefill_started, finish_prefill = asyncio.Event(), asyncio.Event()

    async def send_p(request):
        params = json.loads(request.content)["kv_transfer_params"]
        if disconnect:
            prefill_started.set()
            await finish_prefill.wait()
        if scenario == "connect":
            raise httpx.ConnectError("connection refused", request=request)
        if scenario == "gateway":
            reserved.add(params["transfer_id"])
        return httpx.Response(status, json={"error": {"message": scenario}})

    def send_d(request):
        params = json.loads(request.content)["kv_transfer_params"]
        assert params[protocol.FIRST_TOKEN_KEY]["release_only"] is True
        releases.append(params["transfer_id"])
        reserved.remove(params["transfer_id"])
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            if disconnect:
                received = asyncio.Queue()
                received.put_nowait({"type": "http.request", "body": json.dumps(REQUEST).encode()})
                sent = []

                async def send(message):
                    sent.append(message)

                scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                         "method": "POST", "scheme": "http", "path": ENDPOINT, "query_string": b"",
                         "headers": [(b"content-type", b"application/json")]}
                task = asyncio.create_task(app(scope, received.get, send))
                await prefill_started.wait()
                received.put_nowait({"type": "http.disconnect"})
                try:
                    await task
                    assert not sent
                finally:
                    finish_prefill.set()
            else:
                response = await router.post(ENDPOINT, json=REQUEST)
                assert response.status_code == status
            await asyncio.gather(*app.state.kv_release_tasks)
            assert len(releases) == int(scenario == "gateway") and not reserved

    asyncio.run(asyncio.wait_for(run(), timeout=4))


def test_first_token_router_returns_502_and_releases_kv_for_missing_handoff():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    prefill_body = prefill_reply().json()
    prefill_body.pop("kv_transfer_params")
    decode_requests = []

    def send_d(request):
        decode_requests.append(json.loads(request.content))
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json=prefill_body))) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json=REQUEST)
            assert response.status_code == 502 and response.headers["content-type"] == "application/json"
            assert response.json()["error"]["code"] == 502
            await asyncio.gather(*app.state.kv_release_tasks)
            assert len(decode_requests) == 1
            assert decode_requests[0]["kv_transfer_params"][protocol.FIRST_TOKEN_KEY]["release_only"]

    asyncio.run(run())


def test_router_routes_stream_option_coercion_to_native_path():
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    options = {"include_usage": "false"}

    def send_d(request):
        body = json.loads(request.content)
        assert protocol.FIRST_TOKEN_KEY not in body["kv_transfer_params"]
        assert body["stream_options"] == options
        assert TypeAdapter(bool).validate_python(body["stream_options"]["include_usage"]) is False
        output = {"choices": [{"token_ids": [17], "finish_reason": "length"}]}
        return httpx.Response(200, text=proxy._sse(output) + "data: [DONE]\n\n",
                              headers={"Content-Type": "text/event-stream"})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(lambda _: prefill_reply())) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={**REQUEST, "max_tokens": 1, "stream_options": options})
            assert response.status_code == 200
            event, end, _ = response.text.split("\n\n")
            assert "usage" not in frame(event) and end == "data: [DONE]"
            await asyncio.gather(*app.state.prefill_tasks)

    asyncio.run(run())


@pytest.mark.parametrize("endpoint, stream, options, message", [
    (ENDPOINT, True, {"include_usage": "not-a-bool"}, "stream_options.include_usage"),
    ("/v1/chat/completions", True, {"continuous_usage_stats": {}}, "stream_options.continuous_usage_stats"),
    (ENDPOINT, True, [], "stream_options"),
    (ENDPOINT, False, {"include_usage": True}, "`stream=True`"),
])
def test_invalid_stream_options_are_rejected_before_dispatch(endpoint, stream, options, message):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]

    def unexpected_dispatch(request):
        pytest.fail(f"Invalid stream_options reached {request.url.host}")

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(unexpected_dispatch)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(unexpected_dispatch)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(endpoint, json={
                **REQUEST, "max_tokens": 1, "stream": stream, "stream_options": options,
            })
            assert response.status_code == 400
            assert response.json()["error"]["param"] == "stream_options"
            assert message in response.json()["error"]["message"]
            assert not app.state.prefill_tasks and not app.state.kv_release_tasks

    asyncio.run(run())


@pytest.mark.parametrize("min_tokens, status", [("1", 200), ("2", 200), ("2.0", 200), ("invalid", 400)])
def test_router_routes_nonnumeric_min_tokens_to_native_validation(min_tokens, status):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    prefill_minimums = []

    def send_p(request):
        body = json.loads(request.content)
        assert body["max_tokens"] == 1
        prefill_minimums.append(body["min_tokens"])
        if min_tokens == "invalid":
            return httpx.Response(400, json={"error": {"message": "Invalid min_tokens"}})
        return prefill_reply()

    def send_d(request):
        body = json.loads(request.content)
        assert body["min_tokens"] == min_tokens
        assert protocol.FIRST_TOKEN_KEY not in body["kv_transfer_params"]
        try:
            minimum = TypeAdapter(int).validate_python(body["min_tokens"])
        except ValidationError:
            return httpx.Response(400, json={"error": {"message": "Invalid min_tokens"}})
        assert 1 <= minimum <= body["max_tokens"] == 4
        return httpx.Response(200, text="data: [DONE]\n\n", headers={"Content-Type": "text/event-stream"})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json={**REQUEST, "max_tokens": 4, "min_tokens": min_tokens})
            assert response.status_code == status
            if status == 400:
                assert response.json()["error"]["message"] == "Invalid min_tokens"
            await asyncio.gather(*app.state.prefill_tasks, *app.state.kv_release_tasks, return_exceptions=True)
            assert prefill_minimums == [1 if min_tokens in ("2", "2.0") else min_tokens]

    asyncio.run(run())


@pytest.mark.parametrize("release_completes", [True, False])
@pytest.mark.parametrize("legacy", [False, True])
def test_router_drains_kv_release_before_closing_clients(monkeypatch, release_completes, legacy):
    router = runpy.run_path(str(ROUTER_SCRIPT), init_globals={
        "global_args": NS(prefill=[("http://p:8080", 8998)], decode=["http://d:8081"]),
    })
    app = router["app"]
    monkeypatch.setitem(router["lifespan"].__wrapped__.__globals__, "KV_RELEASE_SHUTDOWN_TIMEOUT", 0.2)
    async_client = httpx.AsyncClient

    async def run():
        prefill_started = asyncio.Event()
        finish_prefill = asyncio.Event()
        release_started = asyncio.Event()
        finish_release = asyncio.Event()
        released = asyncio.Event()
        clients = []

        async def upstream(request):
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/query":
                return httpx.Response(200, json={"0": {"engine_id": "p-engine"}})
            if request.url.host == "p":
                if legacy:
                    prefill_started.set()
                    await finish_prefill.wait()
                return prefill_reply()
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "dsv41", "max_model_len": 262144}]})
            params = json.loads(request.content)["kv_transfer_params"]
            if legacy and protocol.FIRST_TOKEN_KEY not in params:
                await prefill_started.wait()
                return httpx.Response(400, json={"error": "Decode rejected the request"})
            handoff = params[protocol.FIRST_TOKEN_KEY]
            assert handoff["release_only"] is True
            release_started.set()
            try:
                await finish_release.wait()
                released.set()
                return httpx.Response(200, json={})
            finally:
                assert all(not client.is_closed for client in clients)

        def backend_client(**kwargs):
            client = async_client(transport=httpx.MockTransport(upstream), **kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", backend_client)
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app.state.ready.wait(), timeout=2)
            async with async_client(base_url="http://router", transport=httpx.ASGITransport(app=app)) as client:
                request = {**REQUEST, "max_tokens": 1}
                if legacy:
                    request.update(min_tokens="1")
                response = await client.post(ENDPOINT, json=request)
                assert response.status_code == (400 if legacy else 200)
            if legacy:
                assert not release_started.is_set()
                asyncio.get_running_loop().call_later(0.01, finish_prefill.set)
            else:
                await asyncio.wait_for(release_started.wait(), timeout=2)
            task, = app.state.kv_release_tasks
            if release_completes:
                asyncio.get_running_loop().call_later(0.02, finish_release.set)

        assert release_started.is_set() and released.is_set() == release_completes
        assert task.cancelled() == (not release_completes)
        assert task.done() and not app.state.kv_release_tasks
        assert all(client.is_closed for client in clients)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("phase", ["discovery", "request"])
@pytest.mark.parametrize("fail", [False, True])
def test_router_owns_prefill_tasks_until_completion_or_shutdown(monkeypatch, caplog, phase, fail):
    router = runpy.run_path(str(ROUTER_SCRIPT), init_globals={
        "global_args": NS(prefill=[("http://p:8080", 8998)], decode=["http://d:8081"]),
    })
    app = router["app"]
    async_client = httpx.AsyncClient

    async def run():
        started = asyncio.Event()
        finish = asyncio.Event()
        cancelled = asyncio.Event()
        clients = []

        async def upstream(request):
            if request.url.host == "d" or request.url.path == "/health":
                return httpx.Response(200, json={})
            if phase == "request" and request.url.path == "/query":
                return httpx.Response(200, json={"0": {"engine_id": "p-engine"}})
            assert request.url.path == ("/query" if phase == "discovery" else ENDPOINT)
            started.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                assert all(not client.is_closed for client in clients)
                cancelled.set()
                raise
            raise RuntimeError("prefill test failure")

        def backend_client(**kwargs):
            client = async_client(transport=httpx.MockTransport(upstream), **kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", backend_client)
        async with app.router.lifespan_context(app):
            if phase == "request":
                await asyncio.wait_for(app.state.ready.wait(), timeout=2)
                async with async_client(base_url="http://router", transport=httpx.ASGITransport(app=app)) as client:
                    response = await client.post(ENDPOINT, json={
                        **REQUEST, "stream": False, "stream_options": None,
                    })
                    assert response.status_code == 200
            await asyncio.wait_for(started.wait(), timeout=2)
            task, = app.state.prefill_tasks
            assert not task.done()
            if fail:
                finish.set()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)
                assert not app.state.prefill_tasks

        assert cancelled.is_set() == (not fail)
        assert task.done() and not app.state.prefill_tasks
        assert all(client.is_closed for client in clients)
        errors = [record for record in caplog.records if record.exc_info]
        if fail:
            record, = errors
            assert record.getMessage() == f"{task.get_name()} failed"
            assert str(record.exc_info[1]) == "prefill test failure"
        else:
            assert not errors

    asyncio.run(run())


def test_prefiller_discovery_retries_bootstrap_after_health_succeeds():
    discover = runpy.run_path(str(ROUTER_SCRIPT))["get_prefiller_info"]
    calls = []
    outcomes = iter((503, "connection error", "invalid json", "missing engine", "rank gap", "empty", "ready"))

    def send(request):
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200)
        assert request.url.path == "/query"
        outcome = next(outcomes)
        if outcome == "connection error":
            raise httpx.ConnectError("bootstrap connection failed", request=request)
        if outcome == "invalid json":
            return httpx.Response(200, text="temporary bootstrap response")
        if outcome == "missing engine":
            return httpx.Response(200, json={"0": {"engine_id": "partial"}, "1": {}})
        if outcome == "rank gap":
            return httpx.Response(200, json={"1": {"engine_id": "partial"}})
        if outcome == "empty":
            return httpx.Response(200, json={})
        if outcome == "ready":
            return httpx.Response(200, json={"0": {"engine_id": "p-engine"}})
        return httpx.Response(outcome)

    async def run():
        async with httpx.AsyncClient(base_url="http://p:8080", transport=httpx.MockTransport(send)) as client:
            prefill, _ = install_router_clients(client, None)
            prefill.update(url="http://p:8080", dp_engine_id={})
            ready = asyncio.Event()
            await asyncio.wait_for(discover([prefill], ready), timeout=9)
            assert ready.is_set()
            assert prefill["dp_engine_id"] == {0: "p-engine"}
            assert prefill["dp_size"] == 1
            assert calls == ["/health", "/query"] * 7

    asyncio.run(run())


@pytest.mark.parametrize("restart_before_post", [False, True])
def test_prefill_restart_refreshes_new_requests_and_pins_in_flight_release(monkeypatch, restart_before_post):
    router = runpy.run_path(str(ROUTER_SCRIPT), init_globals={
        "global_args": NS(prefill=[("http://p:8080", 8998)], decode=["http://d:8081"]),
    })
    app = router["app"]
    monkeypatch.setitem(router["refresh_prefill_engines"].__globals__, "PREFILL_REFRESH_INTERVAL", 0.01)
    async_client = httpx.AsyncClient
    old_started, finish_old = asyncio.Event(), asyncio.Event()
    ids, forwarded, releases = [], {}, []
    engine_id = "old"

    async def upstream(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/query":
            return httpx.Response(200, json={"0": {"engine_id": engine_id}})
        if request.url.path == "/v1/models":
            if restart_before_post and engine_id == "old":
                old_started.set()
                await finish_old.wait()
            return httpx.Response(200, json={"data": [{"id": "dsv41", "max_model_len": 262144}]})
        params = json.loads(request.content)["kv_transfer_params"]
        transfer_id = params["transfer_id"]
        if request.url.host == "p":
            ids.append(transfer_id)
            request_engine_id = engine_id
            if len(ids) == 1 and not restart_before_post:
                old_started.set()
                await finish_old.wait()
            return prefill_reply(engine_id=request_engine_id)
        remote_engine = params["remote_engine_id"]
        if params[protocol.FIRST_TOKEN_KEY].get("release_only"):
            releases.append((transfer_id, remote_engine))
            return httpx.Response(200, json={})
        forwarded[transfer_id] = remote_engine
        if transfer_id == ids[0]:
            return httpx.Response(503)
        chunk = {"choices": [{"text": "B"}], protocol.FIRST_TOKEN_KEY: HANDOFF}
        return httpx.Response(200, text=proxy._sse(chunk) + "data: [DONE]\n\n")

    def backend_client(**kwargs):
        return async_client(transport=httpx.MockTransport(upstream), **kwargs)

    async def run():
        nonlocal engine_id
        monkeypatch.setattr(httpx, "AsyncClient", backend_client)
        async with (
            app.router.lifespan_context(app),
            async_client(base_url="http://router", transport=httpx.ASGITransport(app=app)) as client,
        ):
            await app.state.ready.wait()
            old = asyncio.create_task(client.post(ENDPOINT, json=REQUEST))
            try:
                await old_started.wait()
                engine_id = "new"
                while app.state.prefill_clients[0]["dp_engine_id"] != {0: "new"}:
                    await asyncio.sleep(0.01)
                if restart_before_post:
                    assert not ids
                    finish_old.set()
                    await old
                assert (await client.post(ENDPOINT, json=REQUEST)).status_code == 200
            finally:
                finish_old.set()
                await old
            await asyncio.gather(*app.state.kv_release_tasks)
            first_engine = "new" if restart_before_post else "old"
            assert forwarded == {ids[0]: first_engine, ids[1]: "new"}
            assert releases == [(ids[0], first_engine)]

    asyncio.run(asyncio.wait_for(run(), timeout=4))


@pytest.mark.parametrize("endpoint", [ENDPOINT, "/v1/chat/completions"])
@pytest.mark.parametrize("payload", [b"{", b"[]", b"\xff"])
def test_router_rejects_invalid_json_before_dispatch(endpoint, payload):
    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]

    async def run():
        app.state.ready = asyncio.Event()
        app.state.ready.set()
        async with httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as client:
            response = await client.post(endpoint, content=payload, headers={"Content-Type": "application/json"})
            assert response.status_code == 400

    asyncio.run(run())


@pytest.mark.parametrize("status, event", [(200, "p_http_complete"), (503, "p_http_error")])
def test_prefill_probe_records_forwarded_request_id(monkeypatch, capsys, status, event):
    monkeypatch.setenv("PD_TTFT_PROBE", "1")
    send_prefill = runpy.run_path(str(ROUTER_SCRIPT))["send_request_to_service"]

    def send(request):
        assert request.headers["x-request-id"] == "router-id"
        return httpx.Response(status, json={"usage": {"prompt_tokens": 2}})

    async def run():
        async with httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send)) as client:
            await send_prefill({"client": client, "dp_engine_id": {0: "p-engine"}}, 0, ENDPOINT, REQUEST, "router-id")

    if status == 200:
        asyncio.run(run())
    else:
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(run())
    prefix, payload = capsys.readouterr().out.strip().split(" ", 1)
    trace = json.loads(payload)
    assert prefix == "PD_TTFT" and trace["event"] == event
    assert trace["request_id"] == "router-id" and trace["transfer_id"] == "xfer-router-id"


@pytest.mark.parametrize("key, authorized", [("valid", True), ("wrong", False)])
def test_smoke_readiness_uses_configured_model_api_key(monkeypatch, key, authorized):
    from urllib.error import HTTPError

    smoke = runpy.run_path(str(ROUTER_SCRIPT.with_name("smoke_dsv41_pd_first_token.py")))
    wait_for_url = smoke["wait_for_url"]
    url = "http://d/v1/models"
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", key)

    class ProbeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def probe(request, timeout):
        calls.append(request.get_header("Authorization"))
        assert request.full_url == url
        if calls[-1] != "Bearer valid":
            raise HTTPError(url, 401, "Unauthorized", {}, None)
        return ProbeResponse()

    monkeypatch.setattr(wait_for_url.__globals__["HTTP"], "open", probe)
    deadline = wait_for_url.__globals__["time"].monotonic() + 2
    if authorized:
        wait_for_url(url, deadline, [])
    else:
        with pytest.raises(RuntimeError, match="Authentication failed.*401.*OPENAI_API_KEY"):
            wait_for_url(url, deadline, [])
    assert calls == [f"Bearer {key}"]


@pytest.mark.parametrize("force_usage, include_usage", [(False, True), (True, True), (False, False)])
@pytest.mark.parametrize("terminal", [False, True])
def test_single_token_releases_prefill_without_running_decode(
    monkeypatch, force_usage, include_usage, terminal, completion_request,
):
    releases = []
    data = {**REQUEST, "max_tokens": 1}
    if force_usage or not include_usage:
        data.pop("stream_options")

    class Completion:
        engine_client = NS(vllm_config=None)
        enable_force_include_usage = force_usage

        async def create_completion(self, request):
            result = prefill_reply().json()
            result.update(system_fingerprint="prefill-fp", metrics={"prefill_time": 1.0})
            result["kv_transfer_params"][protocol.FIRST_TOKEN_KEY]["terminal"] = terminal
            if terminal:
                result["choices"][0]["finish_reason"] = "stop"
            return NS(**result)

        async def completion_stream_generator(self, *args):
            pytest.fail("P must provide a nonstreaming response")
            yield

    class OutputProcessor:
        def add_request(self, request):
            pytest.fail("Unexpected output request")

    monkeypatch.setattr(frontend, "validate_request", lambda *_: None)
    frontend.install(Completion, OutputProcessor, lambda *args: 1, completion_request)

    async def send_p(request):
        body = json.loads(request.content)
        assert "stream_options" not in body
        response = await Completion().create_completion(NS(**body))
        return httpx.Response(200, json=vars(response))

    def send_d(request):
        body = json.loads(request.content)
        release = body["kv_transfer_params"][protocol.FIRST_TOKEN_KEY]
        assert release["release_only"] is True
        assert not body["stream"] and body["max_tokens"] == 1
        releases.append(body["kv_transfer_params"]["transfer_id"])
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
        ):
            prefill, decode = install_router_clients(p, d)
            result = [item async for item in proxy.stream_first_token(
                prefill, 0, decode, ENDPOINT, data, "req")]
            first = frame(result[0])
            assert first["choices"][0]["token_ids"] == [17]
            assert first["choices"][0]["finish_reason"] == ("stop" if terminal else "length")
            assert first[protocol.FIRST_TOKEN_KEY] == HANDOFF
            assert ("usage" in first) == force_usage
            if include_usage:
                final = frame(result[1])
                assert final["usage"]["completion_tokens"] == 1
                assert final["system_fingerprint"] == "prefill-fp"
                assert final["metrics"] == {"prefill_time": 1.0}
                assert "system_fingerprint" not in first
            else:
                assert len(result) == 2
                assert first["system_fingerprint"] == "prefill-fp"
                assert "metrics" not in first
            assert result[-1] == "data: [DONE]\n\n"
            await asyncio.gather(*tuple(proxy._cleanup_tasks))
            assert releases == ([] if terminal else ["xfer-seeded-req"])

    asyncio.run(run())


@pytest.mark.parametrize(("prompt_len", "override_max_tokens", "force_usage"), [
    (127, None, False), (2, 1, False), (2, 1, True),
])
def test_decoder_budget_of_one_finishes_on_prefill_token(
    prompt_len, override_max_tokens, force_usage, completion_request,
):
    prompt = [13] * prompt_len
    requested = {**REQUEST, "prompt": prompt}
    if force_usage:
        requested.pop("stream_options")
    releases = []

    class Completion:
        model_config = NS(max_model_len=128)
        default_sampling_params = {}
        enable_force_include_usage = force_usage

        def _extract_prompt_len(self, engine_input):
            return len(engine_input)

        async def create_completion(self, request):
            pytest.fail("Expected the stream hook after Core creates the result iterator")

        async def completion_stream_generator(self, *args, **kwargs):
            pytest.fail("D must not run the native stream with a consumed budget")
            yield

    class OutputProcessor:
        def add_request(self, request):
            pytest.fail("D must not admit a request with a consumed budget")

    def get_max_tokens(model_len, max_tokens, input_len, defaults, override, *, truncate_prompt_tokens):
        assert (model_len, max_tokens, input_len, defaults, override, truncate_prompt_tokens) == (
            128, 2, prompt_len, {}, override_max_tokens, None,
        )
        return min(model_len - input_len, max_tokens, override or max_tokens)

    frontend.install(Completion, OutputProcessor, get_max_tokens, completion_request)
    completion = Completion()
    completion.override_max_tokens = override_max_tokens

    async def native_results():
        pytest.fail("D must not begin generation with a consumed budget")
        yield

    async def send_d(request):
        body = json.loads(request.content)
        params = body["kv_transfer_params"]
        if params[protocol.FIRST_TOKEN_KEY].get("release_only"):
            releases.append(params["transfer_id"])
            return httpx.Response(200, json={})
        assert body["prompt"] == prompt
        request = NS(kv_transfer_params=params, max_tokens=body["max_tokens"], truncate_prompt_tokens=None)
        stream = completion.completion_stream_generator(request, [prompt], native_results())
        return httpx.Response(200, text="".join([chunk async for chunk in stream]))

    async def run():
        def send_p(_):
            result = prefill_reply(prompt).json()
            result.update(system_fingerprint="prefill-fp", metrics={"prefill_time": 1.0})
            return httpx.Response(200, json=result)

        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
        ):
            prefill, decode = install_router_clients(p, d)
            chunks = [chunk async for chunk in proxy.stream_first_token(
                prefill, 0, decode, ENDPOINT, requested, "req")]
            assert frame(chunks[0])["choices"][0]["token_ids"] == [17]
            assert frame(chunks[1])["choices"] == [{"index": 0, "text": "", "logprobs": None,
                                                    "finish_reason": "length"}]
            assert ("usage" in frame(chunks[1])) == force_usage
            assert frame(chunks[2])["usage"] == {"prompt_tokens": prompt_len, "completion_tokens": 1,
                                                 "total_tokens": prompt_len + 1}
            assert frame(chunks[2])["system_fingerprint"] == "prefill-fp"
            assert frame(chunks[2])["metrics"] == {"prefill_time": 1.0}
            assert chunks[3:] == ["data: [DONE]\n\n"]
            await asyncio.gather(*tuple(proxy._cleanup_tasks))
            assert releases == ["xfer-seeded-req"]

    asyncio.run(run())


@pytest.mark.parametrize(("ending", "acknowledged", "message"), [
    ("done", False, "acknowledging"),
    ("error", False, "D rejected request"),
    ("disconnect", False, "D disconnected at http://d.internal:8080"),
    ("http_status", False, "http://d/v1/completions"),
    ("native_cleanup", False, "http://d/v1/completions"),
    ("other_receipt", False, "http://d/v1/completions"),
    ("error", True, "D rejected request"),
])
def test_decode_failure_releases_prefill_until_acknowledged(ending, acknowledged, message, caplog):
    releases = []

    class Disconnect(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n"
            raise httpx.ReadError(message)

    def send_d(request):
        params = json.loads(request.content)["kv_transfer_params"]
        if params[protocol.FIRST_TOKEN_KEY].get("release_only"):
            releases.append(params["transfer_id"])
            return httpx.Response(200, json={})
        if ending == "disconnect":
            return httpx.Response(200, stream=Disconnect())
        if ending == "http_status":
            return httpx.Response(503)
        if ending in ("native_cleanup", "other_receipt"):
            assert request.headers[protocol.KV_CLEANUP_HEADER] == params["transfer_id"]
            receipt = params["transfer_id"] if ending == "native_cleanup" else "another-transfer"
            return httpx.Response(404, headers={protocol.KV_CLEANUP_HEADER: receipt})
        chunks = []
        if acknowledged:
            chunks.append(proxy._sse({"choices": [{"text": "B", "token_ids": [18]}],
                                      protocol.FIRST_TOKEN_KEY: HANDOFF}))
        if ending == "error":
            chunks.append(proxy._sse({"error": {"message": message}}))
        chunks.append("data: [DONE]\n\n")
        return httpx.Response(200, text="".join(chunks))

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p",
                              transport=httpx.MockTransport(lambda _: prefill_reply())) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
        ):
            prefill, decode = install_router_clients(p, d)
            chunks = [item async for item in proxy.stream_first_token(
                prefill, 0, decode, ENDPOINT, REQUEST, "req")]
            assert frame(chunks[0])[protocol.FIRST_TOKEN_KEY] == HANDOFF
            error = frame(chunks[-2])["error"]
            if ending == "error":
                assert error == {"message": message}
            else:
                assert error == {"message": "Mooncake first-token request failed", "type": "server_error",
                                 "code": 500, "request_id": "req"}
                assert message in caplog.text
            assert chunks[-1] == "data: [DONE]\n\n"
            await asyncio.gather(*tuple(proxy._cleanup_tasks))
            assert releases == ([] if acknowledged or ending == "native_cleanup" else ["xfer-seeded-req"])

    asyncio.run(run())


@pytest.mark.parametrize("ending", ["pause_error", "lost_frame", "cancelled"])
def test_paused_decode_stream_releases_once_while_engine_stays_paused(ending):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.request import Request as EngineRequest, RequestStatus
    from hcu_vllm_das.mooncake_layer_split import OwnerScheduler

    connector = object.__new__(OwnerScheduler)
    connector.is_kv_producer, connector.is_kv_consumer = False, True
    connector._has_compressor_state = False
    connector._reqs_need_recv = {}
    notified, errors, release_posts = [], [], []
    rejected = asyncio.Event()

    def finish_aborted(request):
        assert request.abort_immediately
        connector.on_new_request(request)
        request.status = RequestStatus.FINISHED_ABORTED
        connector.request_finished(request, ())
        if request.request_id in connector._reqs_need_recv:
            finished, blocks = connector._reqs_need_recv.pop(request.request_id)
            assert not blocks
            notified.append(finished.kv_transfer_params["transfer_id"])

    proc = NS(reject_new_requests=True, scheduler=NS(has_request=lambda _: False),
              add_request=finish_aborted,
              _send_finish_outputs_to_client=lambda ids, client, reason, error: errors.append(error))

    async def submit_release(core_request):
        request = EngineRequest.from_engine_core_request(core_request, block_hasher=None)
        assert request.abort_immediately
        assert not EngineCoreProc._reject_add_while_paused(proc, request)
        finish_aborted(request)

    class Client:
        notify_kv_transfer_request_rejected = AsyncLLM.notify_kv_transfer_request_rejected
        engine_core = NS(add_request_async=submit_release)
        vllm_config = NS(use_v2_model_runner=True, kv_transfer_config=NS(
            kv_connector="HcuLayerSplitMooncakeConnector", kv_role="kv_consumer",
        ))

    class Serving(OpenAIServingCompletion):
        async def create_completion(self, *args):
            pytest.fail("A release must not submit another generation")

    class RequestModel(CompletionRequest):
        pass

    class OutputProcessor:
        def add_request(self, *args):
            pytest.fail("A release must bypass sampling")

    frontend.install(Serving, OutputProcessor, None, RequestModel)
    serving = object.__new__(Serving)
    serving.engine_client = Client()
    serving.request_logger = None
    serving.models = NS(model_name=lambda _: "dsv41")

    class PausedStream(httpx.AsyncByteStream):
        def __init__(self, request):
            self.request = request

        async def __aiter__(self):
            request = EngineRequest("seeded", self.request.prompt, self.request.to_sampling_params(2), None)
            assert EngineCoreProc._reject_add_while_paused(proc, request)
            assert len(errors) == 1 and errors[0].code == "engine_paused"
            assert not notified
            rejected.set()
            if ending == "cancelled":
                await asyncio.Event().wait()
            if ending == "lost_frame":
                raise httpx.ReadError("lost the pause frame")
            error = serving._convert_generation_error_to_streaming_response(errors[0].to_exception())
            yield f"data: {error}\n\ndata: [DONE]\n\n".encode()

    async def send_d(request):
        parsed = RequestModel.model_validate_json(request.content)
        if parsed.stream:
            return httpx.Response(200, stream=PausedStream(parsed))
        release_posts.append(parsed.kv_transfer_params["transfer_id"])
        assert parsed.vllm_xargs is None
        response = await serving.create_completion(parsed)
        assert response.usage.total_tokens == 0
        return httpx.Response(200, json=response.model_dump())

    async def run():
        tasks = set()
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(lambda _: prefill_reply())) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
        ):
            prefill, decode = install_router_clients(p, d)
            stream = proxy.stream_first_token(prefill, 0, decode, ENDPOINT, REQUEST, "paused", cleanup_tasks=tasks)
            assert frame(await anext(stream))[protocol.FIRST_TOKEN_KEY] == HANDOFF
            if ending == "cancelled":
                pending = asyncio.create_task(anext(stream))
                await rejected.wait()
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                await stream.aclose()
            else:
                frames = [chunk async for chunk in stream]
                assert "error" in frame(frames[0]) and frames[1:] == ["data: [DONE]\n\n"]
                if ending == "pause_error":
                    assert frame(frames[0])["error"]["code"] == 503
            await asyncio.gather(*tasks)
            assert notified == release_posts == ["xfer-seeded-paused"]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("order", ["prefix_first", "fallback_first", "before_publication"])
def test_full_decode_cache_hit_disconnect_before_ack_releases_once(order):
    pytest.importorskip("vllm")
    import msgspec
    from hcu_vllm_das import mooncake_layer_split as m

    app = runpy.run_path(str(ROUTER_SCRIPT))["app"]
    scheduler = object.__new__(m.OwnerScheduler)
    scheduler.is_kv_consumer, scheduler.is_kv_producer = True, False
    scheduler._draft_context = scheduler._has_compressor_state = False
    scheduler._reqs_need_recv = {}
    owner = object.__new__(m.OwnerWorker)
    owner._seeded_registration = None
    owner._early_seeded_releases = {}
    owner._legacy_waiters = m.Counter()
    owner.reqs_need_send = {}
    owner.finished_sending_reqs = set()
    owner._encoder = msgspec.msgpack.Encoder()
    notices, freed = [], []
    release_requests = []
    transfer_id = None

    async def record(blocks):
        metadata = m.core.MooncakeConnectorMetadata()
        metadata.reqs_to_send["producer"] = transfer_id, blocks
        await owner.record_send_reqs(metadata)

    async def send_p(request):
        nonlocal transfer_id
        transfer_id = json.loads(request.content)["kv_transfer_params"]["transfer_id"]
        assert transfer_id.startswith(protocol.SEEDED_TRANSFER_PREFIX)
        await record([])
        if order != "before_publication":
            await record([[7]])
        return prefill_reply()

    async def notify(req_id):
        request, blocks = scheduler._reqs_need_recv.pop(req_id)
        assert blocks == [] and request.kv_transfer_params["transfer_id"] == transfer_id
        notices.append(req_id)
        meta = m.core.MooncakeXferMetadata("localhost", 1, 1, 0, {req_id: (transfer_id, blocks)}, [], [], [])
        async def ack(parts):
            response = msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse)
            assert response.status == m.core.MooncakeXferResponseStatus.FINISH
            assert response.ok_reqs == [req_id] and not response.err_reqs
        await owner.send_kv_to_decode(b"peer", NS(send_multipart=ack), meta)
        freed.extend(owner.finished_sending_reqs)
        owner.finished_sending_reqs.clear()

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if order != "fallback_first":
                await notify("cached")
            raise httpx.ReadError("decode disconnected before its first frame")
            yield  # async byte stream

    async def send_d(request):
        body = json.loads(request.content)
        params = body["kv_transfer_params"]
        assert params["transfer_id"] == transfer_id
        if body["stream"]:
            scheduler.update_state_after_alloc(NS(request_id="cached", kv_transfer_params=params), None, 0)
            return httpx.Response(200, stream=BrokenStream())
        assert params[protocol.FIRST_TOKEN_KEY]["release_only"]
        release_requests.append(params["transfer_id"])
        if order == "prefix_first" and len(release_requests) == 1:
            return httpx.Response(503)
        scheduler.request_finished(NS(request_id="fallback", kv_transfer_params=params,
                                      status=m.core.RequestStatus.FINISHED_ABORTED), ())
        await notify("fallback")
        return httpx.Response(200, json={})

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(send_p)) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send_d)) as d,
            httpx.AsyncClient(base_url="http://router", transport=httpx.ASGITransport(app=app)) as router,
        ):
            wire_router(app, p, d)
            response = await router.post(ENDPOINT, json=REQUEST)
            frames = response.text.strip().split("\n\n")
            assert frame(frames[0])[protocol.FIRST_TOKEN_KEY] == HANDOFF
            assert "error" in frame(frames[1]) and frames[2:] == ["data: [DONE]"]
            await asyncio.gather(*app.state.kv_release_tasks)
            if order == "fallback_first":
                await notify("cached")
            if order == "before_publication":
                assert not freed
                await record([[7]])
                freed.extend(owner.finished_sending_reqs)
            assert sorted(notices) == ["cached", "fallback"]
            assert release_requests == [transfer_id] * (2 if order == "prefix_first" else 1)
            assert freed == ["producer"] and not owner.reqs_need_send

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("receipt, submitted", [("xfer-r", True), ("xfer-other", False), (None, False)])
def test_release_http_error_requires_matching_submission_receipt(receipt, submitted):
    calls = []

    def send(request):
        calls.append(request.headers[protocol.KV_CLEANUP_HEADER])
        return httpx.Response(503, headers={protocol.KV_CLEANUP_HEADER: receipt} if receipt else {})

    async def run():
        async with httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send)) as client:
            prefill, decode = install_router_clients(None, client)
            if submitted:
                await proxy._release(prefill, 0, decode, "r", "xfer-r")
            else:
                with pytest.raises(httpx.HTTPStatusError):
                    await proxy._release(prefill, 0, decode, "r", "xfer-r")
            assert calls == ["xfer-r"]

    asyncio.run(run())


@pytest.mark.parametrize("steps, succeeds", [
    ([(503, None), (200, None)], True),
    ([(503, "other"), (503, "matching")], True),
    ([(503, None)] * 3, False),
    ([(400, None)], False),
    ([httpx.ReadTimeout, (200, None)], True),
])
def test_seeded_release_retries_transient_failures_until_matching_receipt(steps, succeeds):
    transfer_id = "xfer-seeded-retry"
    attempts = iter(steps)
    calls = []

    def send(request):
        params = json.loads(request.content)["kv_transfer_params"]
        assert params[protocol.FIRST_TOKEN_KEY]["release_only"]
        assert params["transfer_id"] == request.headers[protocol.KV_CLEANUP_HEADER] == transfer_id
        step = next(attempts)
        calls.append(step)
        if step is httpx.ReadTimeout:
            raise httpx.ReadTimeout("reply lost", request=request)
        status, receipt = step
        headers = {protocol.KV_CLEANUP_HEADER: transfer_id if receipt == "matching" else receipt} if receipt else {}
        return httpx.Response(status, headers=headers)

    async def run():
        async with httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(send)) as client:
            prefill, decode = install_router_clients(None, client)
            if succeeds:
                await proxy._release(prefill, 0, decode, "retry", transfer_id)
            else:
                with pytest.raises(httpx.HTTPStatusError):
                    await proxy._release(prefill, 0, decode, "retry", transfer_id)
            assert calls == steps

    asyncio.run(run())


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize("multiline", [False, True])
def test_first_token_router_preserves_unicode_inside_decode_sse(newline, fragmented, multiline):
    text = "甲\u0085乙\u2028丙\u2029丁"
    first_line = json.dumps({"choices": [{"text": text}], protocol.FIRST_TOKEN_KEY: HANDOFF},
                            ensure_ascii=False)
    # Comments, an optional space after the data field, and consecutive data
    # lines are valid SSE. Join JSON at a location where whitespace is legal.
    lines = ("\ufeff: keepalive", "data:{", "data: " + first_line[1:]) if multiline else ("data: " + first_line,)
    payload = newline.join((*lines, "", "data: [DONE]", "", "")).encode("utf-8")

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            if fragmented:
                for byte in payload:
                    yield bytes((byte,))
            else:
                yield payload

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(lambda _: prefill_reply())) as p,
            httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(
                lambda _: httpx.Response(200, stream=Body()))) as d,
        ):
            prefill, decode = install_router_clients(p, d)
            tasks = set()
            chunks = [chunk async for chunk in proxy.stream_first_token(
                prefill, 0, decode, ENDPOINT, REQUEST, "unicode", cleanup_tasks=tasks)]
            assert frame(chunks[1])["choices"][0]["text"] == text
            assert chunks[2:] == ["data: [DONE]\n\n"]
            assert not tasks

    asyncio.run(run())


def test_frontend_seeds_text_state_once_and_confirms_decoder_stream(completion_request):
    params = {"do_remote_prefill": True, protocol.FIRST_TOKEN_KEY: HANDOFF}
    updated = []

    class Detokenizer:
        def update(self, tokens, stop_terminated):
            updated.extend(tokens)

        def get_next_output_text(self, finished, delta):
            assert not finished and delta
            return ""

    class OutputProcessor:
        request_states = {}

        def add_request(self, request):
            if request.request_id not in self.request_states:
                self.request_states[request.request_id] = NS(detokenizer=Detokenizer())

    class Completion:
        model_config = NS(max_model_len=128)
        default_sampling_params = {}
        override_max_tokens = None

        def _extract_prompt_len(self, engine_input):
            return len(engine_input)

        async def create_completion(self, request):
            return request

        async def completion_stream_generator(self, request, engine_inputs, result_generator):
            yield proxy._sse({"choices": [{"text": "B", "token_ids": [18]}]})
            yield "data: [DONE]\n\n"

    frontend.install(Completion, OutputProcessor, lambda *a, **kw: 2, completion_request)
    req = NS(request_id="req", prompt_token_ids=[13, 14], resumable=False,
             sampling_params=NS(extra_args={"kv_transfer_params": params}, detokenize=True,
                                logprobs=None, prompt_logprobs=None, stop=None))
    processor = OutputProcessor()
    processor.add_request(req)
    processor.add_request(req)
    assert updated == [17]
    assert processor.request_states["req"].sent_tokens_offset == 1

    async def run():
        chunks = [chunk async for chunk in Completion().completion_stream_generator(
            NS(kv_transfer_params=params, max_tokens=2, truncate_prompt_tokens=None), [[13, 14]], None)]
        assert frame(chunks[0])[protocol.FIRST_TOKEN_KEY] == HANDOFF

    asyncio.run(run())
