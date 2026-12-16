# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""ASGI regression tests for the ordinary Mooncake HTTP proxy."""

import asyncio
import importlib.util
import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def proxy(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "0")
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/disaggregated_serving_mooncake/mooncake_connector_proxy_hcu.py"
    )
    spec = importlib.util.spec_from_file_location("pd_proxy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@asynccontextmanager
async def clients(proxy, prefill, decode):
    state = proxy.app.state
    state.ready = asyncio.Event()
    state.ready.set()
    async with (
        httpx.AsyncClient(base_url="http://p", transport=httpx.MockTransport(prefill)) as p,
        httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(decode)) as d,
        httpx.AsyncClient(
            base_url="http://proxy", transport=httpx.ASGITransport(app=proxy.app)
        ) as client,
    ):
        info = {"client": p, "bootstrap_addr": "host", "dp_engine_id": {0: "p"}}
        state.prefill_iterator = iter([(info, 0)])
        state.decode_iterator = iter([0])
        state.decode_clients = [{"client": d}]
        yield client


class Body(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("api", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("status", [200, 400, 503])
def test_proxy_status_and_body(proxy, api, stream, status):
    async def run():
        started = asyncio.Event()
        stopped = asyncio.Event()
        is_sse = status == 200 and stream
        content_type = "text/event-stream; charset=utf-8" if is_sse else "application/json"
        if status != 200:
            body = Body([b'{"error":', b'{"message":"bad budget"}}'])
        elif stream:
            body = Body([b"data: first\n\n", b"data: [DONE]\n\n"])
        else:
            body = Body([b'{"choices":[]}'])

        async def prefill(req):
            started.set()
            try:
                if status != 200:
                    await asyncio.Event().wait()
                return httpx.Response(200, json={})
            finally:
                stopped.set()

        async def decode(req):
            await started.wait()
            return httpx.Response(status, stream=body, headers={"content-type": content_type})

        payload = {"messages": []} if "chat" in api else {"prompt": "hi"}
        async with clients(proxy, prefill, decode) as client:
            response = await client.post(api, json=dict(payload, stream=stream))
        assert response.status_code == status
        assert response.content == b"".join(body.chunks)
        assert response.headers["content-type"] == content_type
        assert body.closed and stopped.is_set()

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("before_headers", [True, False])
def test_prefill_failure_before_first_byte(proxy, before_headers):
    async def run():
        reading = asyncio.Event()
        closed = asyncio.Event()

        class Blocked(Body):
            async def __aiter__(self):
                reading.set()
                await asyncio.Event().wait()
                yield b"never"

            async def aclose(self):
                closed.set()

        async def prefill(req):
            await reading.wait()
            return httpx.Response(400, json={"error": {"message": "invalid prompt"}})

        async def decode(req):
            if before_headers:
                reading.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return httpx.Response(200, stream=Blocked([]))

        async with clients(proxy, prefill, decode) as client:
            response = await client.post("/v1/completions", json={"prompt": "hi"})
        assert response.status_code == 400
        assert response.json() == {"error": {"message": "invalid prompt"}}
        assert closed.is_set()

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("disconnect_before_body", [True, False])
def test_disconnect_closes_both_legs(proxy, disconnect_before_body):
    async def run():
        disconnect = asyncio.Event()
        prefill_started = asyncio.Event()
        cancelled = asyncio.Event()
        sent = []

        class HangingBody(Body):
            async def __aiter__(self):
                if disconnect_before_body:
                    disconnect.set()
                else:
                    yield b"data: first\n\n"
                await asyncio.Event().wait()

        body = HangingBody([])

        async def prefill(req):
            prefill_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def decode(req):
            await prefill_started.wait()
            return httpx.Response(200, stream=body)

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message.get("body"):
                disconnect.set()
                await asyncio.Event().wait()

        async with clients(proxy, prefill, decode):
            request = proxy.Request({"type": "http", "app": proxy.app})
            request._body = json.dumps({"prompt": "hi", "stream": True}).encode()
            response = await proxy.handle_completions(request)
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        assert body.closed and cancelled.is_set()
        if disconnect_before_body:
            assert not sent
        else:
            assert sent[0]["status"] == 200
            assert sent[1]["body"] == b"data: first\n\n"

    asyncio.run(asyncio.wait_for(run(), 3))
