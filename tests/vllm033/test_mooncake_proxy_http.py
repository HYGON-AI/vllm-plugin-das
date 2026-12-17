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


@pytest.mark.parametrize("body", [
    b'{', b'{"prompt":"\xff"}', b'{"temperature": NaN}', b'{"top_p": 1e400}',
    b'{"prompt":"\\ud800"}',
])
def test_invalid_json_never_starts_a_transfer(proxy, body):
    async def run():
        async def unexpected(request):
            pytest.fail("invalid payload reached an upstream")

        async with clients(proxy, unexpected, unexpected) as client:
            result = await client.post("/v1/completions", content=body)
            assert result.status_code == 400
            assert next(proxy.app.state.prefill_iterator)[1] == 0
            assert next(proxy.app.state.decode_iterator) == 0

    asyncio.run(run())


@pytest.mark.parametrize("api", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize(("minimum", "prefill_min"), [
    ("2", 1), (2.0, 1), (" 2.0 ", 1), ("1", "1"),
    (2.5, 2.5), ("2.5", "2.5"), ("invalid", "invalid"), (-1, -1),
])
def test_prefill_minimum_only_caps_core_integers(
    proxy, monkeypatch, api, minimum, prefill_min
):
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")

    async def run():
        seen = {}

        async def backend(req):
            assert req.method == "POST"
            seen[req.url.host] = json.loads(req.content)
            return httpx.Response(200, json={"choices": []})

        payload = {"max_tokens": 8, "min_tokens": minimum, "stream": True}
        if api == "/v1/completions":
            payload["prompt"] = "hello"
        else:
            payload["messages"] = [{"role": "user", "content": "hello"}]
        async with clients(proxy, backend, backend) as client:
            response = await client.post(api, json=payload)
        assert response.status_code == 200
        assert seen["p"]["max_tokens"] == 1
        assert seen["p"]["min_tokens"] == prefill_min
        assert seen["d"]["max_tokens"] == 8
        assert seen["d"]["min_tokens"] == minimum
        assert type(seen["d"]["min_tokens"]) is type(minimum)

    asyncio.run(run())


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


@pytest.mark.parametrize("args", [[], ["--decode", "http://d"], ["--prefill", "http://p"]])
def test_proxy_requires_both_pools(proxy, monkeypatch, args):
    monkeypatch.setattr("sys.argv", ["proxy", *args])
    with pytest.raises(SystemExit) as exc:
        proxy.parse_args()
    assert exc.value.code == 2

    async def run():
        from types import SimpleNamespace

        config = SimpleNamespace(
            prefill=[("http://p", None)] if "--prefill" in args else [],
            decode=["http://d"] if "--decode" in args else [],
        )
        monkeypatch.setattr(proxy, "global_args", config, raising=False)
        with pytest.raises(ValueError, match="prefill.*decode"):
            async with proxy.lifespan(proxy.app):
                pytest.fail("invalid pools must fail startup")

    asyncio.run(run())


def test_proxy_round_robin_and_refresh(proxy, monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "proxy", "--prefill", "http://p", "9000", "--prefill", "http://p2",
        "--decode", "http://d", "--decode", "http://d2",
    ])
    args = proxy.parse_args()
    assert args.prefill == [("http://p", 9000), ("http://p2", None)]
    assert args.decode == ["http://d", "http://d2"]

    async def run():
        engines = {"p": ["old0", "old1"], "p2": ["other"]}
        received = []

        async def backend(req):
            if req.url.path == "/health":
                return httpx.Response(200)
            if req.url.path == "/query":
                ids = engines[req.url.host]
                if ids is None:
                    return httpx.Response(503)
                return httpx.Response(200, json={
                    str(i): {"engine_id": name} for i, name in enumerate(ids)
                })
            if req.url.host.startswith("d"):
                params = json.loads(req.content)["kv_transfer_params"]
                received.append((req.url.host, params["remote_engine_id"]))
            return httpx.Response(200, json={"choices": []})

        real_client = httpx.AsyncClient
        transport = httpx.MockTransport(backend)
        monkeypatch.setattr(proxy, "global_args", args, raising=False)
        monkeypatch.setattr(proxy, "_REFRESH_INTERVAL_S", 0.01)
        monkeypatch.setattr(proxy.httpx, "AsyncClient",
                            lambda **kw: real_client(transport=transport, **kw))
        app = proxy.app
        async with proxy.lifespan(app), real_client(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client:
            state = app.state
            p, p2 = state.prefill_clients

            async def until(predicate):
                while not predicate():
                    await asyncio.sleep(0.002)

            async def post(status=200):
                response = await client.post("/v1/completions", json={"prompt": "hi"})
                assert response.status_code == status

            await until(lambda: p["dp_size"] == 2 and p2["dp_size"] == 1)
            for _ in range(3):
                await post()
            assert received == [("d", "old0"), ("d2", "old1"), ("d", "other")]

            # Freeze the chosen engine for an already accepted request.
            req = proxy.Request({"type": "http", "app": app})
            req._body = b'{"prompt":"hi"}'
            pending = await proxy.handle_completions(req)
            engines["p"] = ["new"]
            await until(lambda: p["dp_engine_id"] == {0: "new"})
            assert [part async for part in pending.body_iterator]
            assert received[-1] == ("d2", "old0")
            await post()
            await post()
            assert sorted(name for _, name in received[-2:]) == ["new", "other"]

            engines["p"] = ["same-size"]
            await until(lambda: p["dp_engine_id"] == {0: "same-size"})
            await post()
            await post()
            assert sorted(name for _, name in received[-2:]) == ["other", "same-size"]

            # Workers on D are indexed by engine_id. An ambiguous DP map
            # must not displace the other healthy prefiller.
            engines["p"] = ["alias", "alias"]
            await until(lambda: not p["dp_size"])
            await post()
            assert received[-1][1] == "other"

            engines["p"] = None
            await until(lambda: not p["dp_size"])
            await post()
            assert received[-1][1] == "other"
            engines["p2"] = []
            await until(lambda: not state.ready.is_set())
            await post(503)
            engines["p"] = ["again0", "again1"]
            await until(state.ready.is_set)
            await post()
            await post()
            assert [name for _, name in received[-2:]] == ["again0", "again1"]
        assert all(i["client"].is_closed for i in state.prefill_clients + state.decode_clients)

    asyncio.run(asyncio.wait_for(run(), 4))
