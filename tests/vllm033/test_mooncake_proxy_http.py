# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""ASGI regression tests for the Mooncake HTTP proxy."""

import asyncio
import importlib.util
import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from hcu_vllm_das.first_token import FIRST_TOKEN_KEY

_CAPABILITIES = {"version": 1, "producer": True, "consumer": True}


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


@pytest.mark.parametrize("terminal", [True, False])
@pytest.mark.parametrize("budget", [128, 129])
def test_first_token_validates_original_budget(proxy, monkeypatch, terminal, budget):
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    posts = []
    models = {
        FIRST_TOKEN_KEY: _CAPABILITIES,
        "data": [{"id": "other", "max_model_len": 512},
                 {"id": "qwen", "max_model_len": 128}],
    }
    marker = {"version": 1, "token_id": 42, "prompt_tokens": 3}

    async def prefill(req):
        if req.method == "GET":
            assert req.url.path == "/v1/models"
            return httpx.Response(200, json=models)
        posts.append("p")
        assert json.loads(req.content)["max_tokens"] == 1
        result = {
            "id": "cmpl-p", "created": 0, "model": "qwen",
            "choices": [{
                "text": "Hi", "token_ids": [42], "prompt_token_ids": [1, 2, 3],
                "finish_reason": "stop" if terminal else "length",
            }],
            "kv_transfer_params": {FIRST_TOKEN_KEY: dict(marker, terminal=terminal)},
        }
        return httpx.Response(200, json=result)

    async def decode(req):
        if req.method == "GET":
            assert req.url.path == "/v1/models"
            return httpx.Response(200, json=models)
        posts.append("d")
        assert json.loads(req.content)["max_tokens"] == 128
        payload = {
            FIRST_TOKEN_KEY: marker,
            "choices": [{"index": 0, "text": "!", "finish_reason": "length"}],
        }
        return httpx.Response(200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n")

    async def run():
        async with clients(proxy, prefill, decode) as client:
            response = await client.post("/v1/completions", json={
                "model": "qwen", "prompt": [1, 2, 3], "stream": True,
                "max_tokens": budget, "stop_token_ids": [42] if terminal else [],
            })
            if budget > 128:
                assert response.status_code == 400
                assert response.json()["error"]["param"] == "max_tokens"
                assert "choices" not in response.text and posts == []
                return
            assert response.status_code == 200
            events = [line[6:] for line in response.text.splitlines() if line]
            assert events[-1] == "[DONE]"
            chunks = [json.loads(e) for e in events[:-1]]
            assert chunks[0]["hcu_first_token"]["token_id"] == 42
            assert chunks[-1]["choices"][0]["finish_reason"] == (
                "stop" if terminal else "length"
            )
            assert posts == (["p"] if terminal else ["p", "d"])

    asyncio.run(run())


@pytest.mark.parametrize("decoder_limit", [None, 0, True, 256, "128"])
def test_unknown_or_different_decoder_limit_uses_ordinary_pd(
    proxy, monkeypatch, decoder_limit
):
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    async def backend(req):
        if req.method == "GET":
            limit = 128 if req.url.host == "p" else decoder_limit
            if limit is None:
                raise httpx.ReadTimeout("models unavailable")
            return models(limit=limit)
        data = json.loads(req.content)
        assert FIRST_TOKEN_KEY not in data["kv_transfer_params"]
        if req.url.host == "p":
            return httpx.Response(200, json={})
        assert data["max_tokens"] == 8
        return httpx.Response(400, json={"error": {"message": "decoder validation"}})

    async def run():
        async with clients(proxy, backend, backend) as client:
            response = await client.post("/v1/completions", json={
                "model": "q", "prompt": "hi", "stream": True, "max_tokens": 8,
            })
        assert response.status_code == 400
        assert response.json()["error"]["message"] == "decoder validation"

    asyncio.run(run())


@pytest.fixture
def first_token(proxy, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    return {"model": "q", "prompt": "hi", "stream": True, "max_tokens": 2}


def models(limit=128, capability=_CAPABILITIES):
    payload = {"data": [{"id": "q", "max_model_len": limit}]}
    if capability is not None:
        payload[FIRST_TOKEN_KEY] = capability
    return httpx.Response(200, json=payload)


@pytest.mark.parametrize(("host", "capability"), [
    ("d", None),  # old decoder
    ("d", dict(_CAPABILITIES, consumer=False)),  # V1 or unresolved runner
    ("d", dict(_CAPABILITIES, consumer="true")),
    ("d", dict(_CAPABILITIES, version=True)),
    ("d", dict(_CAPABILITIES, version=2)),
    ("p", dict(_CAPABILITIES, producer=False)),
])
def test_unsupported_handoff_uses_ordinary_pd(proxy, first_token, host, capability):
    async def run():
        probes = []

        async def backend(req):
            if req.method == "GET":
                probes.append(req.url.host)
                return models(capability=capability) if req.url.host == host else models()
            data = json.loads(req.content)
            assert FIRST_TOKEN_KEY not in data["kv_transfer_params"]
            if req.url.host == "p":
                return httpx.Response(200, json={})
            assert data["max_tokens"] == first_token["max_tokens"]
            return httpx.Response(200, text="data: ordinary\n\n")

        async with clients(proxy, backend, backend) as client:
            response = await client.post("/v1/completions", json=first_token)
        assert response.status_code == 200
        assert response.text == "data: ordinary\n\n"
        assert sorted(probes) == ["d", "p"]

    asyncio.run(run())


@pytest.mark.parametrize("invalid", [
    {"prompt_token_ids": [True]}, {"token_ids": [True]}, {"finish_reason": "error"},
])
def test_invalid_prefill_never_emits_a_token(proxy, first_token, invalid):
    from hcu_vllm_das import mooncake_first_token_proxy as bridge

    async def run():
        released = []

        async def backend(req):
            if req.method == "GET":
                return models()
            if req.url.host == "d":
                params = json.loads(req.content)["kv_transfer_params"]
                released.append(params[FIRST_TOKEN_KEY]["release_only"])
                return httpx.Response(200)
            choice = {"text": "x", "prompt_token_ids": [3], "token_ids": [1],
                      "finish_reason": "length", **invalid}
            marker = {"version": 1, "token_id": 1, "prompt_tokens": 1, "terminal": False}
            return httpx.Response(200, json={
                "id": "cmpl-p", "model": "q", "created": 1, "choices": [choice],
                "kv_transfer_params": {FIRST_TOKEN_KEY: marker},
            })

        async with clients(proxy, backend, backend) as client:
            response = await client.post("/v1/completions", json=first_token)
            await asyncio.gather(*bridge._cleanup_tasks)
        assert response.status_code == 502
        assert released == [True]

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 422, 503, 200, None])
def test_first_token_prefill_error_before_headers(proxy, first_token, status):
    from hcu_vllm_das import mooncake_first_token_proxy as bridge

    async def run():
        first_token["max_tokens"] = 1
        content = '{"error":{"message":"上下文超限"}}'.encode()
        posts = []

        async def prefill(req):
            if req.method == "GET":
                return models()
            posts.append(json.loads(req.content))
            if status is None:
                raise httpx.ReadError("private backend details", request=req)
            return httpx.Response(
                status, content=content, headers={"content-type": "application/problem+json"}
            )

        async def decode(req):
            if req.method == "GET":
                return models()
            posts.append(json.loads(req.content))
            return httpx.Response(200)

        async with clients(proxy, prefill, decode) as client:
            response = await client.post("/v1/completions", json=first_token)
            await asyncio.gather(*bridge._cleanup_tasks)
        assert posts[0]["max_tokens"] == 1 and posts[0]["return_token_ids"]
        if status in (None, 200):
            assert response.status_code == 502
            assert "private" not in response.json()["error"]["message"]
        else:
            assert response.status_code == status
            assert response.content == content
            assert response.headers["content-type"] == "application/problem+json"
        if status in (400, 422):
            assert len(posts) == 1
        else:
            # A transport or server failure can leave P holding a transfer.
            assert len(posts) == 2
            assert posts[1]["kv_transfer_params"][bridge.FIRST_TOKEN_KEY]["release_only"]

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize(
    "phase", ["prefill", "sending_first", "before_ack", "after_ack", "decode_error"]
)
def test_first_token_response_lifetime(proxy, first_token, phase):
    from hcu_vllm_das import mooncake_first_token_proxy as bridge

    async def run():
        disconnect = asyncio.Event()
        finish_p = asyncio.Event()
        sent, releases = [], []
        marker = {"version": 1, "token_id": 7, "prompt_tokens": 2}
        key = bridge.FIRST_TOKEN_KEY

        class WaitingBody(Body):
            async def __aiter__(self):
                if phase == "after_ack":
                    ack = {key: marker, "choices": [{"index": 0, "text": "好"}]}
                    yield f"data: {json.dumps(ack)}\n\n".encode()
                disconnect.set()
                await asyncio.Event().wait()

        body = WaitingBody([])

        async def prefill(req):
            if req.method == "GET":
                return models()
            if phase == "prefill":
                disconnect.set()
                await finish_p.wait()
            return httpx.Response(200, json={
                "id": "cmpl-p", "model": "q", "created": 1,
                "choices": [{"text": "你", "prompt_token_ids": [3, 4], "token_ids": [7],
                             "finish_reason": "length"}],
                "kv_transfer_params": {key: dict(marker, terminal=False)},
            })

        async def decode(req):
            if req.method == "GET":
                return models()
            params = json.loads(req.content)["kv_transfer_params"]
            if params[key].get("release_only"):
                releases.append(params["transfer_id"])
                return httpx.Response(200)
            if phase == "decode_error":
                return httpx.Response(503)
            return httpx.Response(200, stream=body)

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if phase == "sending_first" and message.get("body"):
                disconnect.set()
                await asyncio.Event().wait()

        async with clients(proxy, prefill, decode):
            request = proxy.Request({"type": "http", "app": proxy.app})
            request._body = json.dumps(first_token).encode()
            response = await proxy.handle_completions(request)
            try:
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
            finally:
                finish_p.set()
                await asyncio.gather(*bridge._cleanup_tasks)

        assert len(releases) == (0 if phase == "after_ack" else 1)
        if phase == "prefill":
            assert not sent
            return
        assert sent[0]["status"] == 200
        assert dict(sent[0]["headers"])[b"content-type"].startswith(b"text/event-stream")
        data = [msg["body"] for msg in sent[1:] if msg["body"]]
        assert json.loads(data[0][6:])["choices"][0]["text"] == "你"
        if phase == "sending_first":
            assert len(data) == 1 and not body.closed
        elif phase == "decode_error":
            assert json.loads(data[1][6:])["error"]["code"] == 500
            assert data[2] == b"data: [DONE]\n\n"
        else:
            assert body.closed
            assert len(data) == (2 if phase == "after_ack" else 1)
            if phase == "after_ack":
                assert json.loads(data[1][6:])["choices"][0]["text"] == "好"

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


@pytest.mark.parametrize("finish", ["stop", "one", "continue"])
@pytest.mark.parametrize(("overrides", "status"), [
    ({"min_tokens": "1"}, 200),
    ({"return_token_ids": "false"}, 200),
    ({"stream_options": {"include_usage": "false", "continuous_usage_stats": "false"}}, 200),
    ({"stream_options": {"include_usage": "not-a-boolean"}}, 400),
    ({"stream_options": []}, 400),
])
def test_noncanonical_first_token_fields_use_core(proxy, first_token, finish, overrides, status):
    """The ordinary decoder must see the unmodified input for Core validation."""

    async def run():
        payload = dict(first_token, max_tokens=1 if finish == "one" else 2, **overrides)
        if finish == "stop":
            payload["stop_token_ids"] = [42]
        calls = []

        async def backend(req):
            calls.append((req.method, req.url.host))
            if req.method == "GET":
                return models()
            data = json.loads(req.content)
            assert FIRST_TOKEN_KEY not in data["kv_transfer_params"]
            if req.url.host == "p":
                return httpx.Response(200, json={})
            for k, v in payload.items():
                assert data[k] == v
            if status == 400:
                return httpx.Response(400, json={"error": {"message": "bad options"}})
            count = 2 if finish == "continue" else 1
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                text='data: {"choices":[{"text":"x"}]}\n\n' * count + "data: [DONE]\n\n",
            )

        async with clients(proxy, backend, backend) as client:
            response = await client.post("/v1/completions", json=payload)
        assert response.status_code == status
        assert sorted(calls) == [("POST", "d"), ("POST", "p")]
        if status == 400:
            assert response.json()["error"]["message"] == "bad options"
        else:
            assert response.text.count('"choices"') == (2 if finish == "continue" else 1)
            assert "usage" not in response.text and "token_ids" not in response.text

    asyncio.run(asyncio.wait_for(run(), 3))


def test_concurrent_model_probes_share_only_inflight_results(proxy):
    async def run():
        started = asyncio.Event()
        proceed = asyncio.Event()
        probes = []

        async def backend(req):
            probes.append(req.url.host)
            started.set()
            await proceed.wait()
            return models()

        async with clients(proxy, backend, backend):
            info, _ = next(proxy.app.state.prefill_iterator)
            other = proxy.app.state.decode_clients[0]
            tasks = [asyncio.create_task(proxy._model_limit(info.copy(), "q", "producer")) for _ in range(16)]
            await started.wait()
            tasks[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[0]
            extra = [
                asyncio.create_task(proxy._model_limit(other, "q", "consumer")),
                asyncio.create_task(proxy._model_limit(info, "different", "producer")),
                asyncio.create_task(proxy._model_limit(dict(info, dp_engine_id={0: "new"}), "q", "producer")),
            ]
            await asyncio.sleep(0)
            proceed.set()
            assert await asyncio.gather(*tasks[1:]) == [128] * 15
            assert await asyncio.gather(*extra) == [128, None, 128]
            assert probes.count("p") == 3 and probes.count("d") == 1
            assert await proxy._model_limit(info, "q", "producer") == 128
            assert probes.count("p") == 4
            assert not proxy._model_probes

    asyncio.run(asyncio.wait_for(run(), 3))


def test_slow_model_lookup_falls_back_before_sampling(proxy, first_token, monkeypatch):

    async def run():
        monkeypatch.setattr(proxy, "_MODEL_PROBE_TIMEOUT_S", 0.02)
        cancelled = asyncio.Event()

        async def backend(req):
            if req.method == "GET":
                if req.url.host == "p":
                    return models()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            data = json.loads(req.content)
            assert FIRST_TOKEN_KEY not in data["kv_transfer_params"]
            if req.url.host == "d":
                assert data["max_tokens"] == first_token["max_tokens"]
                return httpx.Response(400, json={"error": "invalid budget"})
            return httpx.Response(200)

        async with clients(proxy, backend, backend) as client:
            response = await client.post("/v1/completions", json=first_token)
        assert response.status_code == 400
        assert cancelled.is_set() and not proxy._model_probes

    asyncio.run(asyncio.wait_for(run(), 3))
