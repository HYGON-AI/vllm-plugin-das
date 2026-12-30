# SPDX-License-Identifier: Apache-2.0
"""Real FastAPI request and vLLM schema, with model execution stubbed."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.routing import request_response
from vllm.entrypoints.openai.completion.api_router import attach_router
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler

from hcu_vllm_das import mooncake_rejection_receipt, prefill_json

PATH = "/v1/completions"
IDS = list(range(10000))
BODY = json.dumps({"prompt": IDS, "stream": True, "max_tokens": 1}).encode()


def make_app(config, *, tasks=("generate",), custom=False):
    app = FastAPI()
    app.state.args = NS(additional_config=config, log_error_stack=False)
    attach_router(app)
    init_exception_handler(app)

    @app.post("/other")
    async def other(raw: Request):
        return {"n": len((await raw.json())["prompt"])}

    class Engine:
        async def notify_kv_transfer_request_rejected(self, *args):
            pass

    async def complete(req, raw):
        cached = await raw.json()
        assert cached is await raw.json()
        assert cached["prompt"] == req.prompt
        assert json.loads(await raw.body()) == cached
        app.state.last = req

        async def events():
            yield "data: [DONE]\n\n"

        return events()

    app.state.openai_serving_completion = NS(create_completion=complete)
    app.state.last = None
    launcher = NS(init_entrypoints_middleware=lambda *args: None)
    route = next(r for r in app.routes if getattr(r, "path", None) == PATH)
    if custom == "request_response":
        async def custom_handler(request):
            return JSONResponse({"guard": "denied"}, status_code=403)

        route.app = request_response(custom_handler)
    elif custom:
        wrapped = route.app

        async def guard(scope, receive, send):
            app.state.guarded = True
            await wrapped(scope, receive, send)

        route.app = guard
    mooncake_rejection_receipt.install(launcher, Engine)
    launcher.init_entrypoints_middleware(app.state.args, app, tasks)
    return app, route


def post(app, body=BODY, path=PATH, media="application/json"):
    async def send():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            return await client.post(path, content=body, headers={"content-type": media})
    return asyncio.run(send())


@pytest.fixture
def decoder(monkeypatch):
    spy = Mock(wraps=prefill_json._decoder)
    monkeypatch.setattr(prefill_json, "_decoder", spy)
    return spy


def test_real_route_and_stream(decoder):
    app, route = make_app({"hcu_prefill_fast_json": True})
    installed = route.app
    prefill_json.install(app)
    assert installed is route.app
    result = post(app)
    assert result.status_code == 200 and "[DONE]" in result.text
    assert app.state.last.prompt == IDS
    decoder.decode.assert_called_once_with(BODY)


@pytest.mark.parametrize("size", [8191, 8192, 24576, 388153])
def test_size_boundary(size, decoder):
    data = b'{"prompt":[1,2]}'.ljust(size)
    assert post(make_app({"hcu_prefill_fast_json": True})[0], data).status_code == 200
    assert decoder.decode.call_count == int(size >= 8192)


@pytest.mark.parametrize("config", [None, {}, {"hcu_prefill_fast_json": False},
                                    {"hcu_prefill_fast_json": "true"}])
def test_opt_in(config, decoder):
    assert post(make_app(config)[0]).status_code == 200
    decoder.decode.assert_not_called()


def test_other_routes_custom_handlers_small_and_non_generate(decoder):
    config = {"hcu_prefill_fast_json": True}
    app, _ = make_app(config)
    assert post(app, path="/other").json()["n"] == len(IDS)
    assert post(app, b'{"prompt":[1,2]}').status_code == 200
    assert post(make_app(config, tasks=("render",))[0]).status_code == 200
    guarded, _ = make_app(config, custom=True)
    assert post(guarded).status_code == 200 and guarded.state.guarded
    decoder.decode.assert_not_called()


@pytest.mark.parametrize("payload", [b'{"prompt":[1,2]}', BODY])
def test_preserve_request_response_guard(payload, decoder):
    app, route = make_app({"hcu_prefill_fast_json": True}, custom="request_response")
    result = post(app, payload)
    assert result.status_code == 403 and result.json() == {"guard": "denied"}
    assert app.state.last is None
    assert not getattr(route, "_hcu_json", False)
    decoder.decode.assert_not_called()


@pytest.mark.parametrize("payload", [
    BODY[:-1], BODY + b"!", BODY.replace(b"[0,", b"[-1,"),
    BODY.replace(b"true", b"false").replace(b'"max_tokens": 1', b'"max_tokens": -1'),
    BODY.decode().encode("utf-16"), b"\xef\xbb\xbf" + BODY,
    BODY[:-1] + b',"temperature":0.12345678901234567,"seed":9223372036854775807}',
    BODY[:-1] + b',"max_tokens":2}', BODY[:-1] + b',"cache_salt":""}',
])
def test_native_parity(payload):
    native, _ = make_app({})
    fast, _ = make_app({"hcu_prefill_fast_json": True})
    a, b = post(native, payload), post(fast, payload)
    assert (a.status_code, a.content) == (b.status_code, b.content)
    if a.status_code == 200:
        for field in ("prompt", "temperature", "seed", "max_tokens"):
            assert getattr(native.state.last, field) == getattr(fast.state.last, field)
    else:
        assert fast.state.last is None
