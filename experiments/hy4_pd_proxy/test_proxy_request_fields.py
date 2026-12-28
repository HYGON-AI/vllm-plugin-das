# SPDX-License-Identifier: Apache-2.0
"""Check both forwarded requests and the active proxy source digest on CPU."""

import asyncio
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import httpx
import msgspec
import pytest


ROOT = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def proxy():
    entry = load(ROOT / "serve_pd_fresh_20261218.py")
    assert hashlib.sha256(entry.SOURCE.read_bytes()).hexdigest() == entry.SHA256
    return load(entry.SOURCE)


@pytest.mark.parametrize("prompt", [
    "句子里有引号、括号和换行\n\"}],{\"stream\":true",
    [17, 239, 512, 65536] * 64000,
    [[1, 2, 3], [4, 5]],
    ["α", "β", "第三段"],
    [],
])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_round_trip(proxy, prompt, encoding):
    data = {"stream": False, "prompt": prompt, "top_p": 0.95, "seed": 42}
    request = json.dumps(data, ensure_ascii=False).encode(encoding)
    fields = proxy._decode_request(request)
    assert isinstance(fields["prompt"], msgspec.Raw)
    assert fields["stream"] is False
    assert json.loads(msgspec.json.encode(fields)) == data


@pytest.mark.parametrize("body", [
    b'{"prompt": [1,2,]}',
    b'{"prompt": [1,2]',
    b'{"prompt": 0} {"other": 1}',
    b'{"prompt": "\xff"}',
])
def test_invalid_request_is_not_forwarded(proxy, body):
    with pytest.raises((msgspec.DecodeError, UnicodeDecodeError)):
        proxy._decode_request(body)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint,payload", [
    ("/v1/completions", {"prompt": [1, 2, 3] * 2048}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "你好"}]}),
])
def test_forward_both_legs(proxy, stream, endpoint, payload):
    async def run():
        data = dict(payload, model="example", stream=stream, max_tokens=9,
                    max_completion_tokens=9, temperature=0.6, top_p=0.95,
                    kv_transfer_params={"transfer_id": "client"})
        if stream:
            data["stream_options"] = {"include_usage": True}
        received = {}

        async def route(req):
            assert req.url.path == endpoint
            assert req.headers["content-type"] == "application/json"
            assert int(req.headers["content-length"]) == len(req.content)
            assert req.url.host not in received
            received[req.url.host] = (req.headers, json.loads(req.content))
            if req.url.host == "producer":
                return httpx.Response(200, json={})
            return httpx.Response(200, content=b"result")

        state = proxy.app.state
        state.ready = asyncio.Event()
        state.ready.set()
        async with (
            httpx.AsyncClient(base_url="http://producer",
                              transport=httpx.MockTransport(route)) as p,
            httpx.AsyncClient(base_url="http://decoder",
                              transport=httpx.MockTransport(route)) as d,
            httpx.AsyncClient(base_url="http://app",
                              transport=httpx.ASGITransport(app=proxy.app)) as client,
        ):
            state.prefill_iterator = itertools.cycle([
                ({"client": p, "bootstrap_addr": "http://producer:1234",
                  "dp_engine_id": {2: "producer-2"}}, 2)
            ])
            state.decode_clients = [{"client": d}]
            state.decode_iterator = itertools.cycle([0])
            response = await client.post(endpoint, json=data)
            assert response.status_code == 200 and response.content == b"result"
            media = "text/event-stream" if stream else "application/json"
            assert response.headers["content-type"].startswith(media)

        hp, prefill = received["producer"]
        hd, decode = received["decoder"]
        assert hp["x-request-id"] == hd["x-request-id"]
        assert hp["x-data-parallel-rank"] == "2"
        assert "x-data-parallel-rank" not in hd
        transfer = "xfer-" + hp["x-request-id"]
        expected_p = dict(data, stream=False, max_tokens=1, max_completion_tokens=1)
        expected_p.pop("stream_options", None)
        expected_p["kv_transfer_params"] = {
            "do_remote_decode": True, "do_remote_prefill": False, "transfer_id": transfer,
        }
        assert prefill == expected_p
        assert decode == dict(data, kv_transfer_params={
            "do_remote_decode": False, "do_remote_prefill": True, "transfer_id": transfer,
            "remote_bootstrap_addr": "http://producer:1234",
            "remote_engine_id": "producer-2",
        })

    asyncio.run(asyncio.wait_for(run(), 5))
