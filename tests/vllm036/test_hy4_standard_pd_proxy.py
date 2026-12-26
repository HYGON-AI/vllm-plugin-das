# SPDX-License-Identifier: Apache-2.0
"""Replay the unchanged canonical proxy with actual HTTPX request serialization."""

import asyncio
import itertools
import importlib.util
import json
import os
from pathlib import Path

import httpx
import pytest


@pytest.mark.parametrize("stream", [False, True])
def test_canonical_proxy_preserves_mm_metadata_and_original_prompt(stream, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = os.environ.get("HY4_PD_PROXY_PATH")
    if not path:
        pytest.skip("Set HY4_PD_PROXY_PATH to the frozen canonical proxy.py")
    spec = importlib.util.spec_from_file_location("canonical_hy4_pd_proxy", Path(path))
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)
    data = {
        "model": "/models/hy4",
        "max_tokens": 1200,
        "max_completion_tokens": 1200,
        "stream": stream,
        "chat_template_kwargs": {"reasoning_effort": "high"},
        "tools": [{"type": "function", "function": {"name": "lookup_order",
                   "parameters": {"type": "object", "properties": {}}}}],
        "tool_choice": "auto",
        "cache_salt": "same-mm-salt",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Which side is red?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
                    },
                ],
            }
        ],
        "mm_processor_kwargs": {"min_pixels": 256, "max_pixels": 4096},
        "multi_modal_uuids": {"image": ["stable-image-uuid"]},
    }
    if stream:
        data["stream_options"] = {"include_usage": True}
    captured = {}
    response_body = b"data: [DONE]\n\n" if stream else b'{"choices":[]}'

    def transport(req):
        assert req.url.host not in captured
        captured[req.url.host] = (json.loads(req.content), dict(req.headers))
        return httpx.Response(200, content=response_body)

    async def replay():
        async with (
            httpx.AsyncClient(
                base_url="http://producer", transport=httpx.MockTransport(transport)
            ) as p,
            httpx.AsyncClient(
                base_url="http://decoder", transport=httpx.MockTransport(transport)
            ) as d,
        ):
            producer = {
                "client": p,
                "bootstrap_addr": "http://producer:19033",
                "dp_engine_id": {0: "p-engine"},
            }
            decoder = {"client": d}
            if not hasattr(proxy, "owned_pd_stream"):
                # Core 0.36 starts a producer task from the ASGI route. Send a
                # real serialized request, leaving both upstream clients local.
                state = proxy.app.state
                state.ready = asyncio.Event()
                state.ready.set()
                state.prefill_iterator = itertools.cycle([(producer, 0)])
                state.decode_clients = [decoder]
                state.decode_iterator = itertools.cycle([0])
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy",
                ) as client:
                    response = await client.post("/v1/chat/completions", json=data)
                    response.raise_for_status()
                    assert response.content == response_body
                    media = "text/event-stream" if stream else "application/json"
                    assert response.headers["content-type"].startswith(media)
                return
            chunks = [
                item
                async for item in proxy.owned_pd_stream(
                    lambda: proxy.send_request_to_service(
                        producer, 0, "/v1/chat/completions", data, "shared-uuid"
                    ),
                    lambda: proxy.stream_service_response(
                        producer,
                        0,
                        decoder,
                        "/v1/chat/completions",
                        data.copy(),
                        "shared-uuid",
                    ),
                )
            ]
            assert chunks == [response_body]

    asyncio.run(replay())
    p, ph = captured["producer"]
    d, dh = captured["decoder"]
    for field in ("messages", "cache_salt", "mm_processor_kwargs", "multi_modal_uuids",
                  "chat_template_kwargs", "tools", "tool_choice"):
        assert p[field] == d[field] == data[field]
    assert p["max_tokens"] == p["max_completion_tokens"] == 1
    assert not p["stream"] and "stream_options" not in p
    assert d["max_tokens"] == d["max_completion_tokens"] == 1200 and d["stream"] is stream
    assert d.get("stream_options") == data.get("stream_options")
    request_id = ph["x-request-id"]
    assert request_id and request_id == dh["x-request-id"]
    if hasattr(proxy, "owned_pd_stream"):
        assert request_id == "shared-uuid"
    assert p["kv_transfer_params"] == {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": f"xfer-{request_id}",
    }
    assert d["kv_transfer_params"] == {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "transfer_id": f"xfer-{request_id}",
        "remote_bootstrap_addr": "http://producer:19033",
        "remote_engine_id": "p-engine",
    }
    assert "kv_transfer_params" not in data and data["max_tokens"] == 1200
