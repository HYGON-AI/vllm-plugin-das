# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the isolated proxy patch. No real requests, devices or clocks."""
import asyncio
import importlib.util
import os
from pathlib import Path

import httpx
import pytest


@pytest.fixture(scope="module")
def proxy():
    source = os.environ.get("HY4_PD_PROXY_PATH")
    if not source:
        pytest.skip("Set HY4_PD_PROXY_PATH to the separate patched proxy")
    spec = importlib.util.spec_from_file_location("guarded_proxy", Path(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def simulate(coro):
    async def run():
        await asyncio.wait_for(coro, 3)
        await asyncio.sleep(0)
        assert not (asyncio.all_tasks() - {asyncio.current_task()})

    asyncio.run(run())


def test_p_error_interrupts_stalled_d(proxy, caplog):
    async def run():
        waiting = asyncio.Event()
        closed = asyncio.Event()

        async def p():
            await waiting.wait()
            raise httpx.ReadError("private transport details")

        async def d():
            try:
                waiting.set()
                await asyncio.Event().wait()
                yield b"unreachable"
            finally:
                closed.set()

        with pytest.raises(httpx.ReadError):
            await anext(proxy.owned_pd_stream(p, d, request_id="paired-id"))
        assert closed.is_set()

    simulate(run())
    assert "request_id=paired-id error_type=ReadError" in caplog.text
    assert "private transport details" not in caplog.text


def test_failed_d_joins_p(proxy):
    async def run():
        started = asyncio.Event()
        closed = asyncio.Event()

        async def p():
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

        async def d():
            await started.wait()
            raise RuntimeError("decode error")
            yield b"unreachable"

        with pytest.raises(RuntimeError, match="decode error"):
            await anext(proxy.owned_pd_stream(p, d))
        assert closed.is_set()

    simulate(run())


def test_parallel_start_and_ordered_chunks(proxy):
    async def run():
        ready = asyncio.Event()
        go = asyncio.Event()

        async def p():
            ready.set()
            await go.wait()

        async def d():
            await ready.wait()
            yield b"first"
            go.set()
            for i in range(2048):
                yield bytes([i % 256])

        data = [chunk async for chunk in proxy.owned_pd_stream(p, d)]
        assert data[0] == b"first"
        assert b"".join(data[1:]) == bytes(range(256)) * 8

    simulate(run())


def test_empty_d_does_not_hide_p_error(proxy):
    async def run():
        finished = asyncio.Event()

        async def p():
            await finished.wait()
            await asyncio.sleep(0)
            raise RuntimeError("prefill error")

        async def d():
            finished.set()
            return
            yield b""

        with pytest.raises(RuntimeError, match="prefill error"):
            await anext(proxy.owned_pd_stream(p, d))

    simulate(run())


def test_never_iterated(proxy):
    async def run():
        def unexpected():
            raise AssertionError("unconsumed stream created work")

        await proxy.owned_pd_stream(unexpected, unexpected).aclose()

    simulate(run())


def test_disconnect_during_send(proxy):
    async def run():
        started = asyncio.Event()
        exited = set()

        async def p():
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                exited.add("P")

        async def d():
            try:
                await started.wait()
                yield b"first"
                await asyncio.Event().wait()
            finally:
                exited.add("D")

        async def send(message):
            if message["type"] == "http.response.body":
                raise asyncio.CancelledError()

        async def receive():
            await asyncio.Event().wait()

        response = proxy.OwnedPDResponse(proxy.owned_pd_stream(p, d))
        with pytest.raises(asyncio.CancelledError):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        assert exited == {"P", "D"}

    simulate(run())


def test_cancel_before_first_chunk(proxy):
    async def run():
        ready = asyncio.Event()
        exited = set()

        async def p():
            try:
                await asyncio.Event().wait()
            finally:
                exited.add("P")

        async def d():
            try:
                ready.set()
                await asyncio.Event().wait()
                yield b"unreachable"
            finally:
                exited.add("D")

        task = asyncio.create_task(anext(proxy.owned_pd_stream(p, d)))
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert exited == {"P", "D"}

    simulate(run())


@pytest.mark.parametrize("failure", [False, True])
def test_proxy_endpoint_with_mock_transport(proxy, failure):
    import itertools
    import json

    async def run():
        state = proxy.app.state
        state.ready = asyncio.Event()
        state.ready.set()
        seen = {}
        d_started = asyncio.Event()
        d_closed = asyncio.Event()

        async def transport(req):
            host = req.url.host
            assert host not in seen
            seen[host] = (req.headers["x-request-id"], json.loads(req.content))
            if host == "producer":
                await d_started.wait()
                if failure:
                    raise httpx.ReadError("mock")
                return httpx.Response(200, json={"ok": True})
            try:
                d_started.set()
                if failure:
                    await asyncio.Event().wait()
                return httpx.Response(200, content=b"data: [DONE]\n\n")
            finally:
                d_closed.set()

        async with (
            httpx.AsyncClient(
                base_url="http://producer", transport=httpx.MockTransport(transport)
            ) as p,
            httpx.AsyncClient(
                base_url="http://decoder", transport=httpx.MockTransport(transport)
            ) as d,
            httpx.AsyncClient(
                base_url="http://proxy", transport=httpx.ASGITransport(app=proxy.app)
            ) as client,
        ):
            state.prefill_iterator = itertools.cycle([
                ({"client": p, "bootstrap_addr": "http://producer:19033",
                  "dp_engine_id": {0: "producer-0"}}, 0)
            ])
            state.decode_clients = [{"client": d}]
            state.decode_iterator = itertools.cycle([0])
            data = {"prompt": "hello", "max_tokens": 128, "stream": True}
            if failure:
                with pytest.raises(httpx.ReadError):
                    await client.post("/v1/completions", json=data)
            else:
                result = await client.post("/v1/completions", json=data)
                assert result.status_code == 200 and result.content == b"data: [DONE]\n\n"
            assert d_closed.is_set()
            assert seen["producer"][0] == seen["decoder"][0]
            assert seen["producer"][1]["max_tokens"] == 1
            assert seen["decoder"][1]["max_tokens"] == 128

    simulate(run())
