# SPDX-License-Identifier: Apache-2.0
"""Use a private loopback listener to check that only the P pool changes."""
import asyncio
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_idle_connection_policy(monkeypatch):
    path = os.environ.get("HY4_PD_FRESH_PROXY_PATH")
    if not path:
        pytest.skip("Set HY4_PD_FRESH_PROXY_PATH to the fresh-connection experiment")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    spec = importlib.util.spec_from_file_location("trial", Path(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    async def run():
        peers = {"p": [], "d": []}
        active = set()

        async def accept(reader, writer):
            current = asyncio.current_task()
            active.add(current)
            try:
                while first := await reader.readline():
                    endpoint = first.split()[1].decode()
                    if endpoint in ("/p", "/d"):
                        peers[endpoint[1:]].append(writer.get_extra_info("peername"))
                    while (line := await reader.readline()) not in (b"\r\n", b""):
                        pass
                    body = b'{"0":{"engine_id":"0"}}' if endpoint == "/query" else b"{}"
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: "
                                 + str(len(body)).encode() + b"\r\n\r\n" + body)
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()
                active.discard(current)

        async with await asyncio.start_server(accept, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            m.global_args = SimpleNamespace(prefill=[(url, port)], decode=[url])
            async with m.lifespan(m.app):
                state = m.app.state
                await asyncio.wait_for(state.ready.wait(), timeout=5)
                for _ in range(3):
                    await state.prefill_clients[0]["client"].get("/p")
                    await state.decode_clients[0]["client"].get("/d")
            await asyncio.wait_for(asyncio.gather(*active), timeout=5)
        assert len(peers["p"]) == len(peers["d"]) == 3
        assert len(set(peers["p"])) == 3
        assert len(set(peers["d"])) == 1

    asyncio.run(asyncio.wait_for(run(), timeout=12))
