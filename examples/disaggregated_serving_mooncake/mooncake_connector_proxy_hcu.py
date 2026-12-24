# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Mooncake PD 请求路由 proxy（HCU 版）。

源自 vLLM 的 ``examples/disaggregated/mooncake_connector/
mooncake_connector_proxy.py``（v0.28.1-dev，commit 29071fe0e8）。
vLLM 本体不做改动，所有修复在本副本中实现。

相对上游的改动（见 qwen3_8-next-flash-PD/bug_record/BUG-002）：

1. 标准 P/D 请求并行发送，收到首个非空 Decode 块后才返回 HTTP 200。
   首块前的上游错误返回对应状态码，流开始后出错则中断，不重放请求。
   只有 Decode 确认未建连且 Prefill 保留了 KV 时，才发送一次释放通知。

2. 响应结束或取消时清理两端任务和 Decode 流。设置
   ``DAS_MOONCAKE_DISCONNECT_RELAY=1`` 可在等待上游时主动监听断连。
   首 token 直返继续使用独立的交接协议。

3. ``get_prefiller_info()``：bootstrap ``/query`` 与 ``/health`` 一起重试，
   并拒绝空的 dp_rank map。此前 ``/query`` 的瞬时错误会让 proxy 永久
   停在未就绪状态，所有请求返回 503，只能手工重启 proxy。

4. 诊断 ``print()`` 全部加 ``flush=True``：经 ``tee`` 落盘时 stdout 是块
   缓冲的，否则故障现场要等缓冲区满才可见。配合启动脚本的 ``python3 -u``。

5. ``--timeout-keep-alive``（默认 ``65`` 秒）：uvicorn 默认的 5 秒
   keep-alive 短于常见客户端连接池超时（如 ``aiohttp`` 默认 15 秒），
   在多阶段压测或短间隔复用连接时容易让客户端写入已被对端关闭的半开连接，
   触发 ``ClientOSError`` / ``ServerDisconnectedError``。提高服务端默认
   keep-alive 超时并支持通过命令行参数覆盖。

注意：proxy 启动时会缓存各 P 的 engine_id，**P 重启后必须重启本 proxy**。
另外起栈前务必确认目标端口没有残留的旧实例前端——vLLM 的 API server 用
SO_REUSEPORT，残留前端会与新实例一起被内核分发连接，且照常回 /health 200
（见 BUG-002 §9.7）。
"""

import argparse
import asyncio
import ipaddress
import itertools
import os
import urllib
import uuid
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

try:
    from hcu_vllm_das.mooncake_first_token_proxy import (
        _release,
        eligible,
        stream_first_token,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ("hcu_vllm_das", "hcu_vllm_das.mooncake_first_token_proxy"):
        raise
    print("Mooncake first-token extension unavailable, using standard P/D streaming.", flush=True)
    eligible = _release = None


def maybe_wrap_ipv6_address(address: str) -> str:
    try:
        ipaddress.IPv6Address(address)
        return f"[{address}]"
    except ValueError:
        return address


def make_http_path(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def prefiller_cycle(prefill_clients: list[Any]):
    while True:
        for prefill_client in prefill_clients:
            for i in range(prefill_client["dp_size"]):
                yield prefill_client, i


async def get_prefiller_info(prefill_clients: list, ready: asyncio.Event):
    for prefill_client in prefill_clients:
        while True:
            try:
                # Wait for prefill service to be ready
                response = await prefill_client["client"].get("/health")
                response.raise_for_status()

                # The bootstrap /query has to be retried together with
                # /health: the bootstrap server and the API server come up at
                # different times, so a transient error here used to leave the
                # proxy permanently un-ready (every request answered 503 until
                # the proxy was restarted by hand).
                response = await prefill_client["client"].get(
                    prefill_client["bootstrap_addr"] + "/query"
                )
                response.raise_for_status()
                data = response.json()
                if not data:
                    raise RuntimeError(
                        f"bootstrap {prefill_client['bootstrap_addr']} returned "
                        "an empty dp_rank map"
                    )
            except Exception as e:
                print(f"Waiting for prefiller {prefill_client['url']}: {e!r}", flush=True)
                await asyncio.sleep(1)
                continue
            break

        for dp_rank, dp_entry in data.items():
            prefill_client["dp_engine_id"][int(dp_rank)] = dp_entry["engine_id"]
        dp_size = len(data)
        prefill_client["dp_size"] = dp_size
        print(f"Inited prefiller {prefill_client['url']} with dp_size={dp_size}", flush=True)

    ready.set()
    print("All prefiller instances are ready.", flush=True)


def _upstream_client(url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=url,
        timeout=httpx.Timeout(None, connect=10.0, write=60.0, read=900.0),
        limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=128, keepalive_expiry=5.0
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    # Create prefill clients
    for url, bootstrap_port in global_args.prefill:
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.prefill_clients.append(
            {
                "client": _upstream_client(url),
                "url": url,
                "bootstrap_addr": make_http_path(hostname, bootstrap_port or 8998),
                "dp_engine_id": {},
            }
        )

    for url in global_args.decode:
        app.state.decode_clients.append({"client": _upstream_client(url)})

    asyncio.create_task(get_prefiller_info(app.state.prefill_clients, app.state.ready))

    # Initialize round-robin iterators
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Got {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )

    yield

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


DEFAULT_TIMEOUT_KEEP_ALIVE = 65


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    # Always use 127.0.0.1 as localhost binds to IPv6 which is blocked on CI
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument(
        "--timeout-keep-alive",
        type=int,
        default=DEFAULT_TIMEOUT_KEEP_ALIVE,
        help=(
            "Close idle HTTP keep-alive connections after this many seconds "
            "(default: 65, exceeding common client pool timeouts such as "
            "aiohttp's 15s default to avoid stale-connection write errors)."
        ),
    )

    # For prefiller instances
    parser.add_argument(
        "--prefill",
        nargs="+",
        action="append",
        dest="prefill_raw",
        metavar=("URL", "bootstrap_port"),
        help=(
            "Prefill server URL and optional bootstrap port. "
            "Can be specified multiple times. "
            "Format: --prefill URL [BOOTSTRAP_PORT]. "
            "BOOTSTRAP_PORT can be a port number, "
            "'none', or omitted (defaults to none)."
        ),
    )

    # For decoder instances
    parser.add_argument(
        "--decode",
        nargs=1,
        action="append",
        dest="decode_raw",
        metavar=("URL",),
        help="Decode server URL. Can be specified multiple times.",
    )

    args = parser.parse_args(argv)
    if args.timeout_keep_alive < 0:
        parser.error("--timeout-keep-alive must be non-negative")
    args.prefill = _parse_prefill_urls(args.prefill_raw)
    args.decode = _parse_decode_urls(args.decode_raw)

    return args


def uvicorn_run_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "host": args.host,
        "port": args.port,
        "timeout_keep_alive": args.timeout_keep_alive,
    }


# From sglang router_args.py
def _parse_prefill_urls(prefill_list):
    """Parse prefill URLs from --prefill arguments.

    Format: --prefill URL [BOOTSTRAP_PORT]
    Example:
        --prefill http://prefill1:8080 9000  # With bootstrap port
        --prefill http://prefill2:8080 none  # Explicitly no bootstrap port
        --prefill http://prefill3:8080       # Defaults to no bootstrap port
    """
    if not prefill_list:
        return []

    prefill_urls = []
    for prefill_args in prefill_list:
        url = prefill_args[0]

        # Handle optional bootstrap port
        if len(prefill_args) >= 2:
            bootstrap_port_str = prefill_args[1]
            # Handle 'none' as None
            if bootstrap_port_str.lower() == "none":
                bootstrap_port = None
            else:
                try:
                    bootstrap_port = int(bootstrap_port_str)
                except ValueError as e:
                    raise ValueError(
                        f"Invalid bootstrap port: {bootstrap_port_str}. Must be a number or 'none'"  # noqa: E501
                    ) from e
        else:
            # No bootstrap port specified, default to None
            bootstrap_port = None

        prefill_urls.append((url, bootstrap_port))

    return prefill_urls


def _parse_decode_urls(decode_list):
    """Parse decode URLs from --decode arguments.

    Format: --decode URL
    Example: --decode http://decode1:8081 --decode http://decode2:8081
    """
    if not decode_list:
        return []

    # decode_list is a list of single-element lists due to nargs=1
    return [url[0] for url in decode_list]


def get_next_client(app, service_type: str):
    """
    Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: Either 'prefill' or 'decode'

    Returns:
        The next client to use
    """
    if service_type == "prefill":
        return next(app.state.prefill_iterator)
    elif service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_service(
    client_info: dict, dp_rank: int, endpoint: str, req_data: dict, request_id: str
) -> bool:
    """Return whether the one-token prefill retained KV for Decode."""
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": f"xfer-{request_id}",
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "X-data-parallel-rank": str(dp_rank),
    }

    response = await client_info["client"].post(
        endpoint, json=req_data, headers=headers
    )
    try:
        response.raise_for_status()
        try:
            choices = response.json()["choices"]
            return any(choice["finish_reason"] == "length" for choice in choices)
        except (ValueError, KeyError, TypeError) as exc:
            raise httpx.RemoteProtocolError("Invalid prefill response") from exc
    finally:
        await response.aclose()


async def stream_service_response(
    prefill_client_info: dict,
    prefill_dp_rank: int,
    decode_client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
):
    """
    Asynchronously stream response from a service using a client from the pool.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }

    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": prefill_client_info["bootstrap_addr"],
        "remote_engine_id": prefill_client_info["dp_engine_id"][prefill_dp_rank],
        "transfer_id": f"xfer-{request_id}",
    }

    async with decode_client_info["client"].stream(
        "POST", endpoint, json=req_data, headers=headers
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


class PairedResponse(StreamingResponse):
    """Own the standard P/D requests and defer success until Decode yields data."""

    def __init__(self, prefill, decode, request_id, route, media_type, release):
        super().__init__(
            decode, media_type=media_type, headers={"X-Request-Id": request_id}
        )
        self.prefill = prefill
        self.release = release
        self.request_id = request_id
        self.route = route

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or os.getenv("DAS_MOONCAKE_DISCONNECT_RELAY") != "1"
        ):
            return await super().__call__(scope, receive, send)
        stream = asyncio.create_task(self.stream_response(send))
        disconnected = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait(
                (stream, disconnected), return_when=asyncio.FIRST_COMPLETED
            )
            if stream in done:
                await stream
            else:
                await disconnected
        finally:
            for task in (stream, disconnected):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stream, disconnected, return_exceptions=True)
        if self.background is not None:
            await self.background()

    async def _release_if_pinned(self, prefill):
        # Bound the wait for P and the best-effort notification to D together.
        try:
            with anyio.fail_after(12):
                if await prefill:
                    await self.release()
        except Exception as exc:
            print(f"KV cleanup failed xfer-{self.request_id}: {exc!r}", flush=True)

    async def stream_response(self, send):
        prefill = asyncio.create_task(self.prefill())
        decode = None
        started = False
        leg = "decode"
        try:
            while True:
                decode = asyncio.create_task(anext(self.body_iterator))
                if not prefill.done():
                    await asyncio.wait(
                        (prefill, decode), return_when=asyncio.FIRST_COMPLETED
                    )
                if prefill.done():
                    leg = "prefill"
                    prefill.result()
                    leg = "decode"
                try:
                    chunk = await decode
                except StopAsyncIteration:
                    if not started:
                        raise httpx.RemoteProtocolError("Empty decode response")
                    # Decode may finish first on a full prefix hit.
                    leg = "prefill"
                    await prefill
                    break
                if not chunk:
                    continue
                if not started:
                    await send({
                        "type": "http.response.start",
                        "status": 200,
                        "headers": self.raw_headers,
                    })
                    started = True
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        except httpx.HTTPError as exc:
            print(
                f"transfer=xfer-{self.request_id} {self.route} failed={leg} "
                f"started={started} error={exc!r}", flush=True,
            )
            if started:
                # Do not turn a truncated stream into a successful response.
                raise
            # A read/write error can mean D already accepted the transfer.
            # Never replay the POST or release KV on an ambiguous failure.
            if leg == "decode" and isinstance(
                exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
            ):
                await self._release_if_pinned(prefill)
            code = 504 if isinstance(exc, httpx.TimeoutException) else 502
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.is_error:
                code = exc.response.status_code
            error = JSONResponse(
                {"error": {"message": f"{leg} upstream failed", "request_id": self.request_id}},
                status_code=code,
                headers={"X-Request-Id": self.request_id},
            )
            await send({
                "type": "http.response.start", "status": code, "headers": error.raw_headers
            })
            await send({"type": "http.response.body", "body": error.body})
        finally:
            with anyio.CancelScope(shield=True):
                tasks = [task for task in (prefill, decode) if task is not None]
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await self.body_iterator.aclose()


async def _handle_completions(api: str, request: Request):
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")

    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())

        # Get the next prefill client in round-robin fashion
        prefill_client_info, prefill_dp_rank = get_next_client(request.app, "prefill")

        decode_client_info = get_next_client(request.app, "decode")
        if eligible is not None and eligible(api, req_data):
            return StreamingResponse(
                stream_first_token(
                    prefill_client_info,
                    prefill_dp_rank,
                    decode_client_info,
                    api,
                    req_data,
                    request_id,
                ),
                media_type="text/event-stream",
            )

        route = (
            f"prefill={prefill_client_info['url']} rank={prefill_dp_rank} "
            f"decode={decode_client_info['client'].base_url}"
        )

        async def release():
            if _release is None:
                print(f"KV release unavailable xfer-{request_id} {route}", flush=True)
                return
            await _release(
                prefill_client_info,
                prefill_dp_rank,
                dict(decode_client_info, model=req_data.get("model")),
                "/v1/completions",
                request_id,
            )
            print(f"KV release requested xfer-{request_id} {route}", flush=True)

        return PairedResponse(
            prefill=lambda: send_request_to_service(
                prefill_client_info, prefill_dp_rank, api, req_data, request_id
            ),
            decode=stream_service_response(
                prefill_client_info, prefill_dp_rank, decode_client_info,
                api, req_data, request_id,
            ),
            request_id=request_id,
            route=route,
            media_type="text/event-stream" if req_data.get("stream") else "application/json",
            release=release,
        )

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint", flush=True)
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, **uvicorn_run_kwargs(global_args))
