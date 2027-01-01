# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
"""Mooncake PD 请求路由 proxy（HCU 版）。

源自 vLLM 的 ``examples/disaggregated/mooncake_connector/
mooncake_connector_proxy.py``（v0.28.1-dev，commit 29071fe0e8）。
vLLM 本体不做改动，所有修复在本副本中实现。

相对上游的改动（见 qwen3_8-next-flash-PD/bug_record/BUG-002）：

1. ``_report_prefill_failure()``：prefill 腿是 fire-and-forget task，
   其异常原本无人 retrieve。任何失败（连接被重置、非 2xx、后端已死）
   都没有任何日志，唯一可见症状是 ``VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT``
   秒之后 P 侧报 "Timeout waiting for P side ready"。现在立即打印。

2. ``_stream_guarded_by_prefill()``：prefill 腿失败时立刻中止 decode 腿
   并关闭其流。此前 D 会一直挂在 ``WAITING_FOR_REMOTE_KVS`` 等一个永不
   到来的 KV，等满 abort 超时后在 ``kv_load_failure_policy=fail`` 下把
   整个 D 引擎打死（4 rank 全灭、栈需全重启）。实测：挂起请求在守卫
   触发后约 2s 内被释放，故障从"栈级毁坏"降级为"单请求失败"。

3. ``get_prefiller_info()``：bootstrap ``/query`` 与 ``/health`` 一起重试，
   并拒绝空的 dp_rank map。此前 ``/query`` 的瞬时错误会让 proxy 永久
   停在未就绪状态，所有请求返回 503，只能手工重启 proxy。

4. 诊断 ``print()`` 全部加 ``flush=True``：经 ``tee`` 落盘时 stdout 是块
   缓冲的，否则故障现场要等缓冲区满才可见。配合启动脚本的 ``python3 -u``。

首 token 直返使用普通 Mooncake PD 专用的内部标记，避免与 Layer Split 混用。
启用时请同步升级 P、D 和 proxy。若 /v1/models 未声明兼容的 P 和 V2 D
能力则回退普通 PD。客户端 SSE 字段仍为 ``hcu_first_token``。
代理每轮探测后等待 1 秒再刷新 P 端 DP 和 engine_id。探测失败的实例暂时
退出轮询，全部不可用时返回 503。重启到探测完成之间仍有短暂窗口，滚动
重启前应先排空在途请求。代理不会改写或重放已经选定路由的请求。
另外起栈前务必确认目标端口没有残留的旧实例前端——vLLM 的 API server 用
SO_REUSEPORT，残留前端会与新实例一起被内核分发连接，且照常回 /health 200
（见 BUG-002 §9.7）。
"""

import argparse
import asyncio
import ipaddress
import itertools
import math
import os
import urllib
import uuid
from contextlib import aclosing, asynccontextmanager, suppress
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import TypeAdapter, ValidationError

from hcu_vllm_das.first_token import FIRST_TOKEN_KEY, FIRST_TOKEN_VERSION
from hcu_vllm_das.mooncake_first_token_proxy import (
    FirstTokenBudgetError,
    eligible,
    stream_first_token,
)


_MIN_TOKENS = TypeAdapter(int)
_READINESS_PROBE_TIMEOUT_S = 5.0
_REFRESH_INTERVAL_S = 1.0
# Limit optional first-token admission work. Slow model discovery falls
# back to the ordinary PD path with the original decoder budget.
_MODEL_PROBE_TIMEOUT_S = 0.1
_model_probes: dict[tuple[int, int, str | None, str], asyncio.Task] = {}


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
        yielded = False
        for info in prefill_clients:
            for rank in range(info["dp_size"]):
                # A refresh may shrink the map between two yields. Pin the
                # current map for both legs (and any subsequent cleanup).
                if rank in info["dp_engine_id"]:
                    yielded = True
                    yield info.copy(), rank
        if not yielded:
            raise HTTPException(status_code=503, detail="No ready prefiller")


async def _probe_prefiller(info):
    try:
        async with asyncio.timeout(_READINESS_PROBE_TIMEOUT_S):
            response = await info["client"].get(
                "/health", timeout=_READINESS_PROBE_TIMEOUT_S
            )
            response.raise_for_status()
            response = await info["client"].get(
                info["bootstrap_addr"] + "/query", timeout=_READINESS_PROBE_TIMEOUT_S
            )
            response.raise_for_status()
            data = response.json()
            engines = {int(rank): entry["engine_id"] for rank, entry in data.items()}
            if (
                not engines
                or set(engines) != set(range(len(data)))
                or not all(isinstance(v, str) and v.strip() for v in engines.values())
                # D indexes workers by engine_id, independently of DP rank.
                or len(set(engines.values())) != len(engines)
            ):
                raise ValueError("invalid bootstrap DP engine map")
            return engines
    except Exception as exc:
        print(f"Prefiller {info['url']} unavailable: {exc!r}", flush=True)
        return {}


async def get_prefiller_info(prefill_clients: list, ready: asyncio.Event):
    if not prefill_clients:
        raise ValueError("At least one prefill server is required")
    while True:
        maps = await asyncio.gather(*(_probe_prefiller(p) for p in prefill_clients))
        # Publish a complete round without yielding. Never mutate an old map
        # held by an in-flight request, even when the DP count is unchanged.
        for info, engines in zip(prefill_clients, maps):
            if engines != info["dp_engine_id"] or info.get("dp_size") != len(engines):
                info.update(dp_engine_id=engines, dp_size=len(engines))
                print(f"Updated prefiller {info['url']}: dp_size={len(engines)}", flush=True)
        if any(maps):
            ready.set()
            return
        ready.clear()
        await asyncio.sleep(_REFRESH_INTERVAL_S)


async def _monitor_prefillers(prefill_clients, ready):
    while True:
        await get_prefiller_info(prefill_clients, ready)
        await asyncio.sleep(_REFRESH_INTERVAL_S)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    if not global_args.prefill or not global_args.decode:
        raise ValueError("At least one prefill and one decode server are required")
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    # Create prefill clients
    for i, (url, bootstrap_port) in enumerate(global_args.prefill):
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                    ),
                ),
                "url": url,
                "bootstrap_addr": make_http_path(hostname, bootstrap_port or 8998),
                "dp_engine_id": {},
                "dp_size": 0,
            }
        )

    # Create decode clients
    for i, url in enumerate(global_args.decode):
        parsed_url = urllib.parse.urlparse(url)
        hostname = maybe_wrap_ipv6_address(parsed_url.hostname)
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=url,
                    limits=httpx.Limits(
                        max_connections=None,
                        max_keepalive_connections=None,
                    ),
                ),
            }
        )

    bootstrap = asyncio.create_task(
        _monitor_prefillers(app.state.prefill_clients, app.state.ready)
    )

    # Initialize round-robin iterators
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Got {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )

    try:
        yield
    finally:
        bootstrap.cancel()
        with suppress(asyncio.CancelledError):
            await bootstrap
        for client_info in app.state.prefill_clients + app.state.decode_clients:
            await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    # Always use 127.0.0.1 as localhost binds to IPv6 which is blocked on CI
    parser.add_argument("--host", type=str, default="127.0.0.1")

    # For prefiller instances
    parser.add_argument(
        "--prefill",
        required=True,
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
        required=True,
        nargs=1,
        action="append",
        dest="decode_raw",
        metavar=("URL",),
        help="Decode server URL. Can be specified multiple times.",
    )

    args = parser.parse_args()
    args.prefill = _parse_prefill_urls(args.prefill_raw)
    args.decode = _parse_decode_urls(args.decode_raw)

    return args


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


def _validate_json_values(value: Any) -> None:
    """Reject values accepted by Python's JSON reader but not HTTPX's writer."""
    if isinstance(value, str):
        if not value.isascii():
            value.encode("utf-8")  # reject unpaired surrogates
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_json_values(key)
            _validate_json_values(item)
    elif isinstance(value, list):
        for item in value:
            if type(item) is not int:  # common case for token ID lists
                _validate_json_values(item)


def _validate_single_request(api: str, req_data: Any) -> None:
    """Reject multi-request fan-out that would share one transfer_id across sub-requests."""
    if not isinstance(req_data, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    for field in ("n", "best_of"):
        value = req_data.get(field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value != 1
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Mooncake PD proxy only supports {field}=1 per request "
                    f"(got {value!r})"
                ),
            )
    if api == "/v1/completions":
        prompt = req_data.get("prompt")
        # Core appends embeddings and prompts to the same input batch.
        # A flat token ID list represents a single prompt.
        embeds = req_data.get("prompt_embeds")
        num_inputs = len(embeds) if isinstance(embeds, list) else int(embeds is not None)
        if isinstance(prompt, list) and not all(
            isinstance(item, int) and not isinstance(item, bool) for item in prompt
        ):
            num_inputs += len(prompt)
        elif prompt is not None and prompt != []:
            num_inputs += 1
        if num_inputs > 1:
            raise HTTPException(
                status_code=400,
                detail="Mooncake PD proxy only supports a single prompt per request",
            )


async def send_request_to_service(
    client_info: dict, dp_rank: int, endpoint: str, req_data: dict, request_id: str
):
    """
    Send a request to a service using a client from the pool.
    """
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
    if "min_tokens" in req_data:
        # Both Core request models use a Pydantic int. Match their coercion
        # without truncating fractional values or changing D's original input.
        try:
            minimum = _MIN_TOKENS.validate_python(req_data["min_tokens"])
        except ValidationError:
            pass  # Leave invalid inputs for Core's normal error response.
        else:
            if minimum > 1:
                req_data["min_tokens"] = 1
    # Ordinary PD discards P's dummy token; force length-capped completion so
    # MooncakeConnectorScheduler always registers the KV send task even when
    # the placeholder token matches client stop criteria or EOS.
    req_data["ignore_eos"] = True
    req_data.pop("stop", None)
    req_data.pop("stop_token_ids", None)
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
    finally:
        await response.aclose()


async def stream_service_response(
    prefill_client_info: dict,
    prefill_dp_rank: int,
    decode_client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    downstream: StreamingResponse,
):
    """
    Asynchronously stream response from a service using a client from the pool.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }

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
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            # The error body is unavailable after the stream context exits.
            await response.aread()
            raise
        downstream.status_code = response.status_code
        if content_type := response.headers.get("content-type"):
            downstream.headers["content-type"] = content_type
        async for chunk in response.aiter_bytes():
            yield chunk


# With a full cache hit on D, the P task can outlive the response.
_prefill_tasks: set[asyncio.Task] = set()


def _report_prefill_failure(task: asyncio.Task, request_id: str) -> None:
    """Make every prefill failure visible, whoever notices it first.

    A prefill POST that is dropped (connection reset while a producer restarts,
    non-2xx, ...) leaves no trace of its own: the task is fire-and-forget, and
    if the decode leg happens to finish first (full prefix-cache hit on D) even
    the asyncio "Task exception was never retrieved" message is the only hint.
    """

    def _report(done: asyncio.Task) -> None:
        _prefill_tasks.discard(done)
        if done.cancelled():
            return
        exc = done.exception()
        if exc is not None:
            print(f"Prefill leg failed for request {request_id}: {exc!r}", flush=True)

    _prefill_tasks.add(task)
    task.add_done_callback(_report)


class _PrefillError(RuntimeError):
    pass


async def _stream_guarded_by_prefill(
    prefill_task: asyncio.Task,
    chunks,
    request_id: str,
):
    """Relay decode chunks, but fail fast if the prefill leg died.

    The prefill request is fired as a background task so it can overlap with
    the decode leg parking itself on the producer's KV. Without this guard a
    failed prefill POST is completely silent: the decoder waits out
    VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT (480s by default) for KV that will
    never be produced, the producer logs "Timeout waiting for P side ready",
    and with kv_load_failure_policy=fail that timeout kills the whole decode
    engine. Closing the decode stream here also lets the decoder abort the
    request instead of holding its blocks. See bug_record/BUG-002.
    """
    agen = chunks.__aiter__()
    chunk_task: asyncio.Future | None = None
    decode_completed = False
    try:
        while True:
            if not prefill_task.done():
                if chunk_task is None:
                    chunk_task = asyncio.ensure_future(agen.__anext__())
                await asyncio.wait(
                    {chunk_task, prefill_task}, return_when=asyncio.FIRST_COMPLETED
                )
            if prefill_task.done():
                if prefill_task.cancelled():
                    raise _PrefillError(f"prefill leg cancelled for request {request_id}")
                prefill_exc = prefill_task.exception()
                if prefill_exc is not None:
                    raise _PrefillError(
                        f"prefill leg failed for request {request_id}: "
                        f"{prefill_exc!r}"
                    ) from prefill_exc

            try:
                chunk = await chunk_task if chunk_task is not None else await agen.__anext__()
            except StopAsyncIteration:
                decode_completed = True
                return
            chunk_task = None
            yield chunk
    finally:
        if chunk_task is not None:
            chunk_task.cancel()
            with suppress(BaseException):
                await chunk_task
        with suppress(BaseException):
            await agen.aclose()
        if not decode_completed and not prefill_task.done():
            prefill_task.cancel()
            with suppress(BaseException):
                await prefill_task


class _PDResponse(StreamingResponse):
    """Wait for a guarded first byte before committing the downstream status."""

    async def _relay(self, scope, receive, send):
        async with aclosing(self.body_iterator) as chunks:
            try:
                first = await anext(chunks, None)
            except (httpx.HTTPError, _PrefillError) as exc:
                cause = exc.__cause__ if isinstance(exc, _PrefillError) else exc
                if isinstance(cause, httpx.HTTPStatusError):
                    upstream = cause.response
                    error = Response(
                        upstream.content,
                        status_code=upstream.status_code,
                        headers={
                            "content-type": upstream.headers.get(
                                "content-type", "application/json"
                            )
                        },
                    )
                else:
                    error = JSONResponse(
                        {"error": {"message": "Mooncake upstream request failed"}},
                        status_code=502,
                    )
                await error(scope, receive, send)
                return

            await send({
                "type": "http.response.start",
                "status": self.status_code,
                "headers": self.raw_headers,
            })

            async def send_chunk(chunk):
                # The first-token bridge yields text, ordinary PD yields bytes.
                if isinstance(chunk, str):
                    chunk = chunk.encode(self.charset)
                await send({"type": "http.response.body", "body": chunk, "more_body": True})

            if first is not None:
                await send_chunk(first)
            async for chunk in chunks:
                await send_chunk(chunk)
            await send({"type": "http.response.body", "body": b""})

    async def __call__(self, scope, receive, send):
        # Even on ASGI 2.4, a disconnect while waiting for KV may precede
        # the first send by minutes. Always observe it and close both legs.
        relay = asyncio.create_task(self._relay(scope, receive, send))
        listener = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            done, _ = await asyncio.wait(
                {relay, listener}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            for task in (relay, listener):
                if not task.done():
                    task.cancel()
            await asyncio.gather(relay, listener, return_exceptions=True)
        if self.background is not None:
            await self.background()


async def _model_limit(client_info: dict, model: str | None, role: str) -> int | None:
    """Share an in-flight lookup, never a completed deployment's limit."""
    # Shallow routing snapshots share the HTTP client and the engine map.
    # Replacing the latter on a restart isolates new requests immediately.
    key = (id(client_info["client"]), id(client_info.get("dp_engine_id")), model, role)
    task = _model_probes.get(key)
    if task is None or task.done():
        task = asyncio.create_task(_read_model_limit(client_info, model, role))
        _model_probes[key] = task

        def retire(done):
            if _model_probes.get(key) is done:
                del _model_probes[key]

        task.add_done_callback(retire)
    # Cancelling one caller must not abort admission for the other waiters.
    return await asyncio.shield(task)


async def _read_model_limit(client_info, model, role):
    try:
        async with asyncio.timeout(_MODEL_PROBE_TIMEOUT_S):
            response = await client_info["client"].get(
                "/v1/models",
                headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"},
                timeout=_MODEL_PROBE_TIMEOUT_S,
            )
        try:
            response.raise_for_status()
            payload = response.json()
        finally:
            await response.aclose()
    except (TimeoutError, httpx.HTTPError, ValueError):
        return None
    capability = payload.get(FIRST_TOKEN_KEY) if isinstance(payload, dict) else None
    if (
        not isinstance(capability, dict)
        or type(capability.get("version")) is not int
        or capability["version"] != FIRST_TOKEN_VERSION
        or capability.get(role) is not True
    ):
        return None
    cards = payload.get("data")
    if not isinstance(cards, list):
        return None
    # An omitted model selects the first served model in Core.
    for card in cards:
        if not isinstance(card, dict) or not card.get("id"):
            return None
        if model is None or card["id"] == model:
            limit = card.get("max_model_len")
            return limit if type(limit) is int and limit > 0 else None
    return None


async def _handle_completions(api: str, request: Request):
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")

    try:
        try:
            req_data = await request.json()
            _validate_json_values(req_data)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        # The final healthy P may have gone away while reading a slow upload.
        if not app.state.ready.is_set():
            raise HTTPException(status_code=503, detail="Service Unavailable")
        _validate_single_request(api, req_data)
        request_id = str(uuid.uuid4())

        # Get the next prefill client in round-robin fashion
        prefill_client_info, prefill_dp_rank = get_next_client(request.app, "prefill")

        decode_client_info = get_next_client(request.app, "decode")
        if eligible(api, req_data):
            # Do not reuse a limit from another worker/model or an earlier
            # deployment. Unknown or asymmetric limits require Core validation
            # on the ordinary path before sending any choice.
            model = req_data.get("model")
            p_limit, d_limit = await asyncio.gather(
                _model_limit(prefill_client_info, model, "producer"),
                _model_limit(decode_client_info, model, "consumer"),
            )
            if d_limit is not None and p_limit == d_limit:
                try:
                    chunks = stream_first_token(
                        prefill_client_info, prefill_dp_rank, decode_client_info,
                        api, req_data, request_id, max_model_len=d_limit,
                    )
                except FirstTokenBudgetError as exc:
                    return JSONResponse(
                        {"error": {
                            "message": str(exc), "type": "BadRequestError",
                            "param": "max_tokens", "code": 400,
                        }},
                        status_code=400,
                    )
                return _PDResponse(chunks, media_type="text/event-stream")

        async def generate_stream():
            # Start both legs inside the response lifetime so a cancelled
            # request cannot leave an unowned prefill POST behind.
            prefill_task = asyncio.create_task(
                send_request_to_service(
                    prefill_client_info, prefill_dp_rank, api, req_data, request_id
                )
            )
            _report_prefill_failure(prefill_task, request_id)
            decode = stream_service_response(
                prefill_client_info, prefill_dp_rank, decode_client_info,
                api, req_data, request_id, response,
            )
            guarded = _stream_guarded_by_prefill(prefill_task, decode, request_id)
            async with aclosing(guarded):
                async for chunk in guarded:
                    yield chunk

        response = _PDResponse(
            generate_stream(),
            media_type="text/event-stream" if req_data.get("stream") else "application/json",
        )
        return response

    except HTTPException:
        raise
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

    uvicorn.run(app, host=global_args.host, port=global_args.port)
