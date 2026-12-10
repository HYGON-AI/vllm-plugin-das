# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Start the standalone Mooncake PD Router with P-first-token streaming."""

import argparse
import asyncio
import hmac
import ipaddress
import itertools
import json
import logging
import os
import time
import urllib
import uuid
from contextlib import aclosing, asynccontextmanager
from typing import Annotated, Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from starlette.requests import ClientDisconnect

from hcu_vllm_das.mooncake_first_token import (
    KV_CLEANUP_HEADER, PRODUCER_ENGINE_HEADER, PROMPT_DIGEST_KEY, prompt_digest,
)
from hcu_vllm_das.mooncake_first_token_proxy import (
    DEFAULT_KV_CLEANUP_TIMEOUT,
    DecodeContextUnavailable,
    InvalidDecodeContext,
    PrefillRequestNotDelivered,
    RequestDelivery,
    eligible,
    schedule_kv_release,
    stream_first_token,
    upstream_headers,
)


logger = logging.getLogger(__name__)
TTFT_PROBE = os.environ.get("PD_TTFT_PROBE") == "1"
KV_RELEASE_SHUTDOWN_TIMEOUT = 10
BOOTSTRAP_REQUEST_TIMEOUT = 10
PREFILL_REFRESH_INTERVAL = 2
DECODE_METADATA_TTL = 30
MIN_TOKENS_ADAPTER = TypeAdapter(int)
BOOL_ADAPTER = TypeAdapter(bool)
TokenID = Annotated[int, Field(ge=0)]
COMPLETION_PROMPT = TypeAdapter(list[TokenID] | list[list[TokenID]] | str | list[str] | None)


class StreamOptions(BaseModel):
    # Match the vLLM API's optional, coercible booleans without importing its engine.
    include_usage: bool | None = False
    continuous_usage_stats: bool | None = False


class PrefillEngineEntry(BaseModel):
    engine_id: str = Field(min_length=1)


PREFILL_ENGINE_ENTRIES = TypeAdapter(dict[int, PrefillEngineEntry])


def stream_options_error(data):
    options = data.get("stream_options")
    if options and not data.get("stream"):
        return "Stream options can only be defined when `stream=True`."
    if options is not None:
        try:
            StreamOptions.model_validate(options)
        except ValidationError as exc:
            error = exc.errors(include_url=False, include_input=False)[0]
            field = ".".join(("stream_options", *map(str, error["loc"])))
            return f"{field}: {error['msg']}"
    return None


def pd_fanout_field(endpoint, data):
    for field in ("n", "best_of"):
        if (value := data.get(field)) is not None:
            try:
                if MIN_TOKENS_ADAPTER.validate_python(value) > 1:
                    return field
            except ValidationError:
                continue
    if (beam_search := data.get("use_beam_search")) is not None:
        try:
            if BOOL_ADAPTER.validate_python(beam_search):
                return "use_beam_search"
        except ValidationError:
            pass
    if endpoint == "/v1/completions":
        prompt = data.get("prompt")
        if isinstance(prompt, list):
            # Match CompletionRequest's union order and Pydantic coercion.
            try:
                prompt = COMPLETION_PROMPT.validate_python(prompt)
            except ValidationError:
                return "prompt"
            prompt_count = 1 if prompt and isinstance(prompt[0], int) else len(prompt)
        else:
            prompt_count = int(prompt is not None)
        if prompt_count > 1:
            return "prompt"
        embeds = data.get("prompt_embeds")
        embed_count = len(embeds) if isinstance(embeds, list) else int(embeds is not None)
        if prompt_count + embed_count > 1:
            return "prompt_embeds"
    return None


def parameter_error(message, param):
    return JSONResponse({"error": {"message": message, "type": "BadRequestError",
                                   "param": param, "code": 400}}, status_code=400)


def trace_ttft(event, **values):
    print("PD_TTFT " + json.dumps({"event": event, **values}), flush=True)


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
            for rank in tuple(prefill_client["dp_engine_id"]):
                if rank in prefill_client["dp_engine_id"]:
                    yield prefill_client, rank


async def read_prefill_engines(prefill_client):
    response = await prefill_client["client"].get(
        prefill_client["bootstrap_addr"] + "/query", timeout=BOOTSTRAP_REQUEST_TIMEOUT
    )
    response.raise_for_status()
    data = PREFILL_ENGINE_ENTRIES.validate_python(response.json())
    if not data or data.keys() != set(range(len(data))):
        raise ValueError("Incomplete Prefill bootstrap topology")
    return {rank: entry.engine_id for rank, entry in data.items()}


async def get_prefiller_info(prefill_clients: list, ready: asyncio.Event):
    for prefill_client in prefill_clients:
        while True:
            try:
                # Wait for prefill service to be ready
                response = await prefill_client["client"].get("/health", timeout=BOOTSTRAP_REQUEST_TIMEOUT)
                response.raise_for_status()
                engines = await read_prefill_engines(prefill_client)
                break
            except (httpx.HTTPError, ValueError):
                pass
            await asyncio.sleep(1)

        prefill_client["dp_engine_id"] = engines
        prefill_client["dp_size"] = len(engines)
        print(f"Inited prefiller {prefill_client['url']} with dp_size={len(engines)}")

    ready.set()
    print("All prefiller instances are ready.")


async def refresh_prefill_engines(prefill_client, ready):
    await ready.wait()
    while True:
        await asyncio.sleep(PREFILL_REFRESH_INTERVAL)
        try:
            prefill_client["dp_engine_id"] = await read_prefill_engines(prefill_client)
        except (httpx.HTTPError, ValueError):
            logger.debug("Prefill bootstrap refresh failed for %s", prefill_client["url"], exc_info=True)


async def read_decode_contexts(decode):
    try:
        client = decode["client"]
        response = await client.get("/v1/models", headers=upstream_headers("model-discovery"),
                                    timeout=BOOTSTRAP_REQUEST_TIMEOUT, follow_redirects=False)
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ValueError("Invalid Decode model discovery response")
        cached = {row["id"]: length for row in rows if isinstance(row, dict)
                  and not row.get("parent") and isinstance(row.get("id"), str)
                  and type(length := row.get("max_model_len")) is int
                  and length > 0}
        if not cached:
            raise ValueError("Decode model context length is unavailable")
        # Only base model names are stable. D validates dynamic adapters per request.
        return cached
    except (httpx.HTTPError, ValueError) as exc:
        raise DecodeContextUnavailable("Could not discover the decode context length") from exc


async def refresh_decode_contexts(decode):
    cached = await read_decode_contexts(decode)
    decode["model_contexts"] = (cached, time.monotonic() + DECODE_METADATA_TTL)
    return cached


async def decode_context_limit(decode, model):
    cached, expires_at = decode.get("model_contexts", ({}, 0))
    if time.monotonic() >= expires_at:
        query = decode.get("model_context_query")
        if query is None:
            query = asyncio.create_task(refresh_decode_contexts(decode))
            decode["model_context_query"] = query
            decode["model_context_waiters"] = 0
        decode["model_context_waiters"] += 1
        try:
            cached = await asyncio.shield(query)
        finally:
            decode["model_context_waiters"] -= 1
            if not decode["model_context_waiters"]:
                del decode["model_context_query"], decode["model_context_waiters"]
                if not query.done():
                    query.cancel()
                    await asyncio.gather(query, return_exceptions=True)
                elif not query.cancelled():
                    query.exception()
    if model is None or model == "":
        return next(iter(cached.values()))
    if not isinstance(model, str):
        raise InvalidDecodeContext("model must be a string or null", "model")
    if model in cached:
        return cached[model]
    # D can resolve and load a runtime adapter even when it is not listed yet.
    response = await decode["client"].post(
        "/tokenize", json={"model": model, "prompt": "."},
        headers=upstream_headers("model-validation"), timeout=BOOTSTRAP_REQUEST_TIMEOUT, follow_redirects=False,
    )
    response.raise_for_status()
    try:
        limit = response.json()["max_model_len"]
        if type(limit) is not int or limit <= 0:
            raise ValueError("Invalid Decode context length")
    except (KeyError, TypeError, ValueError) as exc:
        raise DecodeContextUnavailable("Could not discover the decode context length") from exc
    return limit


def start_prefill_task(tasks, coroutine, *, name):
    task = asyncio.create_task(coroutine, name=name)
    tasks.add(task)

    def finished(task):
        tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("%s failed", task.get_name(), exc_info=error)

    task.add_done_callback(finished)
    return task


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to handle startup and shutdown events."""
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()
    app.state.prefill_tasks = set()
    app.state.kv_release_tasks = set()
    app.state.kv_cleanup_timeout = getattr(global_args, "kv_cleanup_timeout", DEFAULT_KV_CLEANUP_TIMEOUT)

    # Create prefill clients
    for url, bootstrap_port in global_args.prefill:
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
            }
        )

    # Create decode clients
    for url in global_args.decode:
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

    # Initialize round-robin iterators
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Got {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients."
    )

    start_prefill_task(
        app.state.prefill_tasks,
        get_prefiller_info(app.state.prefill_clients, app.state.ready),
        name="Mooncake prefill discovery",
    )
    refresh_tasks = [asyncio.create_task(refresh_prefill_engines(client, app.state.ready))
                     for client in app.state.prefill_clients]
    try:
        yield
    finally:
        for task in refresh_tasks:
            task.cancel()
        await asyncio.gather(*refresh_tasks, return_exceptions=True)
        # Release tasks may still be waiting for their producer to finish.
        if release_tasks := tuple(app.state.kv_release_tasks):
            _, pending = await asyncio.wait(release_tasks, timeout=KV_RELEASE_SHUTDOWN_TIMEOUT)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        tasks = tuple(app.state.prefill_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        for client_info in (*app.state.prefill_clients, *app.state.decode_clients):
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
        nargs="+",
        action="append",
        required=True,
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
        required=True,
        dest="decode_raw",
        metavar=("URL",),
        help="Decode server URL. Can be specified multiple times.",
    )

    parser.add_argument("--kv-cleanup-timeout", type=float, default=DEFAULT_KV_CLEANUP_TIMEOUT,
                        help="Total seconds for background KV cleanup after a request ends.")
    args = parser.parse_args()
    if not 0 < args.kv_cleanup_timeout < float("inf"):
        parser.error("--kv-cleanup-timeout must be a positive finite number")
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
    """Get the next client in round-robin fashion.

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
):
    """Send a request to a service using a client from the pool."""
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": f"xfer-{request_id}",
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    # The producer only generates one token. The original minimum stays on D.
    if "min_tokens" in req_data:
        try:
            min_tokens = MIN_TOKENS_ADAPTER.validate_python(req_data["min_tokens"])
        except ValidationError:
            pass
        else:
            if min_tokens > req_data["max_tokens"]:
                req_data["min_tokens"] = req_data["max_tokens"]
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = upstream_headers(request_id, dp_rank)
    headers[PRODUCER_ENGINE_HEADER] = client_info["dp_engine_id"][dp_rank]

    started = time.monotonic_ns() if TTFT_PROBE else None
    delivery = RequestDelivery()
    try:
        response = await client_info["client"].post(
            endpoint, json=req_data, headers=headers, extensions={"trace": delivery.trace}, follow_redirects=False,
        )
        try:
            completed = time.monotonic_ns() if TTFT_PROBE else None
            response.raise_for_status()
            if TTFT_PROBE:
                usage = response.json().get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                trace_ttft("p_http_complete", request_id=request_id,
                           transfer_id=f"xfer-{request_id}", started_ns=started,
                           completed_ns=completed, prompt_tokens=usage.get("prompt_tokens"),
                           cached_tokens=details.get("cached_tokens"))
        finally:
            await response.aclose()
    except Exception as error:
        if TTFT_PROBE:
            trace_ttft("p_http_error", request_id=request_id,
                       transfer_id=f"xfer-{request_id}", error=type(error).__name__)
        if delivery.failed_before_delivery(error):
            raise PrefillRequestNotDelivered(str(error)) from error
        raise


def upstream_response_headers(response):
    return {name: response.headers[name] for name in (
        "content-type", "retry-after", "www-authenticate",
    ) if name in response.headers}


async def wait_for_disconnect(receive):
    while (await receive())["type"] != "http.disconnect":
        pass


async def await_or_disconnect(awaitable, receive):
    work = asyncio.create_task(awaitable)
    disconnect = asyncio.create_task(wait_for_disconnect(receive))
    try:
        done, _ = await asyncio.wait((work, disconnect), return_when=asyncio.FIRST_COMPLETED)
        if disconnect in done:
            disconnect.result()
            raise ClientDisconnect()
        return work.result()
    finally:
        for task in (work, disconnect):
            if not task.done():
                task.cancel()
        await asyncio.gather(work, disconnect, return_exceptions=True)


class DisconnectAwareStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        async def send_to_client(message):
            try:
                await send(message)
            except OSError as exc:
                raise ClientDisconnect() from exc

        # ASGI 2.4's send-side error arrives only on the next write. A D
        # stream stuck in a read also needs an active disconnect listener.
        streaming = asyncio.create_task(self.stream_response(send_to_client))
        disconnect = asyncio.create_task(wait_for_disconnect(receive))
        tasks = (streaming, disconnect)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                disconnect.result()
            else:
                streaming.result()
        except ClientDisconnect:
            pass
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if self.background is not None:
            await self.background()


class FirstTokenStreamingResponse(DisconnectAwareStreamingResponse):
    def __init__(self, stream, request_id):
        super().__init__(stream, media_type="text/event-stream")
        self.request_id = request_id

    async def __call__(self, scope, receive, send):
        async with aclosing(self.body_iterator) as stream:
            try:
                first = await await_or_disconnect(anext(stream), receive)
            except ClientDisconnect:
                return
            except httpx.HTTPStatusError as exc:
                response = forward_upstream_error(exc.response, self.request_id)
                await response(scope, receive, send)
                return
            except InvalidDecodeContext as exc:
                await parameter_error(str(exc), exc.parameter)(scope, receive, send)
                return
            except DecodeContextUnavailable as exc:
                await upstream_transport_error(str(exc), self.request_id)(scope, receive, send)
                return
            except Exception:
                logger.exception("Mooncake prefill request %s failed", self.request_id)
                response = JSONResponse({"error": {"message": "Mooncake prefill request failed",
                                                   "type": "server_error", "code": 502,
                                                   "request_id": self.request_id}}, status_code=502)
                await response(scope, receive, send)
                return

            async def chunks():
                yield first
                async for chunk in stream:
                    yield chunk

            self.body_iterator = chunks()
            await super().__call__(scope, receive, send)


class DecodeStreamingResponse(DisconnectAwareStreamingResponse):
    def __init__(self, upstream, headers, first, remaining):
        self.upstream = upstream

        async def chunks():
            if first is not None:
                yield first
                async for chunk in remaining:
                    yield chunk

        super().__init__(chunks(), status_code=upstream.status_code, headers=headers)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.upstream.aclose()


def upstream_transport_error(message, request_id, status=502):
    return JSONResponse({"error": {"message": message, "type": "server_error",
                                   "code": status, "request_id": request_id}}, status_code=status)


def forward_upstream_error(upstream, request_id):
    if upstream.is_redirect:
        return upstream_transport_error("Upstream service returned an unsupported redirect", request_id)
    return Response(upstream.content, status_code=upstream.status_code,
                    headers=upstream_response_headers(upstream))


async def get_decode_response(
    prefill_client_info: dict,
    prefill_dp_rank: int,
    decode_client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    prefill_task: asyncio.Task,
    cleanup_tasks: set,
    cleanup_timeout=DEFAULT_KV_CLEANUP_TIMEOUT,
    expected_prompt=None,
):
    """Read D's status before FastAPI sends the downstream response headers."""
    transfer_id = f"xfer-{request_id}"
    headers = upstream_headers(request_id)
    headers[KV_CLEANUP_HEADER] = transfer_id

    req_data["kv_transfer_params"] = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": prefill_client_info["bootstrap_addr"],
        "remote_engine_id": prefill_client_info["dp_engine_id"][prefill_dp_rank],
        "transfer_id": transfer_id,
    }

    if expected_prompt is not None:
        req_data["kv_transfer_params"][PROMPT_DIGEST_KEY] = expected_prompt

    def release_after_prefill():
        schedule_kv_release(
            prefill_task, prefill_client_info, prefill_dp_rank, decode_client_info,
            request_id, cleanup_tasks, cleanup_timeout=cleanup_timeout,
        )

    delivery = RequestDelivery()
    client = decode_client_info["client"]
    request = client.build_request(
        "POST", endpoint, json=req_data, headers=headers, extensions={"trace": delivery.trace}
    )
    try:
        response = await client.send(request, stream=True, follow_redirects=False)
    except (asyncio.CancelledError, httpx.TransportError) as error:
        if not delivery.failed_before_delivery(error):
            raise
        release_after_prefill()
        if isinstance(error, asyncio.CancelledError):
            raise
        return upstream_transport_error("Could not connect to the decode service", request_id)
    streaming_response = None
    try:
        if response.is_redirect:
            release_after_prefill()
            return upstream_transport_error("Decode service returned an unsupported redirect", request_id)
        if response.is_error and response.headers.get(KV_CLEANUP_HEADER) != transfer_id:
            release_after_prefill()
        response_headers = upstream_response_headers(response)
        if req_data.get("stream") and response.is_success:
            # D can send HTTP 200 while it is still waiting for P's KV.
            chunks = response.aiter_bytes()
            first = await anext(chunks, None)
            streaming_response = DecodeStreamingResponse(response, response_headers, first, chunks)
            return streaming_response
        return Response(await response.aread(), status_code=response.status_code, headers=response_headers)
    finally:
        if streaming_response is None:
            await response.aclose()


async def wait_for_legacy_response(prefill_task, decode_request, request_id, receive):
    decode_task = asyncio.create_task(decode_request)
    disconnect = asyncio.create_task(wait_for_disconnect(receive))
    pending = {prefill_task, decode_task, disconnect}
    forwarded = False
    try:
        while True:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                disconnect.result()
                return None
            if prefill_task in done and not prefill_task.cancelled():
                error = prefill_task.exception()
                if isinstance(error, httpx.HTTPStatusError):
                    return forward_upstream_error(error.response, request_id)
                if isinstance(error, PrefillRequestNotDelivered):
                    return upstream_transport_error("Could not connect to the prefill service", request_id)
                # A transport error after delivery can still leave KV for D.
            if decode_task in done:
                try:
                    response = decode_task.result()
                except httpx.TimeoutException:
                    return upstream_transport_error("Timed out waiting for the decode service", request_id, 504)
                except httpx.RequestError:
                    logger.warning("Decode transport failed for %s", request_id, exc_info=True)
                    return upstream_transport_error("Decode service transport failed", request_id)
                forwarded = True
                return response
    finally:
        disconnect.cancel()
        if not forwarded:
            decode_task.cancel()
        result, _ = await asyncio.gather(decode_task, disconnect, return_exceptions=True)
        if not forwarded and isinstance(result, DecodeStreamingResponse):
            await result.upstream.aclose()


async def render_legacy_prompt(decode, endpoint, data, request_id):
    # Use D's native template, context limit and truncation side. The client
    # cannot supply handoff metadata to either the preflight or generation.
    render_data = data.copy()
    render_data.pop("kv_transfer_params", None)
    response = await decode["client"].post(
        endpoint + "/mooncake-prompt", json=render_data, headers=upstream_headers(request_id),
        timeout=BOOTSTRAP_REQUEST_TIMEOUT, follow_redirects=False,
    )
    response.raise_for_status()
    ids = response.json()["prompt_token_ids"]
    if not isinstance(ids, list) or not ids or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError("Invalid Decode prompt token IDs")
    return ids


class LegacyProxyResponse(Response):
    def __init__(self, state, prefill, dp_rank, decode, api, data, request_id):
        super().__init__()
        self.state = state
        self.prefill, self.dp_rank, self.decode = prefill, dp_rank, decode
        self.api, self.data, self.request_id = api, data, request_id

    async def __call__(self, scope, receive, send):
        prefill_api, prefill_data = self.api, self.data
        expected_prompt = None
        if self.data.get("truncate_prompt_tokens") is not None:
            try:
                ids = await await_or_disconnect(
                    render_legacy_prompt(self.decode, self.api, self.data, self.request_id), receive,
                )
            except ClientDisconnect:
                return
            except httpx.HTTPStatusError as error:
                await forward_upstream_error(error.response, self.request_id)(scope, receive, send)
                return
            except (httpx.RequestError, ValueError, KeyError, TypeError):
                await upstream_transport_error("Could not render the Decode prompt", self.request_id)(scope, receive, send)
                return
            expected_prompt = prompt_digest(ids)
            prefill_api = "/v1/completions"
            prefill_data = {key: self.data[key] for key in ("model", "cache_salt", "priority")
                            if key in self.data}
            prefill_data.update(prompt=ids, add_special_tokens=False)
        cleanup_timeout = getattr(self.state, "kv_cleanup_timeout", DEFAULT_KV_CLEANUP_TIMEOUT)
        prefill_task = start_prefill_task(
            self.state.prefill_tasks,
            send_request_to_service(self.prefill, self.dp_rank, prefill_api, prefill_data, self.request_id),
            name=f"Mooncake prefill request {self.request_id}",
        )
        decode_request = get_decode_response(
            self.prefill, self.dp_rank, self.decode, self.api, self.data, self.request_id,
            prefill_task, self.state.kv_release_tasks, cleanup_timeout, expected_prompt,
        )
        try:
            response = await wait_for_legacy_response(prefill_task, decode_request, self.request_id, receive)
            if response is not None:
                await response(scope, receive, send)
        finally:
            if not prefill_task.done():
                # D may already own cleanup. Bound the abandoned P HTTP
                # request even in branches that do not schedule release_only.
                timer = asyncio.get_running_loop().call_later(cleanup_timeout, prefill_task.cancel)
                prefill_task.add_done_callback(lambda _: timer.cancel())


async def _handle_completions(api: str, request: Request):
    if api_key := os.environ.get("OPENAI_API_KEY"):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Bearer"})
    if not app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Service Unavailable")

    try:
        req_data = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
    if not isinstance(req_data, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    if field := pd_fanout_field(api, req_data):
        return parameter_error("Mooncake PD supports one prompt and one choice per request.", field)
    first_token = eligible(api, req_data)
    if not first_token and (error := stream_options_error(req_data)):
        return JSONResponse({"error": {"message": error, "type": "BadRequestError",
                                       "param": "stream_options", "code": 400}}, status_code=400)

    try:
        request_id = str(uuid.uuid4())
        prefill, dp_rank = get_next_client(request.app, "prefill")
        # A refresh replaces the engine map. Keep D and cleanup on the same P
        # instance for the lifetime of this transfer.
        prefill = prefill.copy()
        decode = get_next_client(request.app, "decode")
        cleanup_timeout = getattr(request.app.state, "kv_cleanup_timeout", DEFAULT_KV_CLEANUP_TIMEOUT)
        if first_token:
            stream = stream_first_token(
                prefill, dp_rank, decode, api, req_data, request_id,
                cleanup_tasks=request.app.state.kv_release_tasks,
                cleanup_timeout=cleanup_timeout, get_decode_context=decode_context_limit,
            )
            return FirstTokenStreamingResponse(stream, request_id)

        print(
            f"PD_ROUTER wall_ns={time.time_ns()} client={req_data.get('request_id')!a} "
            f"transfer=xfer-{request_id}",
            flush=True,
        )

        if TTFT_PROBE:
            trace_ttft("router_dispatch", request_id=request_id,
                       transfer_id=f"xfer-{request_id}", mono_ns=time.monotonic_ns())

        return LegacyProxyResponse(request.app.state, prefill, dp_rank, decode, api, req_data, request_id)

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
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
    global_args = parse_args()
    uvicorn.run(app, host=global_args.host, port=global_args.port)
