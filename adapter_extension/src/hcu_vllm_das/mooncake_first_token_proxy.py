# SPDX-License-Identifier: Apache-2.0
"""Streaming completions bridge for a Mooncake P-sampled first token.

This module deliberately has no engine imports: the proxy needs no GPU.
Complex completion modes keep using the existing proxy path.
"""

import asyncio
import json
import logging
import os
import re

import httpx

from .mooncake_first_token import (
    DECODE_CONTEXT_LIMIT, FIRST_TOKEN_KEY, FIRST_TOKEN_VERSION, FORCE_USAGE_KEY, KV_CLEANUP_HEADER,
    PRODUCER_ENGINE_HEADER, PRODUCER_ENGINE_ID,
    ROUTER_RELEASE_BEFORE_ALLOC,
    SEEDED_TRANSFER_PREFIX, enabled, handoff_params, identity, seed_token,
)

logger = logging.getLogger(__name__)
_cleanup_tasks = set()
# HTTPX has not sent the request to the origin in these cases.
BEFORE_DELIVERY_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)
RETRYABLE_RELEASE_ERRORS = (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ProxyError)
RETRYABLE_RELEASE_STATUS = {408, 429, 500, 502, 503, 504}
RELEASE_ATTEMPTS = 3
DEFAULT_KV_CLEANUP_TIMEOUT = 60
SSE_LINE_BREAK = re.compile(br"[\r\n]")


class PrefillRequestNotDelivered(Exception):
    pass


def prefill_rejected(error):
    return isinstance(error, PrefillRequestNotDelivered) or (
        isinstance(error, httpx.HTTPStatusError)
        and (error.response.status_code in (400, 401, 403, 404, 405, 413, 415, 422)
             or (error.response.status_code == 409
                 and error.response.headers.get(PRODUCER_ENGINE_HEADER) == "mismatch"))
    )


class InvalidDecodeContext(ValueError):
    def __init__(self, message, parameter="prompt"):
        super().__init__(message)
        self.parameter = parameter


class DecodeContextUnavailable(Exception):
    pass


class RequestDelivery:
    """Track positive evidence that an HTTPX request failed before delivery."""

    def __init__(self):
        self.origin_headers_started = False
        self.proxy_tunnel_started = False
        self.connection_setup_failed = False

    async def trace(self, event, info):
        if event in ("http11.send_request_headers.started", "http2.send_request_headers.started"):
            # Proxied HTTPS uses the same trace callback for CONNECT and POST.
            if getattr(info.get("request"), "method", None) == b"CONNECT":
                self.proxy_tunnel_started = True
            else:
                self.origin_headers_started = True
        elif event in (
            "connection.connect_tcp.failed",
            "connection.start_tls.failed",
            "proxy.start_tls.failed",
            "http_proxy.start_tls.failed",
        ):
            self.connection_setup_failed = True

    def failed_before_delivery(self, error):
        if self.origin_headers_started:
            return False
        if isinstance(error, BEFORE_DELIVERY_ERRORS):
            return True
        # A proxy can drop the tunnel during CONNECT, which HTTPX reports
        # as a RemoteProtocolError even though no origin request was sent.
        return isinstance(error, (httpx.TransportError, asyncio.CancelledError)) and (
            self.connection_setup_failed or self.proxy_tunnel_started
        )


def eligible(endpoint, data):
    if not enabled():
        return False
    prompt = data.get("prompt")
    min_tokens = data.get("min_tokens", 0)
    stream_options = data.get("stream_options")
    single_prompt = isinstance(prompt, str) or (
        isinstance(prompt, list)
        and bool(prompt)
        and all(type(token) is int for token in prompt)
    )
    return (
        endpoint == "/v1/completions"
        and data.get("stream") is True
        and (data.get("return_token_ids") is None or type(data["return_token_ids"]) is bool)
        and (stream_options is None or (
            isinstance(stream_options, dict)
            and all(key in ("include_usage", "continuous_usage_stats") and type(value) is bool
                    for key, value in stream_options.items())
        ))
        and single_prompt
        and type(data.get("max_tokens")) is int
        and data["max_tokens"] >= 1
        and data.get("n", 1) in (None, 1)
        and data.get("best_of", 1) in (None, 1)
        and (data.get("seed") is None or data.get("temperature") == 0)
        and not data.get("echo")
        and not data.get("stop")
        and type(min_tokens) is int
        and 0 <= min_tokens <= 1
        and all(
            data.get(key) is None
            for key in (
                "logprobs",
                "prompt_logprobs",
                "logprob_token_ids",
                "prompt_embeds",
                "structured_outputs",
                "response_format",
                "guided_json",
                "guided_regex",
                "guided_choice",
                "guided_grammar",
                "session_id",
                "kv_transfer_params",
                "ec_transfer_params",
                "vllm_xargs",
                "repetition_detection",
                "thinking_token_budget",
                "logits_processors",
                "suffix",
            )
        )
        and not any(
            data.get(key)
            for key in (
                "use_beam_search",
                "return_token_offsets",
                "return_routed_experts",
                "return_weight_versions",
                "bad_words",
            )
        )
    )


def upstream_headers(request_id, dp_rank=None):
    headers = {"X-Request-Id": request_id}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    if dp_rank is not None:
        headers["X-data-parallel-rank"] = str(dp_rank)
    return headers


def _consumer_params(prefill, dp_rank, transfer_id, handoff):
    return {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": prefill["bootstrap_addr"],
        "remote_engine_id": prefill["dp_engine_id"][dp_rank],
        "transfer_id": transfer_id,
        FIRST_TOKEN_KEY: handoff,
    }


async def _prefill(prefill, dp_rank, endpoint, data, request_id, transfer_id, decode_max_model_len):
    body = dict(data)
    body.update(stream=False, return_token_ids=True)
    if decode_max_model_len is not None:
        # The Router validated the requested output budget against D.
        # P only needs enough context for the prompt and one output token.
        body["max_tokens"] = 1
    body.pop("stream_options", None)
    body["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": transfer_id,
        FIRST_TOKEN_KEY: {"version": FIRST_TOKEN_VERSION},
    }
    if decode_max_model_len is not None:
        body["kv_transfer_params"][FIRST_TOKEN_KEY][DECODE_CONTEXT_LIMIT] = decode_max_model_len
    delivery = RequestDelivery()
    try:
        response = await prefill["client"].post(
            endpoint, json=body, headers=upstream_headers(request_id, dp_rank),
            extensions={"trace": delivery.trace}, follow_redirects=False,
        )
    except httpx.TransportError as error:
        if delivery.failed_before_delivery(error):
            raise PrefillRequestNotDelivered(str(error)) from error
        raise
    try:
        response.raise_for_status()
        return response.json()
    finally:
        await response.aclose()


async def _release(prefill, dp_rank, decode, request_id, transfer_id, producer_engine_id=None):
    """Use the connector's abort-before-allocation notification to free P."""
    # Use the default model on D. The original model may have caused the rejection.
    body = {
        "prompt": [0],
        "max_tokens": 1,
        "stream": False,
        "add_special_tokens": False,
        "kv_transfer_params": _consumer_params(
            prefill,
            dp_rank,
            transfer_id,
            {
                "version": FIRST_TOKEN_VERSION,
                "release_only": True,
            },
        ),
    }
    if producer_engine_id:
        body["kv_transfer_params"]["remote_engine_id"] = producer_engine_id
    headers = upstream_headers(f"{request_id}-release")
    headers[KV_CLEANUP_HEADER] = transfer_id
    # Only seeded releases are idempotent at P. For legacy transfers retry
    # transport failures only when the request could not have reached D.
    seeded = transfer_id.startswith(SEEDED_TRANSFER_PREFIX)
    for attempt in range(RELEASE_ATTEMPTS):
        last_attempt = attempt == RELEASE_ATTEMPTS - 1
        delivery = RequestDelivery()
        try:
            response = await decode["client"].post(
                "/v1/completions", json=body, headers=headers, timeout=10,
                extensions={"trace": delivery.trace},
            )
        except httpx.TransportError as error:
            if last_attempt or not (delivery.failed_before_delivery(error)
                                    or (seeded and isinstance(error, RETRYABLE_RELEASE_ERRORS))):
                raise
        else:
            try:
                if response.is_success or (
                    response.is_error and response.headers.get(KV_CLEANUP_HEADER) == transfer_id
                ):
                    return
                if last_attempt or not seeded or response.status_code not in RETRYABLE_RELEASE_STATUS:
                    response.raise_for_status()
            finally:
                await response.aclose()
        await asyncio.sleep(0.25 * (2 ** attempt))


def schedule_kv_release(
    prefill_task, prefill, dp_rank, decode, request_id, cleanup_tasks,
    *, transfer_id=None, cleanup_timeout=DEFAULT_KV_CLEANUP_TIMEOUT,
):
    if transfer_id is None:
        transfer_id = f"xfer-{request_id}"  # Legacy Router callers.

    async def wait_and_release():
        producer_engine_id = None
        try:
            result = await prefill_task
            if result is not None:
                handoff = handoff_params(result.get("kv_transfer_params"))
                choices = result.get("choices") or []
                if (handoff is not None and handoff.get("terminal") is True
                        and len(choices) == 1 and choices[0].get("finish_reason") == "stop"):
                    return
                if handoff and isinstance(engine_id := handoff.get(PRODUCER_ENGINE_ID), str):
                    producer_engine_id = engine_id
        except Exception as error:
            if prefill_rejected(error):
                return
            logger.debug("Prefill result unavailable during cleanup for %s", request_id, exc_info=True)
        try:
            await _release(prefill, dp_rank, decode, request_id, transfer_id, producer_engine_id)
        except Exception:
            logger.exception("Cannot release Mooncake prefill %s", request_id)

    async def cleanup():
        try:
            async with asyncio.timeout(cleanup_timeout):
                await wait_and_release()
        except TimeoutError:
            logger.warning("Mooncake KV cleanup timed out for transfer %s", transfer_id)

    task = asyncio.create_task(cleanup())
    cleanup_tasks.add(task)
    task.add_done_callback(cleanup_tasks.discard)


def _sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


async def _sse_payloads(response):
    """Decode SSE data fields using only CR, LF and CRLF as line endings."""
    line = bytearray()
    data = []
    previous_cr = False
    first_line = True
    async for chunk in response.aiter_bytes():
        start = 0
        for match in SSE_LINE_BREAK.finditer(chunk):
            line.extend(chunk[start:match.start()])
            start = match.end()
            if match[0] == b"\n" and previous_cr and not line:
                previous_cr = False
                continue
            previous_cr = match[0] == b"\r"
            text = line.decode("utf-8-sig" if first_line else "utf-8", errors="replace")
            first_line = False
            line.clear()
            if not text:
                if data:
                    yield "\n".join(data)
                    data.clear()
                continue
            field, _, value = text.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
        line.extend(chunk[start:])


def _end_completion(response_identity, usage, prefill_result):
    if usage is not None:
        final = dict(response_identity, object="text_completion", choices=[], usage=usage)
        for key in ("system_fingerprint", "metrics"):
            if prefill_result.get(key) is not None:
                final[key] = prefill_result[key]
        yield _sse(final)
    yield "data: [DONE]\n\n"


async def stream_first_token(
    prefill, dp_rank, decode, endpoint, data, request_id, *, cleanup_tasks=None,
    cleanup_timeout=DEFAULT_KV_CLEANUP_TIMEOUT, get_decode_context=None,
):
    """Emit P's token before opening D's stream; D emits only subsequent tokens."""
    decode_max_model_len = None
    if get_decode_context is not None:
        decode_max_model_len = await get_decode_context(decode, data.get("model"))
        if data["max_tokens"] > decode_max_model_len:
            raise InvalidDecodeContext(
                f"max_tokens={data['max_tokens']} cannot exceed Decode max_model_len={decode_max_model_len}.",
                "max_tokens",
            )
    transfer_id = SEEDED_TRANSFER_PREFIX + request_id
    prefill_task = asyncio.create_task(
        _prefill(prefill, dp_rank, endpoint, data, request_id, transfer_id, decode_max_model_len)
    )
    decoder_acknowledged = False
    rejection_cleanup_submitted = False
    first_frame_ready = False
    prefill_confirmed_rejected = False
    terminal = False
    try:
        # Keep the P POST alive on disconnect so cleanup can notify it as soon
        # as it finishes, instead of leaving its blocks pinned until timeout.
        result = await asyncio.shield(prefill_task)
        choices = result.get("choices") or []
        if len(choices) != 1:
            raise ValueError("Expected one prefill completion")
        first = choices[0]
        prompt = first.get("prompt_token_ids")
        params = result.get("kv_transfer_params") or {}
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("Prefiller did not return prompt token IDs")
        if decode_max_model_len is not None and len(prompt) >= decode_max_model_len:
            raise InvalidDecodeContext(
                f"Prompt has {len(prompt)} tokens and leaves no output space in Decode max_model_len={decode_max_model_len}."
            )
        token_id = seed_token(params, len(prompt))
        if token_id is None or first.get("token_ids") != [token_id]:
            raise ValueError(
                "Prefiller lacks HCU first-token support; upgrade P, D and proxy together"
            )
        handoff = handoff_params(params)
        producer_engine_id = handoff.get(PRODUCER_ENGINE_ID)
        if not isinstance(producer_engine_id, str) or not producer_engine_id:
            raise ValueError("Prefiller did not identify the producer of this KV transfer")
        stopped = first.get("finish_reason") == "stop"
        if (handoff.get("terminal") is True) != stopped:
            raise ValueError("Inconsistent prefill finish reason")
        terminal = stopped
        finished = terminal or data["max_tokens"] == 1
        response_identity = {key: result[key] for key in ("id", "created", "model")}
        first_choice = {
            "index": 0,
            "text": first["text"],
            "logprobs": None,
            "finish_reason": first.get("finish_reason") if finished else None,
        }
        if finished and first.get("stop_reason") is not None:
            first_choice["stop_reason"] = first["stop_reason"]
        if data.get("return_token_ids") is True:
            first_choice.update(prompt_token_ids=prompt, token_ids=[token_id])
        options = data.get("stream_options") or {}
        force_usage = handoff.get(FORCE_USAGE_KEY) is True
        if force_usage:
            # Match vLLM's forced final and continuous usage policy.
            options = dict(options, include_usage=True, continuous_usage_stats=True)
        usage = result["usage"] if options.get("include_usage") else None
        continuous_usage = usage if options.get("continuous_usage_stats") else None
        chunk = dict(response_identity, object="text_completion", choices=[first_choice])
        # Detokenization can hide a sampled special token or buffer a partial
        # UTF-8 character. Identify the generated token without requiring clients
        # to request (and receive) the entire prompt's token IDs.
        chunk[FIRST_TOKEN_KEY] = identity(handoff)
        if finished and usage is None and result.get("system_fingerprint") is not None:
            chunk["system_fingerprint"] = result["system_fingerprint"]
        if continuous_usage is not None:
            chunk["usage"] = continuous_usage
        first_frame = _sse(chunk)
        first_frame_ready = True
        yield first_frame
        if finished:
            for frame in _end_completion(response_identity, usage, result):
                yield frame
            return

        body = dict(data)
        # Reuse P's exact tokenization and preserve the original prompt/output
        # boundary. max_tokens includes the seeded first output token.
        body.update(prompt=prompt, add_special_tokens=False)
        body.pop("truncate_prompt_tokens", None)
        body.pop("truncation_side", None)
        if force_usage:
            body["stream_options"] = options
        body["kv_transfer_params"] = _consumer_params(
            prefill, dp_rank, transfer_id, handoff
        )
        body["kv_transfer_params"]["remote_engine_id"] = producer_engine_id
        prompt_details = (result.get("usage") or {}).get("prompt_tokens_details") or {}
        cached_tokens = prompt_details.get("cached_tokens")
        if type(cached_tokens) is int and 0 <= cached_tokens <= len(prompt):
            body["kv_transfer_params"]["remote_prefill_cached_tokens"] = cached_tokens
        # Only the actual streaming decode gets this sampling argument. vLLM's
        # separate native rejection notification copies just kv_transfer_params.
        body["vllm_xargs"] = {ROUTER_RELEASE_BEFORE_ALLOC: transfer_id}
        headers = upstream_headers(request_id)
        headers[KV_CLEANUP_HEADER] = transfer_id
        async with decode["client"].stream("POST", endpoint, json=body, headers=headers) as response:
            rejection_cleanup_submitted = (
                response.is_error and response.headers.get(KV_CLEANUP_HEADER) == transfer_id
            )
            response.raise_for_status()
            async for payload in _sse_payloads(response):
                if payload == "[DONE]":
                    if not decoder_acknowledged:
                        raise ValueError("Decoder ended without acknowledging first-token handoff")
                    yield "data: [DONE]\n\n"
                    return
                chunk = json.loads(payload)
                if "error" in chunk:
                    yield _sse(chunk)
                    yield "data: [DONE]\n\n"
                    return
                if not decoder_acknowledged:
                    ack = chunk.pop(FIRST_TOKEN_KEY, None)
                    decode_forces_usage = isinstance(ack, dict) and ack.pop(FORCE_USAGE_KEY, None) is True
                    if not chunk.get("choices"):
                        if ack == dict(identity(handoff), output_budget=1):
                            if decode_forces_usage:
                                usage = continuous_usage = result["usage"]
                            final_choice = {"index": 0, "text": "", "logprobs": None,
                                            "finish_reason": "length"}
                            final_chunk = dict(response_identity, object="text_completion",
                                               choices=[final_choice])
                            if continuous_usage is not None:
                                final_chunk["usage"] = continuous_usage
                            if usage is None and result.get("system_fingerprint") is not None:
                                final_chunk["system_fingerprint"] = result["system_fingerprint"]
                            yield _sse(final_chunk)
                            for frame in _end_completion(response_identity, usage, result):
                                yield frame
                            return
                        continue
                    if ack != identity(handoff):
                        raise ValueError(
                            "Decoder lacks HCU first-token support; upgrade D before enabling the proxy"
                        )
                    decoder_acknowledged = True
                chunk.update(response_identity)
                for choice in chunk.get("choices", []):
                    # Prompt IDs were already sent with P's first chunk.
                    choice.pop("prompt_token_ids", None)
                if chunk.get("usage") is not None:
                    chunk["usage"]["completion_tokens"] += 1
                    chunk["usage"]["total_tokens"] += 1
                yield _sse(chunk)
            raise RuntimeError("Decoder stream ended without [DONE]")
    except Exception as exc:
        if not first_frame_ready:
            prefill_confirmed_rejected = prefill_rejected(exc)
            raise
        logger.exception("Mooncake first-token request %s failed", request_id)
        yield _sse({"error": {"message": "Mooncake first-token request failed",
                              "type": "server_error", "code": 500, "request_id": request_id}})
        yield "data: [DONE]\n\n"
    finally:
        # HTTP headers can arrive before D admits the request. Keep cleanup
        # available until D acknowledges the seeded token in the stream.
        if not (decoder_acknowledged or rejection_cleanup_submitted or terminal or prefill_confirmed_rejected):
            schedule_kv_release(
                prefill_task, prefill, dp_rank, decode, request_id,
                _cleanup_tasks if cleanup_tasks is None else cleanup_tasks,
                transfer_id=transfer_id, cleanup_timeout=cleanup_timeout,
            )
