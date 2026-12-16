# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Streaming completions bridge for a Mooncake P-sampled first token.

This module deliberately has no engine imports: the proxy needs no GPU.
Complex completion modes keep using the existing proxy path.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from .first_token import FIRST_TOKEN_KEY, FIRST_TOKEN_VERSION, seed_token

logger = logging.getLogger(__name__)
_cleanup_tasks: set[asyncio.Task] = set()


def eligible(endpoint, data):
    if os.environ.get("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1") != "1":
        return False
    prompt = data.get("prompt")
    single_prompt = isinstance(prompt, str) or (
        isinstance(prompt, list)
        and bool(prompt)
        and all(type(token) is int for token in prompt)
    )
    return (
        endpoint == "/v1/completions"
        and data.get("stream") is True
        and single_prompt
        and type(data.get("max_tokens")) is int
        and data["max_tokens"] >= 1
        and data.get("n", 1) in (None, 1)
        and data.get("best_of", 1) in (None, 1)
        and not data.get("echo")
        and not data.get("stop")
        and (data.get("min_tokens") or 0) <= 1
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
                "bad_words",
            )
        )
    )


def _headers(request_id, dp_rank=None):
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }
    if dp_rank is not None:
        headers["X-data-parallel-rank"] = str(dp_rank)
    return headers


def _consumer_params(prefill, dp_rank, request_id, handoff):
    return {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": prefill["bootstrap_addr"],
        "remote_engine_id": prefill["dp_engine_id"][dp_rank],
        "transfer_id": f"xfer-{request_id}",
        FIRST_TOKEN_KEY: handoff,
    }


async def _prefill(prefill, dp_rank, endpoint, data, request_id):
    body = dict(data)
    body.update(stream=False, max_tokens=1, return_token_ids=True)
    body.pop("stream_options", None)
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = 1
    body["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": f"xfer-{request_id}",
        FIRST_TOKEN_KEY: {"version": FIRST_TOKEN_VERSION},
    }
    response = await prefill["client"].post(
        endpoint, json=body, headers=_headers(request_id, dp_rank)
    )
    try:
        response.raise_for_status()
        return response.json()
    finally:
        await response.aclose()


async def _release(prefill, dp_rank, decode, endpoint, request_id):
    """Use the connector's abort-before-allocation notification to free P."""
    body = {
        "model": decode["model"],
        "prompt": [0],
        "max_tokens": 1,
        "stream": False,
        "add_special_tokens": False,
        "kv_transfer_params": _consumer_params(
            prefill,
            dp_rank,
            request_id,
            {
                "version": FIRST_TOKEN_VERSION,
                "release_only": True,
            },
        ),
    }
    response = await decode["client"].post(
        endpoint, json=body, headers=_headers(f"{request_id}-release"), timeout=10
    )
    # The intentionally aborted request can return an API error; its connector
    # notification still runs. Consume/close the HTTP response in either case.
    await response.aclose()


def _background_release(prefill_task, prefill, dp_rank, decode, endpoint, request_id):
    async def cleanup():
        terminal = False
        try:
            result = await prefill_task
            terminal = (result.get("kv_transfer_params") or {}).get(
                FIRST_TOKEN_KEY, {}
            ).get("terminal") is True
        except Exception:
            logger.debug(
                "Prefill failed before cleanup for %s", request_id, exc_info=True
            )
        if not terminal:
            try:
                await _release(prefill, dp_rank, decode, endpoint, request_id)
            except Exception:
                logger.exception("Cannot release Mooncake prefill %s", request_id)

    task = asyncio.create_task(cleanup())
    _cleanup_tasks.add(task)
    task.add_done_callback(_cleanup_tasks.discard)


def _sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


async def _iter_sse_lines(response):
    """Split SSE lines on CRLF/LF/CR only, avoiding str.splitlines() truncation.

    httpx.Response.aiter_lines() delegates to LineDecoder -> str.splitlines(),
    which also splits on Unicode line separators (U+2028, U+2029, U+0085, etc.)
    that are valid unescaped characters inside UTF-8 JSON strings emitted with
    ensure_ascii=False.
    """
    aiter_bytes = getattr(response, "aiter_bytes", None)
    if aiter_bytes is None:
        async for line in response.aiter_lines():
            yield line
        return

    buf = bytearray()
    pending_cr = False
    async for chunk in aiter_bytes():
        if not chunk:
            continue
        if pending_cr:
            if chunk.startswith(b"\n"):
                chunk = chunk[1:]
            pending_cr = False
        start = 0
        n = len(chunk)
        while start < n:
            lf = chunk.find(b"\n", start)
            cr = chunk.find(b"\r", start)
            if lf == -1 and cr == -1:
                buf.extend(chunk[start:])
                break
            if cr != -1 and (lf == -1 or cr < lf):
                buf.extend(chunk[start:cr])
                yield bytes(buf).decode("utf-8")
                buf.clear()
                if cr + 1 < n:
                    start = cr + 2 if chunk[cr + 1] == 10 else cr + 1
                else:
                    pending_cr = True
                    start = n
            else:
                buf.extend(chunk[start:lf])
                yield bytes(buf).decode("utf-8")
                buf.clear()
                start = lf + 1
    if buf:
        yield bytes(buf).decode("utf-8")


async def stream_first_token(prefill, dp_rank, decode, endpoint, data, request_id):
    """Emit P's token before opening D's stream; D emits only subsequent tokens."""
    decode = dict(decode, model=data.get("model"))
    prefill_task = asyncio.create_task(
        _prefill(prefill, dp_rank, endpoint, data, request_id)
    )
    decode_owns_transfer = False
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
        token_id = seed_token(params, len(prompt))
        if token_id is None or first.get("token_ids") != [token_id]:
            raise ValueError(
                "Prefiller lacks HCU first-token support; upgrade P, D and proxy together"
            )
        handoff = params[FIRST_TOKEN_KEY]
        terminal = handoff.get("terminal") is True
        if terminal != (first.get("finish_reason") == "stop"):
            raise ValueError("Inconsistent prefill finish reason")
        finished = terminal or data["max_tokens"] == 1
        identity = {key: result[key] for key in ("id", "created", "model")}
        first_choice = {
            "index": 0,
            "text": first["text"],
            "logprobs": None,
            "finish_reason": first.get("finish_reason") if finished else None,
        }
        if finished and first.get("stop_reason") is not None:
            first_choice["stop_reason"] = first["stop_reason"]
        if data.get("return_token_ids"):
            first_choice.update(prompt_token_ids=prompt, token_ids=[token_id])
        options = data.get("stream_options") or {}
        chunk = dict(identity, object="text_completion", choices=[first_choice])
        # Detokenization can hide a sampled special token or buffer a partial
        # UTF-8 character. Identify the generated token without requiring clients
        # to request (and receive) the entire prompt's token IDs.
        chunk[FIRST_TOKEN_KEY] = {
            "version": FIRST_TOKEN_VERSION,
            "token_id": token_id,
            "prompt_tokens": len(prompt),
        }
        if options.get("include_usage") and options.get("continuous_usage_stats"):
            chunk["usage"] = result["usage"]
        yield _sse(chunk)
        if finished:
            if options.get("include_usage"):
                yield _sse(
                    dict(
                        identity,
                        object="text_completion",
                        choices=[],
                        usage=result["usage"],
                    )
                )
            yield "data: [DONE]\n\n"
            return

        body = dict(data)
        # Reuse P's exact tokenization and preserve the original prompt/output
        # boundary. max_tokens includes the seeded first output token.
        body.update(prompt=prompt, add_special_tokens=False)
        body.pop("truncate_prompt_tokens", None)
        body["kv_transfer_params"] = _consumer_params(
            prefill, dp_rank, request_id, handoff
        )
        async with decode["client"].stream(
            "POST", endpoint, json=body, headers=_headers(request_id)
        ) as response:
            response.raise_for_status()
            decode_owns_transfer = True
            decoder_acknowledged = False
            # Split SSE frames strictly on CRLF/LF/CR over raw bytes so legal
            # unescaped Unicode line separators (e.g. U+2028/U+2029/U+0085) in
            # JSON strings are never split by httpx.LineDecoder/str.splitlines().
            async for line in _iter_sse_lines(response):
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    yield "data: [DONE]\n\n"
                    return
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    logger.error(
                        "Invalid SSE JSON from decoder for %s (len=%d, preview=%r)",
                        request_id,
                        len(payload),
                        payload[:256],
                    )
                    raise
                if "error" not in chunk:
                    if not decoder_acknowledged and chunk.get("choices"):
                        ack = chunk.pop(FIRST_TOKEN_KEY, None)
                        expected = {
                            key: handoff[key]
                            for key in ("version", "token_id", "prompt_tokens")
                        }
                        if ack != expected:
                            raise ValueError(
                                "Decoder lacks HCU first-token support; "
                                "upgrade D before enabling the proxy"
                            )
                        decoder_acknowledged = True
                    chunk.update(identity)
                    for choice in chunk.get("choices", []):
                        # Prompt IDs were already sent with P's first chunk.
                        choice.pop("prompt_token_ids", None)
                    if chunk.get("usage") is not None:
                        chunk["usage"]["completion_tokens"] += 1
                        chunk["usage"]["total_tokens"] += 1
                yield _sse(chunk)
            raise RuntimeError("Decoder stream ended without [DONE]")
    except Exception as exc:
        logger.exception("Mooncake first-token request %s failed", request_id)
        yield _sse(
            {"error": {"message": str(exc), "type": "server_error", "code": 500}}
        )
        yield "data: [DONE]\n\n"
    finally:
        if not decode_owns_transfer and not terminal:
            _background_release(
                prefill_task, prefill, dp_rank, decode, endpoint, request_id
            )
