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

import httpx

from .environment import _MASTER_SWITCH, _flag
from .first_token import (
    FIRST_TOKEN_KEY,
    FIRST_TOKEN_SSE_KEY,
    FIRST_TOKEN_VERSION,
    FORCE_USAGE_KEY,
    seed_token,
)

logger = logging.getLogger(__name__)
_cleanup_tasks: set[asyncio.Task] = set()


def eligible(endpoint, data):
    if not _flag(_MASTER_SWITCH, default=True):
        return False
    if os.environ.get("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1") != "1":
        return False
    # P overrides token IDs and drops stream_options. Only take the fast
    # path for canonical JSON values. Core must coerce or reject everything
    # else before a terminal first token can bypass D's request validation.
    minimum = data.get("min_tokens", 0)
    if type(minimum) is not int or minimum not in (0, 1):
        return False
    if data.get("model") is not None and not isinstance(data["model"], str):
        return False
    return_ids = data.get("return_token_ids")
    if return_ids is not None and type(return_ids) is not bool:
        return False
    options = data.get("stream_options")
    if options is not None and (
        not isinstance(options, dict)
        or any(
            key not in ("include_usage", "continuous_usage_stats")
            or (value is not None and type(value) is not bool)
            for key, value in options.items()
        )
    ):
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
        except Exception as exc:
            # A validation rejection never admitted a transfer. A transport
            # failure or server error can still leave blocks pinned on P.
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (
                400, 422
            ):
                return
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


class FirstTokenBudgetError(ValueError):
    """The original output budget cannot be admitted by the target model."""


def stream_first_token(
    prefill, dp_rank, decode, endpoint, data, request_id, *, max_model_len
):
    # Validate synchronously, before StreamingResponse can commit HTTP 200
    # or _prefill can replace the requested budget with one. Core clamps
    # valid budgets to the remaining context after tokenization.
    budget = data["max_tokens"]
    if budget > max_model_len:
        raise FirstTokenBudgetError(
            f"max_tokens={budget} cannot be greater than "
            f"max_model_len={max_model_len}. Please request fewer output tokens."
        )
    return _stream_first_token(prefill, dp_rank, decode, endpoint, data, request_id)


async def _stream_first_token(prefill, dp_rank, decode, endpoint, data, request_id):
    """Emit P's token before opening D's stream; D emits only subsequent tokens."""
    decode = dict(decode, model=data.get("model"))
    prefill_task = asyncio.create_task(
        _prefill(prefill, dp_rank, endpoint, data, request_id)
    )
    decode_owns_transfer = False
    first_emitted = False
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
        if data.get("return_token_ids") is True:
            first_choice.update(prompt_token_ids=prompt, token_ids=[token_id])
        options = data.get("stream_options") or {}
        force_usage = handoff.get(FORCE_USAGE_KEY) is True
        chunk = dict(identity, object="text_completion", choices=[first_choice])
        # Detokenization can hide a sampled special token or buffer a partial
        # UTF-8 character. Identify the generated token without requiring clients
        # to request (and receive) the entire prompt's token IDs.
        chunk[FIRST_TOKEN_SSE_KEY] = {
            "version": FIRST_TOKEN_VERSION,
            "token_id": token_id,
            "prompt_tokens": len(prompt),
        }
        continuous_usage = force_usage or (
            options.get("include_usage") is True
            and options.get("continuous_usage_stats") is True
        )
        if continuous_usage:
            chunk["usage"] = result["usage"]
        first_event = _sse(chunk)
        first_emitted = True
        yield first_event
        if finished:
            if options.get("include_usage") is True or force_usage:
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
            decoder_acknowledged = False
            saw_terminal_choice = False
            forwarded_error = False
            expected_ack = {
                key: handoff[key]
                for key in ("version", "token_id", "prompt_tokens")
            }
            # aiter_lines handles arbitrary HTTP chunk and UTF-8 boundaries.
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    if not forwarded_error:
                        if not decoder_acknowledged:
                            raise ValueError(
                                "Decoder ended before acknowledging HCU "
                                "first-token handoff"
                            )
                        if not saw_terminal_choice:
                            raise RuntimeError(
                                "Decoder ended before emitting a terminal "
                                "completion choice"
                            )
                    yield "data: [DONE]\n\n"
                    return
                chunk = json.loads(payload)
                if "error" in chunk:
                    forwarded_error = True
                    yield _sse(chunk)
                    continue
                if (
                    not decoder_acknowledged
                    and not chunk.get("choices")
                    and FIRST_TOKEN_KEY in chunk
                ):
                    ack = chunk.pop(FIRST_TOKEN_KEY, None)
                    if isinstance(ack, dict) and ack.get("output_budget") == 1:
                        ack_identity = {
                            key: ack.get(key)
                            for key in ("version", "token_id", "prompt_tokens")
                        }
                        if ack_identity != expected_ack:
                            raise ValueError(
                                "Decoder lacks HCU first-token support; "
                                "upgrade D before enabling the proxy"
                            )
                        decoder_acknowledged = True
                        saw_terminal_choice = True
                        # D closed result_generator before EngineCore admission,
                        # so D never pulled P's KV; keep decode_owns_transfer=False
                        # so finally releases P.
                        force_usage = force_usage or ack.get(FORCE_USAGE_KEY) is True
                        last_chunk = dict(
                            identity,
                            object="text_completion",
                            choices=[
                                {
                                    "index": 0,
                                    "text": "",
                                    "logprobs": None,
                                    "finish_reason": "length",
                                }
                            ],
                        )
                        if continuous_usage or force_usage:
                            last_chunk["usage"] = result["usage"]
                        yield _sse(last_chunk)
                        if options.get("include_usage") is True or force_usage:
                            yield _sse(
                                dict(
                                    identity,
                                    object="text_completion",
                                    choices=[],
                                    usage=result["usage"],
                                )
                            )
                        continue
                if not decoder_acknowledged and chunk.get("choices"):
                    ack = chunk.pop(FIRST_TOKEN_KEY, None)
                    if ack != expected_ack:
                        raise ValueError(
                            "Decoder lacks HCU first-token support; "
                            "upgrade D before enabling the proxy"
                        )
                    decoder_acknowledged = True
                    # Transfer P-side cleanup ownership only after D proves
                    # it accepted the handoff with a valid first-token ack.
                    decode_owns_transfer = True
                chunk.update(identity)
                for choice in chunk.get("choices", []):
                    # Prompt IDs were already sent with P's first chunk.
                    choice.pop("prompt_token_ids", None)
                    if choice.get("finish_reason") is not None:
                        saw_terminal_choice = True
                if chunk.get("usage") is not None:
                    chunk["usage"]["completion_tokens"] += 1
                    chunk["usage"]["total_tokens"] += 1
                yield _sse(chunk)
            raise RuntimeError("Decoder stream ended without [DONE]")
    except Exception as exc:
        # Before the first event the proxy can still send the upstream HTTP
        # status and body. Once streaming, errors must stay in the SSE stream.
        if not first_emitted:
            if isinstance(exc, httpx.HTTPError):
                raise
            logger.exception("Invalid Mooncake prefill response for %s", request_id)
            raise httpx.RemoteProtocolError("Invalid Mooncake prefill response") from exc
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
