# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unit and contract tests for Commit 3 P-side first-token direct return."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from hcu_vllm_das import first_token as ft
from hcu_vllm_das import mooncake_first_token_proxy as proxy_ft
from hcu_vllm_das import mooncake_pd
from hcu_vllm_das import mooncake_pd_first_token as mft

REPO_ROOT = Path(__file__).resolve().parents[2]
PROXY_PATH = (
    REPO_ROOT
    / "examples"
    / "disaggregated_serving_mooncake"
    / "mooncake_connector_proxy_hcu.py"
)


# ---------------------------------------------------------------------------
# 1. first_token.py contract
# ---------------------------------------------------------------------------


def test_first_token_handoff_and_seed_validation():
    assert ft.handoff_params(None) is None
    assert ft.handoff_params({}) is None
    assert ft.seed_token({}, 10) is None

    valid = {
        ft.FIRST_TOKEN_KEY: {
            "version": ft.FIRST_TOKEN_VERSION,
            "token_id": 42,
            "prompt_tokens": 10,
        }
    }
    assert ft.seed_token(valid, 10) == 42

    with pytest.raises(ValueError, match="Unsupported HCU first-token"):
        ft.handoff_params({ft.FIRST_TOKEN_KEY: {"version": 99}})
    with pytest.raises(ValueError, match="Invalid HCU first-token"):
        ft.seed_token(valid, 11)
    for bad_token in (-1, True, "42", None):
        bad = {
            ft.FIRST_TOKEN_KEY: {
                "version": ft.FIRST_TOKEN_VERSION,
                "token_id": bad_token,
                "prompt_tokens": 10,
            }
        }
        with pytest.raises(ValueError, match="Invalid HCU first-token"):
            ft.seed_token(bad, 10)

    for field, invalid in [("version", True), ("version", 1.0), ("prompt_tokens", True),
                           ("prompt_tokens", 1.0)]:
        marker = {"version": 1, "prompt_tokens": 1, "token_id": 0, field: invalid}
        with pytest.raises(ValueError):
            ft.seed_token({ft.FIRST_TOKEN_KEY: marker}, 1)


def test_model_discovery_requires_resolved_decoder_support(monkeypatch):
    from vllm.config import KVTransferConfig
    from vllm.entrypoints.openai.models.serving import OpenAIServingModels
    from vllm.entrypoints.serve.engine.protocol import ModelList

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    mft.apply()
    assert not mft.apply_model_discovery()
    original = ModelList(data=[])

    async def models():
        return original

    transfer = KVTransferConfig(kv_connector="MooncakeConnector", kv_role="kv_consumer")
    config = SimpleNamespace(kv_transfer_config=transfer, use_v2_model_runner=False)
    output = SimpleNamespace(_hcu_use_v2_model_runner=True)
    client = SimpleNamespace(vllm_config=config, output_processor=output)
    serving = SimpleNamespace(
        engine_client=client, registry=SimpleNamespace(show_available_models=models),
        lora_requests={},
    )

    def discover():
        result = asyncio.run(OpenAIServingModels.show_available_models(serving))
        return result.model_dump().get(ft.FIRST_TOKEN_KEY)

    assert discover() == {"version": 1, "producer": False, "consumer": False}
    config.use_v2_model_runner = True
    assert discover()["consumer"] is True
    output._hcu_use_v2_model_runner = None
    assert discover()["consumer"] is False
    transfer.kv_role = "kv_producer"
    assert discover() == {"version": 1, "producer": True, "consumer": False}
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert discover() is None
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    transfer.kv_connector = "OtherConnector"
    assert discover() is None
    assert ft.FIRST_TOKEN_KEY not in original.model_dump()


def test_pd_and_layer_split_frontends_coexist(monkeypatch):
    from hcu_vllm_das import mooncake_first_token as layer_split
    from hcu_vllm_das import mooncake_first_token_frontend as frontend
    from hcu_vllm_das import mooncake_pd_activation

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    pd_spec = mooncake_pd_activation.extension_spec()
    split_spec = frontend.extension_spec()
    assert pd_spec.capabilities.isdisjoint(split_spec.capabilities)
    assert pd_spec.priority > split_spec.priority
    assert ft.FIRST_TOKEN_KEY != layer_split.FIRST_TOKEN_KEY

    class OutputProcessor:
        _hcu_use_v2_model_runner = True

        def __init__(self):
            self.request_states = {}

        def add_request(self, request, prompt):
            self.request_states[request.request_id] = SimpleNamespace(
                detokenizer=MagicMock()
            )

    class Completion:
        model_config = SimpleNamespace(max_model_len=128)
        default_sampling_params = None
        override_max_tokens = None
        _extract_prompt_len = staticmethod(len)

        async def create_completion(self, request):
            return request

        async def completion_stream_generator(
            self, request, engine_inputs, result_generator
        ):
            yield 'data: {"choices":[{"text":"next"}]}\n\n'

    class CompletionRequest(SimpleNamespace):
        def to_sampling_params(self):
            return self.sampling_params

    output = ModuleType(mft.OUTPUT_PROCESSOR_MODULE)
    output.OutputProcessor = OutputProcessor
    serving = ModuleType(mft.COMPLETION_SERVING_MODULE)
    serving.OpenAIServingCompletion = Completion
    assert mft.apply_output_processor(output)
    assert mft.apply_completion_serving(serving)
    hooks = frontend.install(
        Completion, OutputProcessor, lambda *args, **kwargs: 4, CompletionRequest
    )
    assert not mft.apply_output_processor(output)
    assert not mft.apply_completion_serving(serving)
    assert all(getattr(owner, name) is hook for owner, name, hook in hooks)

    async def run(key):
        handoff = {"version": 1, "token_id": 17, "prompt_tokens": 2}
        params = {"do_remote_prefill": True, key: handoff}
        request = CompletionRequest(
            request_id="req",
            prompt_token_ids=[13, 14],
            resumable=False,
            kv_transfer_params=params,
            max_tokens=4,
            truncate_prompt_tokens=None,
            sampling_params=SimpleNamespace(
                extra_args={"kv_transfer_params": params},
                max_tokens=4,
                detokenize=True,
                logprobs=None,
                prompt_logprobs=None,
                stop=None,
            ),
        )
        completion = Completion()
        if key == ft.FIRST_TOKEN_KEY:
            assert await completion.create_completion(request) is request
        processor = OutputProcessor()
        processor.add_request(request, None)
        state = processor.request_states["req"]
        state.detokenizer.update.assert_called_once_with([17], stop_terminated=False)
        assert state.sent_tokens_offset == 1
        chunks = [
            json.loads(chunk[6:])
            async for chunk in completion.completion_stream_generator(
                request, [[13, 14]], None
            )
        ]
        assert chunks == [{"choices": [{"text": "next"}], key: handoff}]

    asyncio.run(run(ft.FIRST_TOKEN_KEY))
    asyncio.run(run(layer_split.FIRST_TOKEN_KEY))


def test_seed_output_state_primes_detokenizer_and_preserves_utf8_remainder():
    """Partial UTF-8 bytes from P's first token stay buffered for D's second token."""
    calls: list[tuple] = []

    class FakeByteDetokenizer:
        def __init__(self):
            self._buf = b""
            self._text = ""
            self._offset = 0

        def update(self, new_ids, stop_terminated=False):
            calls.append(("update", list(new_ids), stop_terminated))
            # Token 1 = first 2 bytes of '中' (0xe4 0xb8); Token 2 = last byte (0xad)
            mapping = {1: b"\xe4\xb8", 2: b"\xad"}
            for tid in new_ids:
                self._buf += mapping[tid]
            try:
                decoded = self._buf.decode("utf-8")
                self._text += decoded
                self._buf = b""
            except UnicodeDecodeError:
                pass

        def get_next_output_text(self, finished=False, delta=True):
            calls.append(("next", finished, delta))
            out = self._text[self._offset :]
            self._offset = len(self._text)
            return out

    state = SimpleNamespace(detokenizer=FakeByteDetokenizer(), sent_tokens_offset=0)
    ft.seed_output_state(state, 1)
    assert state.sent_tokens_offset == 1
    assert state._hcu_first_token_seeded is True
    # Idempotent second call
    ft.seed_output_state(state, 1)
    assert len(calls) == 2

    # Second token from D completes '中' without duplicating anything
    state.detokenizer.update([2], stop_terminated=False)
    assert state.detokenizer.get_next_output_text(finished=False, delta=True) == "中"


# ---------------------------------------------------------------------------
# 2. mooncake_first_token_proxy.py eligibility & streaming protocol (incl. 8caed89)
# ---------------------------------------------------------------------------


def test_proxy_eligibility_matrix(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    base = {
        "model": "qwen38-next",
        "prompt": "hello",
        "stream": True,
        "max_tokens": 16,
    }
    assert proxy_ft.eligible("/v1/completions", base) is True
    assert proxy_ft.eligible("/v1/completions", {**base, "prompt": [1, 2, 3]}) is True
    for disabled in ("0", "false", "off", "no"):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", disabled)
        assert not proxy_ft.eligible("/v1/completions", base)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert proxy_ft.eligible("/v1/completions", base)

    # Disabled via env
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "0")
    assert proxy_ft.eligible("/v1/completions", base) is False
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")

    # Ineligible modes fall back to standard proxy path
    for endpoint, overrides in [
        ("/v1/chat/completions", {}),
        ("/v1/completions", {"stream": False}),
        ("/v1/completions", {"max_tokens": 0}),
        ("/v1/completions", {"max_tokens": True}),
        ("/v1/completions", {"prompt": ["a", "b"]}),
        ("/v1/completions", {"n": 2}),
        ("/v1/completions", {"echo": True}),
        ("/v1/completions", {"stop": ["\n"]}),
        ("/v1/completions", {"logprobs": 1}),
        ("/v1/completions", {"structured_outputs": {"json": "{}"}}),
        ("/v1/completions", {"bad_words": ["x"]}),
        ("/v1/completions", {"kv_transfer_params": {"do_remote_prefill": True}}),
    ]:
        assert proxy_ft.eligible(endpoint, {**base, **overrides}) is False


def test_first_token_noncanonical_fields_are_left_to_core(monkeypatch):
    from pydantic import ValidationError
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    base = dict(model="q", prompt="hi", stream=True, max_tokens=1)
    raw = dict(
        base, min_tokens="1", return_token_ids="false",
        stream_options={"include_usage": "false", "continuous_usage_stats": "false"},
    )
    assert not proxy_ft.eligible("/v1/completions", raw)
    parsed = CompletionRequest(**raw)
    assert parsed.min_tokens == 1 and parsed.return_token_ids is False
    assert parsed.stream_options.include_usage is False
    assert parsed.stream_options.continuous_usage_stats is False

    invalid = dict(base, stream_options={"include_usage": "not-a-boolean"})
    assert not proxy_ft.eligible("/v1/completions", invalid)
    with pytest.raises(ValidationError):
        CompletionRequest(**invalid)


class _FakeResponse:
    def __init__(self, json_body=None, lines=None, status=200):
        self._json = json_body
        self._lines = lines or []
        self.status_code = status
        self.headers = {}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aclose(self):
        self.closed = True


class _FakeClient:
    def __init__(self, post_handler=None, stream_handler=None):
        self._post_handler = post_handler
        self._stream_handler = stream_handler
        self.posts: list[tuple[str, dict, dict]] = []
        self.streams: list[tuple[str, dict, dict]] = []

    async def post(self, endpoint, json=None, headers=None, timeout=None):
        self.posts.append((endpoint, json, headers))
        return self._post_handler(endpoint, json, headers)

    @asynccontextmanager
    async def stream(self, method, endpoint, json=None, headers=None):
        self.streams.append((endpoint, json, headers))
        yield self._stream_handler(endpoint, json, headers)


@pytest.mark.parametrize("first_text", ["", "Hi"])
@pytest.mark.parametrize("return_token_ids", [False, True])
@pytest.mark.parametrize("usage_mode", ["summary", "continuous", "forced"])
def test_stream_first_token_emits_top_level_marker_and_joins_decode(
    first_text, return_token_ids, usage_mode
):
    prompt_ids = [10, 20, 30]
    first_tid = 248046

    def p_post(endpoint, body, headers):
        assert body["max_tokens"] == 1
        assert body["stream"] is False
        assert body["return_token_ids"] is True
        assert body["kv_transfer_params"][ft.FIRST_TOKEN_KEY] == {"version": 1}
        return _FakeResponse(
            json_body={
                "id": "cmpl-p1",
                "created": 12345,
                "model": "qwen38-next",
                "choices": [
                    {
                        "index": 0,
                        "text": first_text,
                        "finish_reason": "length",
                        "prompt_token_ids": prompt_ids,
                        "token_ids": [first_tid],
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                    "total_tokens": 4,
                },
                "kv_transfer_params": {
                    ft.FIRST_TOKEN_KEY: {
                        "version": 1,
                        "prompt_tokens": 3,
                        "token_id": first_tid,
                        "terminal": False,
                        ft.FORCE_USAGE_KEY: usage_mode == "forced",
                    }
                },
            }
        )

    def d_stream(endpoint, body, headers):
        assert body["prompt"] == prompt_ids
        assert body["add_special_tokens"] is False
        kvp = body["kv_transfer_params"]
        assert kvp["do_remote_prefill"] is True
        assert kvp[ft.FIRST_TOKEN_KEY]["token_id"] == first_tid
        d_chunk1 = {
            "id": "cmpl-d-other",
            "created": 99999,
            "model": "qwen38-next",
            "object": "text_completion",
            "choices": [
                {
                    "index": 0,
                    "text": " there",
                    "finish_reason": "stop",
                    "prompt_token_ids": prompt_ids,
                    "token_ids": [99],
                }
            ],
            ft.FIRST_TOKEN_KEY: {
                "version": 1,
                "token_id": first_tid,
                "prompt_tokens": 3,
            },
        }
        d_usage = {
            "id": "cmpl-d-other",
            "created": 99999,
            "model": "qwen38-next",
            "object": "text_completion",
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        }
        if usage_mode != "summary":
            d_chunk1["usage"] = d_usage["usage"]
        return _FakeResponse(
            lines=[
                f"data: {json.dumps(d_chunk1)}",
                f"data: {json.dumps(d_usage)}",
                "data: [DONE]",
            ]
        )

    p_client = _FakeClient(post_handler=p_post)
    d_client = _FakeClient(stream_handler=d_stream)
    prefill = {
        "client": p_client,
        "bootstrap_addr": "10.0.0.1:18998",
        "dp_engine_id": {0: "eng-p0"},
    }
    decode = {"client": d_client}
    req = {
        "model": "qwen38-next",
        "prompt": "hello",
        "stream": True,
        "max_tokens": 8,
        "return_token_ids": return_token_ids,
    }
    if usage_mode != "forced":
        req["stream_options"] = {
            "include_usage": True,
            "continuous_usage_stats": usage_mode == "continuous",
        }

    async def collect():
        return [
            chunk
            async for chunk in proxy_ft.stream_first_token(
                prefill, 0, decode, "/v1/completions", req, "req-1",
                max_model_len=128,
            )
        ]

    events = asyncio.run(collect())
    assert events[-1] == "data: [DONE]\n\n"
    payloads = [json.loads(e[6:]) for e in events[:-1]]

    # First SSE chunk from P carries top-level hcu_first_token even when text == ""
    first_chunk = payloads[0]
    assert first_chunk["id"] == "cmpl-p1"
    assert first_chunk["choices"][0]["text"] == first_text
    assert first_chunk["choices"][0]["finish_reason"] is None
    assert ft.FIRST_TOKEN_KEY not in first_chunk
    assert first_chunk["hcu_first_token"] == {
        "version": 1,
        "token_id": first_tid,
        "prompt_tokens": 3,
    }
    if return_token_ids:
        assert first_chunk["choices"][0]["prompt_token_ids"] == prompt_ids
        assert first_chunk["choices"][0]["token_ids"] == [first_tid]
    else:
        assert "prompt_token_ids" not in first_chunk["choices"][0]

    # Second SSE chunk from D has unified id/created, ack stripped, prompt_token_ids stripped
    second_chunk = payloads[1]
    assert second_chunk["id"] == "cmpl-p1"
    assert second_chunk["created"] == 12345
    assert ft.FIRST_TOKEN_KEY not in second_chunk
    assert "hcu_first_token" not in second_chunk
    assert "prompt_token_ids" not in second_chunk["choices"][0]
    assert second_chunk["choices"][0]["text"] == " there"

    counts = [p.get("usage", {}).get("completion_tokens") for p in payloads]
    assert counts == ([None, None, 2] if usage_mode == "summary" else [1, 2, 2])

    # Usage adjusted by +1 for P's token
    usage_chunk = payloads[2]
    assert usage_chunk["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }


@pytest.mark.parametrize("terminal", [False, True])
def test_stream_first_token_max_tokens_one_releases_only_when_non_terminal(terminal):
    release_called = []

    def p_post(endpoint, body, headers):
        return _FakeResponse(
            json_body={
                "id": "cmpl-one",
                "created": 100,
                "model": "qwen38-next",
                "choices": [
                    {
                        "index": 0,
                        "text": "ok",
                        "finish_reason": "stop" if terminal else "length",
                        "prompt_token_ids": [1, 2],
                        "token_ids": [7],
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "total_tokens": 3,
                },
                "kv_transfer_params": {
                    ft.FIRST_TOKEN_KEY: {
                        "version": 1,
                        "prompt_tokens": 2,
                        "token_id": 7,
                        "terminal": terminal,
                    }
                },
            }
        )

    def d_post(endpoint, body, headers):
        release_called.append(body)
        return _FakeResponse(status=200)

    p_client = _FakeClient(post_handler=p_post)
    d_client = _FakeClient(post_handler=d_post)
    prefill = {
        "client": p_client,
        "bootstrap_addr": "10.0.0.1:18998",
        "dp_engine_id": {0: "eng-p0"},
    }
    decode = {"client": d_client}
    req = {
        "model": "qwen38-next",
        "prompt": "hi",
        "stream": True,
        "max_tokens": 1,
    }

    async def run():
        out = [
            chunk
            async for chunk in proxy_ft.stream_first_token(
                prefill, 0, decode, "/v1/completions", req, "req-one",
                max_model_len=128,
            )
        ]
        if proxy_ft._cleanup_tasks:
            await asyncio.gather(*list(proxy_ft._cleanup_tasks))
        return out

    events = asyncio.run(run())
    assert len(d_client.streams) == 0
    assert events[-1] == "data: [DONE]\n\n"
    first_chunk = json.loads(events[0][6:])
    assert ft.FIRST_TOKEN_KEY not in first_chunk
    assert first_chunk["hcu_first_token"] == {
        "version": 1,
        "token_id": 7,
        "prompt_tokens": 2,
    }
    if terminal:
        assert len(release_called) == 0
    else:
        assert len(release_called) == 1
        assert release_called[0]["kv_transfer_params"][ft.FIRST_TOKEN_KEY] == {
            "version": 1,
            "release_only": True,
        }


# ---------------------------------------------------------------------------
# 3. Runtime adapters against real vLLM 0.33 classes
# ---------------------------------------------------------------------------


def test_output_processor_and_completion_serving_and_mooncake_scheduler_adapters(
    monkeypatch,
):
    from vllm import envs
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector as mc_mod,
    )
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.request import Request, RequestStatus

    mft.apply()
    # Idempotent
    assert mft.apply() == (False, False, False)

    # A. OutputProcessor.add_request validation
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    proc = OutputProcessor.__new__(OutputProcessor)
    proc.request_states = {}
    bad_producer = SimpleNamespace(
        request_id="r-bad-p",
        prompt_token_ids=[1, 2, 3],
        resumable=False,
        sampling_params=SimpleNamespace(
            max_tokens=4,
            stop=[],
            logprobs=None,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_decode": True,
                    ft.FIRST_TOKEN_KEY: {"version": 1},
                }
            },
        ),
    )
    with pytest.raises(ValueError, match="producer requires max_tokens=1"):
        proc.add_request(bad_producer, "hi")

    bad_consumer_v1 = SimpleNamespace(
        request_id="r-bad-d",
        prompt_token_ids=[1, 2, 3],
        resumable=False,
        sampling_params=SimpleNamespace(
            max_tokens=4,
            stop=[],
            logprobs=None,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    ft.FIRST_TOKEN_KEY: {
                        "version": 1,
                        "token_id": 9,
                        "prompt_tokens": 3,
                    },
                }
            },
        ),
    )
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    with pytest.raises(ValueError, match="V2 model runner"):
        proc.add_request(bad_consumer_v1, "hi")
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)

    release_only_req = SimpleNamespace(
        request_id="r-rel",
        prompt_token_ids=[0],
        resumable=False,
        sampling_params=SimpleNamespace(
            max_tokens=1,
            stop=[],
            logprobs=None,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    ft.FIRST_TOKEN_KEY: {"version": 1, "release_only": True},
                }
            },
        ),
    )
    with pytest.raises(ValueError, match="release-only"):
        proc.add_request(release_only_req, None)

    # B. OpenAIServingCompletion.completion_stream_generator injects ack once
    async def fake_orig(self, request, engine_inputs, result_generator, *args, **kwargs):
        yield 'data: {"choices": []}\n\n'
        yield 'data: {"choices": [{"index": 0, "text": "a"}]}\n\n'
        yield 'data: {"choices": [{"index": 0, "text": "b"}]}\n\n'
        yield "data: [DONE]\n\n"

    orig_saved = OpenAIServingCompletion._hcu_original_completion_stream_generator
    mod = ModuleType(mft.COMPLETION_SERVING_MODULE)

    class _FakeServing:
        completion_stream_generator = fake_orig

    mod.OpenAIServingCompletion = _FakeServing
    assert mft.apply_completion_serving(mod) is True
    assert mft.apply_completion_serving(mod) is False

    handoff = {"version": 1, "token_id": 77, "prompt_tokens": 5, "terminal": False}
    fake_req = SimpleNamespace(
        kv_transfer_params={"do_remote_prefill": True, ft.FIRST_TOKEN_KEY: handoff}
    )

    async def collect_stream():
        return [
            c
            async for c in _FakeServing().completion_stream_generator(
                fake_req, [], None
            )
        ]

    chunks = asyncio.run(collect_stream())
    assert ft.FIRST_TOKEN_KEY not in json.loads(chunks[0][6:])
    assert json.loads(chunks[1][6:])[ft.FIRST_TOKEN_KEY] == {
        "version": 1,
        "token_id": 77,
        "prompt_tokens": 5,
    }
    assert ft.FIRST_TOKEN_KEY not in json.loads(chunks[2][6:])
    assert chunks[3] == "data: [DONE]\n\n"
    assert orig_saved is not None

    # C. MooncakeConnectorScheduler: P no-truncation, D seeding & release_only,
    #    full-prompt remote match, and request_finished handoff payload
    sched = mc_mod.MooncakeConnectorScheduler.__new__(mc_mod.MooncakeConnectorScheduler)
    sched.is_kv_producer = True
    sched.is_kv_consumer = False
    sched._has_mamba = True
    sched._bounded_replay = False
    sched._reqs_not_processed = set()
    sched._reqs_need_send = {}
    sched._reqs_need_recv = {}
    sched.get_sw_clipped_blocks = lambda x: x

    p_req = Request(
        request_id="req-p",
        prompt_token_ids=[11, 22, 33, 44],
        sampling_params=SamplingParams(
            max_tokens=1,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_decode": True,
                    "transfer_id": "xfer-1",
                    ft.FIRST_TOKEN_KEY: {"version": 1},
                }
            },
        ),
        pooling_params=None,
    )
    sched.on_new_request(p_req)
    # Must NOT truncate last prompt token on Mamba when first-token handoff is active
    assert p_req.num_prompt_tokens == 4
    assert p_req.prompt_token_ids == [11, 22, 33, 44]

    # Simulate P finishing length-capped with 1 output token
    p_req.num_computed_tokens = 4
    p_req.append_output_token_ids(55)
    p_req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    delay_free, resp_params = sched.request_finished(p_req, ([10, 11],))
    assert delay_free is True
    assert resp_params == {
        ft.FIRST_TOKEN_KEY: {
            "version": 1,
            "prompt_tokens": 4,
            "token_id": 55,
            "terminal": False,
        }
    }

    # Simulate P finishing stopped (EOS on first token): terminal=True, no delay_free
    p_req_eos = Request(
        request_id="req-p-eos",
        prompt_token_ids=[11, 22, 33],
        sampling_params=SamplingParams(
            max_tokens=1,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_decode": True,
                    "transfer_id": "xfer-eos",
                    ft.FIRST_TOKEN_KEY: {"version": 1},
                }
            },
        ),
        pooling_params=None,
    )
    p_req_eos.num_computed_tokens = 3
    p_req_eos.append_output_token_ids(2)
    p_req_eos.status = RequestStatus.FINISHED_STOPPED
    delay_free_eos, resp_eos = sched.request_finished(p_req_eos, ([10],))
    assert delay_free_eos is False
    assert "xfer-eos" in sched._reqs_not_processed
    assert resp_eos[ft.FIRST_TOKEN_KEY]["terminal"] is True

    # Consumer D side: seed y1 into output_token_ids and match full prompt (4 tokens)
    d_sched = mc_mod.MooncakeConnectorScheduler.__new__(
        mc_mod.MooncakeConnectorScheduler
    )
    d_sched.is_kv_producer = False
    d_sched.is_kv_consumer = True
    d_sched._has_mamba = True
    d_sched._bounded_replay = False

    d_req = Request(
        request_id="req-d",
        prompt_token_ids=[11, 22, 33, 44],
        sampling_params=SamplingParams(
            max_tokens=8,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    "transfer_id": "xfer-1",
                    ft.FIRST_TOKEN_KEY: resp_params[ft.FIRST_TOKEN_KEY],
                }
            },
        ),
        pooling_params=None,
    )
    d_sched.on_new_request(d_req)
    assert d_req.num_prompt_tokens == 4
    assert list(d_req.output_token_ids) == [55]
    assert d_req.num_tokens == 5
    assert d_sched.get_num_new_matched_tokens(d_req, 0) == (4, True)

    # Consumer D release_only request aborts immediately before allocation
    rel_req = Request(
        request_id="req-rel",
        prompt_token_ids=[0],
        sampling_params=SamplingParams(
            max_tokens=1,
            extra_args={
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    "transfer_id": "xfer-rel",
                    ft.FIRST_TOKEN_KEY: {"version": 1, "release_only": True},
                }
            },
        ),
        pooling_params=None,
    )
    d_sched.on_new_request(rel_req)
    assert rel_req.abort_immediately is True
    # A rejected malformed API request may re-enter the scheduler solely
    # for abort-before-allocation cleanup. Do not re-parse the bad marker.
    rel_req.kv_transfer_params[ft.FIRST_TOKEN_KEY] = {"version": "invalid"}
    d_sched.on_new_request(rel_req)
    assert not rel_req.output_token_ids


def test_worker_empty_block_and_multipeer_stale_recv_errors():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector as mc_mod,
    )

    mooncake_pd.apply()
    worker = mc_mod.MooncakeConnectorWorker.__new__(mc_mod.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.is_kv_producer = False
    worker.finished_recving_reqs = set()
    worker._invalid_block_ids = MagicMock()
    worker._failed_recv_reqs = MagicMock()
    worker.xfer_stats = MagicMock()
    worker._is_hma_required = False

    # 1. Empty-block notify-only error must NOT add finished_recving_reqs or fail live
    empty_meta = SimpleNamespace(
        d_req_id="req-release-only",
        local_block_ids=([],),
        pull_tasks_count=1,
        failed=False,
    )
    pull_metas = {"xfer-empty": empty_meta}
    worker._handle_failed_recv(pull_metas, ["xfer-empty"], "peer gone")
    assert "req-release-only" not in worker.finished_recving_reqs
    assert empty_meta.pull_tasks_count == 0
    worker.xfer_stats.record_failed_recv.assert_not_called()

    # 2. Multi-peer stale error decrements count until final peer finishes
    mooncake_pd.note_finished_requests(worker, ["req-abandoned"])
    shared_meta = SimpleNamespace(
        d_req_id="req-abandoned",
        local_block_ids=([5, 6],),
        pull_tasks_count=2,
        failed=False,
    )
    first_peer = {"req-abandoned": shared_meta}
    second_peer = first_peer.copy()
    worker.process_pulling_result(
        SimpleNamespace(err_reqs=["req-abandoned"], err_msg="timeout", ok_reqs=[]),
        first_peer,
    )
    worker._handle_failed_recv(first_peer, list(first_peer), "FINISH")
    assert not first_peer
    assert shared_meta.pull_tasks_count == 1
    assert "req-abandoned" not in worker.finished_recving_reqs
    worker.process_pulling_result(
        SimpleNamespace(err_reqs=[], ok_reqs=["req-abandoned"]), second_peer
    )
    assert not second_peer
    assert shared_meta.pull_tasks_count == 0
    assert "req-abandoned" in worker.finished_recving_reqs


def test_proxy_script_imports_first_token_bridge(monkeypatch):
    spec = importlib.util.spec_from_file_location("mooncake_proxy_hcu_c3", PROXY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        assert mod.eligible is proxy_ft.eligible
        assert mod.stream_first_token is proxy_ft.stream_first_token
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")

        async def run():
            async def request_json():
                return {"prompt": [1, 2], "stream": True, "max_tokens": 8}

            async def decode_chunks():
                yield b"data: ordinary decode\n\n"

            prefill = _FakeClient(post_handler=lambda *_: _FakeResponse())
            response = _FakeResponse()
            response.aiter_bytes = decode_chunks
            decode = _FakeClient(stream_handler=lambda *_: response)
            state = mod.app.state
            state.ready = asyncio.Event()
            state.ready.set()
            producer = {"client": prefill, "bootstrap_addr": "host", "dp_engine_id": {0: "p"}}
            state.prefill_iterator = iter([(producer, 0)])
            state.decode_iterator = iter([0])
            state.decode_clients = [{"client": decode}]
            request = SimpleNamespace(app=mod.app, json=request_json)
            stream = await mod._handle_completions("/v1/completions", request)
            assert [chunk async for chunk in stream.body_iterator] == [
                b"data: ordinary decode\n\n"
            ]
            for _, body, _ in (prefill.posts[0], decode.streams[0]):
                assert ft.FIRST_TOKEN_KEY not in body["kv_transfer_params"]

        asyncio.run(run())
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.parametrize(
    ("mode", "expect_release", "expect_errors"),
    [
        ("http_200_sse_error", True, 1),
        ("http_200_empty_stream", True, 1),
        ("http_200_immediate_done", True, 1),
        ("http_200_usage_only_then_done", True, 1),
        ("http_200_missing_ack", True, 1),
        ("bool_ack", True, 1),
        ("float_ack", True, 1),
        ("extra_after_stop", False, 1),
        ("http_200_ack_without_terminal_choice", False, 1),
        ("http_500", True, 1),
        ("http_200_valid_ack", False, 0),
        ("http_200_valid_ack_stop_then_usage", False, 0),
        ("budget_d_forced", True, 0),
        ("budget_both_forced", True, 0),
        ("budget_no_usage", True, 0),
    ],
)
def test_stream_first_token_transfers_cleanup_ownership_only_after_valid_ack(
    mode, expect_release, expect_errors
):
    prompt_ids = [10, 20, 30]
    first_tid = 248046
    release_calls = []

    def p_post(endpoint, body, headers):
        return _FakeResponse(
            json_body={
                "id": "cmpl-p-ack",
                "created": 12345,
                "model": "qwen38-next",
                "choices": [
                    {
                        "index": 0,
                        "text": "Hi",
                        "finish_reason": "length",
                        "prompt_token_ids": prompt_ids,
                        "token_ids": [first_tid],
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                "kv_transfer_params": {
                    ft.FIRST_TOKEN_KEY: {
                        "version": 1,
                        "prompt_tokens": 3,
                        "token_id": first_tid,
                        "terminal": False,
                        ft.FORCE_USAGE_KEY: mode == "budget_both_forced",
                    }
                },
            }
        )

    def d_post(endpoint, body, headers):
        kvp = body["kv_transfer_params"]
        assert kvp[ft.FIRST_TOKEN_KEY]["release_only"] is True
        release_calls.append(headers["X-Request-Id"])
        return _FakeResponse(json_body={})

    def d_stream(endpoint, body, headers):
        if mode == "http_500":
            return _FakeResponse(status=500)
        if mode == "http_200_sse_error":
            return _FakeResponse(
                status=200,
                lines=[
                    'data: {"error": {"message": "decode failed", "code": 500}}',
                    "data: [DONE]",
                ],
            )
        if mode == "http_200_empty_stream":
            return _FakeResponse(status=200, lines=[])
        if mode == "http_200_immediate_done":
            return _FakeResponse(status=200, lines=["data: [DONE]"])
        if mode == "http_200_usage_only_then_done":
            usage_chunk = {
                "id": "cmpl-d",
                "created": 99,
                "model": "qwen38-next",
                "object": "text_completion",
                "choices": [],
                "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3},
            }
            return _FakeResponse(
                status=200, lines=[f"data: {json.dumps(usage_chunk)}", "data: [DONE]"]
            )
        if mode == "http_200_ack_without_terminal_choice":
            chunk = {
                "id": "cmpl-d",
                "created": 99,
                "model": "qwen38-next",
                "object": "text_completion",
                "choices": [{"index": 0, "text": " ok", "finish_reason": None}],
                ft.FIRST_TOKEN_KEY: {
                    "version": 1,
                    "token_id": first_tid,
                    "prompt_tokens": 3,
                },
            }
            return _FakeResponse(
                status=200, lines=[f"data: {json.dumps(chunk)}", "data: [DONE]"]
            )
        if mode.startswith("budget_"):
            budget_ack = {
                ft.FIRST_TOKEN_KEY: {
                    "version": 1,
                    "token_id": first_tid,
                    "prompt_tokens": 3,
                    "output_budget": 1,
                    ft.FORCE_USAGE_KEY: mode != "budget_no_usage",
                }
            }
            return _FakeResponse(
                status=200, lines=[f"data: {json.dumps(budget_ack)}", "data: [DONE]"]
            )
        if mode == "http_200_missing_ack":
            chunk = {
                "id": "cmpl-d",
                "created": 99,
                "model": "qwen38-next",
                "object": "text_completion",
                "choices": [{"index": 0, "text": "x", "finish_reason": "stop"}],
            }
            return _FakeResponse(status=200, lines=[f"data: {json.dumps(chunk)}", "data: [DONE]"])
        chunk = {
            "id": "cmpl-d",
            "created": 99,
            "model": "qwen38-next",
            "object": "text_completion",
            "choices": [{"index": 0, "text": " ok", "finish_reason": "stop"}],
            ft.FIRST_TOKEN_KEY: {
                "version": 1,
                "token_id": first_tid,
                "prompt_tokens": 3,
            },
        }
        if mode == "bool_ack":
            chunk[ft.FIRST_TOKEN_KEY]["version"] = True
        if mode == "float_ack":
            chunk[ft.FIRST_TOKEN_KEY]["token_id"] = float(first_tid)
        lines = [f"data: {json.dumps(chunk)}"]
        if mode == "extra_after_stop":
            lines.append('data: {"choices": [{"text":"extra","finish_reason":"stop"}]}')
        if mode == "http_200_valid_ack_stop_then_usage":
            usage_chunk = {
                "id": "cmpl-d",
                "created": 99,
                "model": "qwen38-next",
                "object": "text_completion",
                "choices": [],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
            lines.append(f"data: {json.dumps(usage_chunk)}")
        lines.append("data: [DONE]")
        return _FakeResponse(status=200, lines=lines)

    p_client = _FakeClient(post_handler=p_post)
    d_client = _FakeClient(post_handler=d_post, stream_handler=d_stream)
    prefill = {
        "client": p_client,
        "bootstrap_addr": "10.0.0.1:18998",
        "dp_engine_id": {0: "eng-p0"},
    }
    decode = {"client": d_client}
    req = {"model": "qwen38-next", "prompt": "hello", "stream": True, "max_tokens": 8}

    async def run():
        events = [
            ev
            async for ev in proxy_ft.stream_first_token(
                prefill, 0, decode, "/v1/completions", req, "req-ack-test",
                max_model_len=128,
            )
        ]
        if proxy_ft._cleanup_tasks:
            await asyncio.gather(*list(proxy_ft._cleanup_tasks))
        return events

    events = asyncio.run(run())
    assert events[-1] == "data: [DONE]\n\n"
    payloads = [json.loads(ev[6:]) for ev in events[:-1]]
    error_events = [p for p in payloads if "error" in p]
    assert len(error_events) == expect_errors
    if mode == "http_200_usage_only_then_done":
        assert len(payloads) == 2  # P and error only, no unacknowledged usage
    if mode == "extra_after_stop":
        assert len(payloads) == 3  # P, final D, protocol error
    if mode.startswith("budget_"):
        assert payloads[1]["choices"][0]["finish_reason"] == "length"
        # A force flag first learned in D's ACK only affects later chunks.
        counts = [p.get("usage", {}).get("completion_tokens") for p in payloads]
        assert counts == {
            "budget_no_usage": [None, None],
            "budget_d_forced": [None, 1, 1],
            "budget_both_forced": [1, 1, 1],
        }[mode]
        if mode != "budget_no_usage":
            assert payloads[1]["usage"] == payloads[2]["usage"] == {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "total_tokens": 4,
            }
    if expect_release:
        assert release_calls == ["req-ack-test-release"]
    else:
        assert release_calls == []


def test_runner_binding_does_not_hide_missing_dependencies(monkeypatch):
    def missing_module(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(mft, "import_module", missing_module)
    assert mft.apply_engine_runner_binding() == 0

    def broken_module(name):
        raise ModuleNotFoundError("missing dependency", name="dependency")

    monkeypatch.setattr(mft, "import_module", broken_module)
    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        mft.apply_engine_runner_binding()


def test_auto_selected_v2_runner_with_unset_env_succeeds(monkeypatch):
    from vllm import envs
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector as mc,
    )
    from vllm.v1.engine import async_llm, llm_engine

    mft.apply()
    # Both AsyncLLM and LLMEngine should propagate resolved use_v2_model_runner.
    assert getattr(async_llm.AsyncLLM, "_hcu_first_token_engine_runner_applied", False)
    assert getattr(llm_engine.LLMEngine, "_hcu_first_token_engine_runner_applied", False)

    # Simulate VLLM_USE_V2_MODEL_RUNNER unset (None) while Core auto-selected MRV2=True.
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", None)

    handoff_params = {
        "do_remote_prefill": True,
        ft.FIRST_TOKEN_KEY: {
            "version": 1,
            "token_id": 42,
            "prompt_tokens": 3,
        },
    }

    class _FakeDetok:
        def __init__(self):
            self.output_token_ids = []
            self.token_ids = []

        def update(self, new_token_ids, stop_terminated=False):
            self.output_token_ids.extend(new_token_ids)

        def get_next_output_text(self, finished=False, delta=True):
            return ""

    class _FakeOutputProcessor:
        def __init__(self):
            self.request_states = {}

        def add_request(self, request, prompt, *args, **kwargs):
            self.request_states[request.request_id] = SimpleNamespace(
                detokenizer=_FakeDetok(),
                stats=SimpleNamespace(num_generation_tokens=0),
            )
            return "added"

    fake_op_mod = ModuleType(mft.OUTPUT_PROCESSOR_MODULE)
    fake_op_mod.OutputProcessor = _FakeOutputProcessor
    assert mft.apply_output_processor(fake_op_mod) is True

    req_d = SimpleNamespace(
        request_id="req-auto-v2",
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        max_tokens=8,
        abort_immediately=False,
        resumable=False,
        kv_transfer_params=handoff_params,
        output_token_ids=[],
        append_output_token_ids=lambda tid: req_d.output_token_ids.append(tid),
        sampling_params=SimpleNamespace(
            max_tokens=8,
            stop=None,
            logprobs=None,
            extra_args={"kv_transfer_params": handoff_params},
        ),
    )

    # OutputProcessor with resolved _hcu_use_v2_model_runner=True accepts request even when env is None.
    proc = _FakeOutputProcessor()
    proc._hcu_use_v2_model_runner = True
    assert proc.add_request(req_d, "hi") == "added"
    assert proc.request_states["req-auto-v2"].detokenizer.output_token_ids == [42]

    # OutputProcessor with resolved _hcu_use_v2_model_runner=False rejects request.
    proc_v1 = _FakeOutputProcessor()
    proc_v1._hcu_use_v2_model_runner = False
    with pytest.raises(ValueError, match="V2 model runner"):
        proc_v1.add_request(req_d, "hi")

    # MooncakeConnectorScheduler reads self.vllm_config.use_v2_model_runner.
    sched = mc.MooncakeConnectorScheduler.__new__(mc.MooncakeConnectorScheduler)
    sched.vllm_config = SimpleNamespace(use_v2_model_runner=True)
    sched.on_new_request(req_d)
    assert req_d.output_token_ids == [42]

    req_v1 = SimpleNamespace(
        request_id="req-resolved-v1",
        num_prompt_tokens=3,
        max_tokens=8,
        abort_immediately=False,
        kv_transfer_params=handoff_params,
        output_token_ids=[],
        append_output_token_ids=lambda tid: None,
    )
    sched_v1 = mc.MooncakeConnectorScheduler.__new__(mc.MooncakeConnectorScheduler)
    sched_v1.vllm_config = SimpleNamespace(use_v2_model_runner=False)
    with pytest.raises(ValueError, match="V2 model runner"):
        sched_v1.on_new_request(req_v1)


def test_proxy_excludes_return_weight_versions(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    base = {"model": "qwen4", "prompt": "hi", "stream": True, "max_tokens": 8}
    assert proxy_ft.eligible("/v1/completions", base) is True
    assert (
        proxy_ft.eligible(
            "/v1/completions", dict(base, return_weight_versions=True)
        )
        is False
    )


@pytest.mark.parametrize("terminal", [False, True])
def test_forced_usage_propagated_from_producer_when_finishing_on_p(
    monkeypatch, terminal
):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)

    # 1. OpenAIServingCompletion.create_completion stamps FORCE_USAGE_KEY on P.
    class _FakePServing:
        enable_force_include_usage = True

        async def create_completion(self, request, *args, **kwargs):
            return SimpleNamespace(
                kv_transfer_params={
                    ft.FIRST_TOKEN_KEY: {
                        "version": 1,
                        "prompt_tokens": 3,
                        "token_id": 7,
                        "terminal": terminal,
                    }
                }
            )

        async def completion_stream_generator(
            self, request, engine_inputs, result_generator, *args, **kwargs
        ):
            yield "data: [DONE]\n\n"

    mod = ModuleType(mft.COMPLETION_SERVING_MODULE)
    mod.OpenAIServingCompletion = _FakePServing
    assert mft.apply_completion_serving(mod) is True
    req_p = SimpleNamespace(
        kv_transfer_params={
            "do_remote_decode": True,
            ft.FIRST_TOKEN_KEY: {"version": 1},
        }
    )
    resp = asyncio.run(_FakePServing().create_completion(req_p))
    assert resp.kv_transfer_params[ft.FIRST_TOKEN_KEY][ft.FORCE_USAGE_KEY] is True

    # 2. Proxy emits final usage chunk when finishing on P even without stream_options.
    release_calls = []

    def p_post(endpoint, body, headers):
        return _FakeResponse(
            json_body={
                "id": "cmpl-force-usage",
                "created": 123,
                "model": "qwen4",
                "choices": [
                    {
                        "index": 0,
                        "text": "Hi",
                        "finish_reason": "stop" if terminal else "length",
                        "prompt_token_ids": [1, 2, 3],
                        "token_ids": [7],
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                "kv_transfer_params": resp.kv_transfer_params,
            }
        )

    def d_post(endpoint, body, headers):
        release_calls.append(headers["X-Request-Id"])
        return _FakeResponse(json_body={})

    prefill = {
        "client": _FakeClient(post_handler=p_post),
        "bootstrap_addr": "10.0.0.1:18998",
        "dp_engine_id": {0: "eng-p0"},
    }
    decode = {"client": _FakeClient(post_handler=d_post)}
    req = {
        "model": "qwen4",
        "prompt": "hi",
        "stream": True,
        "max_tokens": 1 if not terminal else 8,
    }

    async def run():
        events = [
            ev
            async for ev in proxy_ft.stream_first_token(
                prefill, 0, decode, "/v1/completions", req, "req-force-usage",
                max_model_len=128,
            )
        ]
        if proxy_ft._cleanup_tasks:
            await asyncio.gather(*list(proxy_ft._cleanup_tasks))
        return events

    events = asyncio.run(run())
    assert events[-1] == "data: [DONE]\n\n"
    payloads = [json.loads(ev[6:]) for ev in events[:-1]]
    assert len(payloads) == 2
    assert payloads[1]["choices"] == []
    assert payloads[0]["usage"] == payloads[1]["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }
    assert release_calls == ([] if terminal else ["req-force-usage-release"])


def test_completion_stream_handles_effective_one_token_budget_before_admission(
    monkeypatch,
):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    closed = []

    class _FakeResultGen:
        async def aclose(self):
            closed.append(True)

    class _FakeDServing:
        model_config = SimpleNamespace(max_model_len=128)
        default_sampling_params = None
        override_max_tokens = 1
        enable_force_include_usage = True
        _extract_prompt_len = staticmethod(len)

        async def completion_stream_generator(
            self, request, engine_inputs, result_generator, *args, **kwargs
        ):
            pytest.fail("must not iterate original stream when effective budget is 1")
            yield ""

    mod = ModuleType(mft.COMPLETION_SERVING_MODULE)
    mod.OpenAIServingCompletion = _FakeDServing
    mod.get_max_tokens = lambda *args, **kwargs: 1
    assert mft.apply_completion_serving(mod) is True

    handoff = {"version": 1, "token_id": 11, "prompt_tokens": 3}
    req = SimpleNamespace(
        max_tokens=8,
        truncate_prompt_tokens=None,
        kv_transfer_params={"do_remote_prefill": True, ft.FIRST_TOKEN_KEY: handoff},
    )

    async def collect():
        return [
            chunk
            async for chunk in _FakeDServing().completion_stream_generator(
                req, [[1, 2, 3]], _FakeResultGen()
            )
        ]

    chunks = asyncio.run(collect())
    assert closed == [True]
    assert chunks[1] == "data: [DONE]\n\n"
    payload = json.loads(chunks[0][6:])
    assert payload == {
        ft.FIRST_TOKEN_KEY: {
            "version": 1,
            "token_id": 11,
            "prompt_tokens": 3,
            "output_budget": 1,
            ft.FORCE_USAGE_KEY: True,
        }
    }
