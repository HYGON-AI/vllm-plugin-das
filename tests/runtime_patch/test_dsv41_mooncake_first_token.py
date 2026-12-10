# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the server-side Mooncake first-token contracts."""

import asyncio
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from hcu_vllm_das import mooncake_first_token as protocol
from hcu_vllm_das import mooncake_first_token_frontend as frontend
from hcu_vllm_das import mooncake_rejection_receipt


ENDPOINT = "/v1/completions"
HANDOFF = {"version": 1, "token_id": 17, "prompt_tokens": 2}
SMOKE_SCRIPT = Path(__file__).resolve().parents[2] / "tools/smoke_dsv41_pd_first_token.py"


def frame(chunk):
    return json.loads(chunk.split("data: ", 1)[1])


@pytest.fixture
def completion_request():
    class CompletionRequest(NS):
        def to_sampling_params(self, max_tokens, *args, **kwargs):
            return NS(max_tokens=max_tokens)

    return CompletionRequest


def test_cleanup_receipt_is_scoped_to_one_request():
    backend = FastAPI()
    launcher = NS(init_entrypoints_middleware=lambda *args: None)
    submitted, other_returned = asyncio.Event(), asyncio.Event()

    class Engine:
        async def notify_kv_transfer_request_rejected(self, request_id, kv_transfer_params):
            pass

    mooncake_rejection_receipt.install(launcher, Engine)
    launcher.init_entrypoints_middleware(None, backend, ("generate",))

    @backend.post(ENDPOINT)
    async def reject(request: Request):
        transfer_id = request.headers[protocol.KV_CLEANUP_HEADER]
        if transfer_id == "xfer-a":
            await asyncio.create_task(Engine().notify_kv_transfer_request_rejected(
                "a", {"do_remote_prefill": True, "transfer_id": transfer_id},
            ))
            submitted.set()
            await other_returned.wait()
        else:
            await submitted.wait()
        return JSONResponse({}, status_code=404)

    async def run():
        async with httpx.AsyncClient(base_url="http://d", transport=httpx.ASGITransport(app=backend)) as d:
            first = asyncio.create_task(d.post(ENDPOINT, headers={protocol.KV_CLEANUP_HEADER: "xfer-a"}))
            try:
                other = await d.post(ENDPOINT, headers={protocol.KV_CLEANUP_HEADER: "xfer-b"})
                assert protocol.KV_CLEANUP_HEADER not in other.headers
            finally:
                other_returned.set()
            assert (await first).headers[protocol.KV_CLEANUP_HEADER] == "xfer-a"

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("key, authorized", [("valid", True), ("wrong", False)])
def test_smoke_readiness_uses_configured_model_api_key(monkeypatch, key, authorized):
    from urllib.error import HTTPError

    smoke = runpy.run_path(str(SMOKE_SCRIPT))
    wait_for_url = smoke["wait_for_url"]
    url = "http://d/v1/models"
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", key)

    class ProbeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def probe(request, timeout):
        calls.append(request.get_header("Authorization"))
        assert request.full_url == url
        if calls[-1] != "Bearer valid":
            raise HTTPError(url, 401, "Unauthorized", {}, None)
        return ProbeResponse()

    monkeypatch.setattr(wait_for_url.__globals__["HTTP"], "open", probe)
    deadline = wait_for_url.__globals__["time"].monotonic() + 2
    if authorized:
        wait_for_url(url, deadline, [])
    else:
        with pytest.raises(RuntimeError, match="Authentication failed.*401.*OPENAI_API_KEY"):
            wait_for_url(url, deadline, [])
    assert calls == [f"Bearer {key}"]


def test_frontend_seeds_text_state_once_and_confirms_decoder_stream(completion_request):
    params = {"do_remote_prefill": True, protocol.FIRST_TOKEN_KEY: HANDOFF}
    updated = []

    class Detokenizer:
        def update(self, tokens, stop_terminated):
            updated.extend(tokens)

        def get_next_output_text(self, finished, delta):
            assert not finished and delta
            return ""

    class OutputProcessor:
        request_states = {}

        def add_request(self, request):
            if request.request_id not in self.request_states:
                self.request_states[request.request_id] = NS(detokenizer=Detokenizer())

    class Completion:
        model_config = NS(max_model_len=128)
        default_sampling_params = {}
        override_max_tokens = None

        def _extract_prompt_len(self, engine_input):
            return len(engine_input)

        async def create_completion(self, request):
            return request

        async def completion_stream_generator(self, request, engine_inputs, result_generator):
            yield 'data: {"choices":[{"text":"B","token_ids":[18]}]}\n\n'
            yield "data: [DONE]\n\n"

    frontend.install(Completion, OutputProcessor, lambda *a, **kw: 2, completion_request)
    req = NS(request_id="req", prompt_token_ids=[13, 14], resumable=False,
             sampling_params=NS(extra_args={"kv_transfer_params": params}, detokenize=True,
                                logprobs=None, prompt_logprobs=None, stop=None))
    processor = OutputProcessor()
    processor.add_request(req)
    processor.add_request(req)
    assert updated == [17]
    assert processor.request_states["req"].sent_tokens_offset == 1

    async def run():
        chunks = [chunk async for chunk in Completion().completion_stream_generator(
            NS(kv_transfer_params=params, max_tokens=2, truncate_prompt_tokens=None), [[13, 14]], None)]
        assert frame(chunks[0])[protocol.FIRST_TOKEN_KEY] == HANDOFF

    asyncio.run(run())


@pytest.mark.parametrize("truncate,count,status", [(-1, 80, 200), (100, 2, 400)])
def test_first_token_uses_decode_truncation_before_prefill(truncate, count, status):
    pytest.importorskip("vllm")
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    prompt = list(range(count))
    sampled = []

    class RequestModel(CompletionRequest):
        pass

    class Completion:
        model_config = NS(max_model_len=128)
        enable_force_include_usage = False
        engine_client = NS(vllm_config=NS(use_v2_model_runner=True, kv_transfer_config=NS(
            kv_connector="HcuLayerSplitMooncakeConnector", kv_role="kv_producer",
        )))

        def create_error_response(self, message, param=None):
            return httpx.Response(400, json={"error": {"param": param, "message": str(message)}})

        def _extract_prompt_len(self, inputs):
            return len(inputs["prompt_token_ids"])

        async def render_completion_request(self, request):
            params = request.build_tok_params(self.model_config)
            return [params.apply_post_tokenization(None, {"prompt_token_ids": request.prompt})]

        async def create_completion(self, request):
            rendered = await self.render_completion_request(request)
            if isinstance(rendered, httpx.Response):
                return rendered
            assert request.max_tokens == 1
            sampled.append(rendered[0]["prompt_token_ids"])
            return httpx.Response(200)

        async def completion_stream_generator(self, *args):
            pytest.fail("P must respond with a single completion")
            yield

    class OutputProcessor:
        def add_request(self, request):
            pytest.fail("Unexpected real generation")

    frontend.install(Completion, OutputProcessor, lambda *args: 1, RequestModel)

    request = RequestModel(
        prompt=prompt, stream=False, max_tokens=1, truncate_prompt_tokens=truncate, truncation_side="left",
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "test", protocol.FIRST_TOKEN_KEY: {
            "version": protocol.FIRST_TOKEN_VERSION, protocol.DECODE_CONTEXT_LIMIT: 64,
        }},
    )
    response = asyncio.run(Completion().create_completion(request))
    assert response.status_code == status
    assert sampled == ([prompt[-63:]] if status == 200 else [])
