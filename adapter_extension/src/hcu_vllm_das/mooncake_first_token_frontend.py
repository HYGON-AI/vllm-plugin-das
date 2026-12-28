# SPDX-License-Identifier: Apache-2.0
"""Frontend hooks for first-token handoff with the vLLM 0.33 adapter."""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

from functools import wraps
from importlib import import_module
import json

from hcu_adapter.extensions import ExtensionSpec

from .mooncake_first_token import (
    DECODE_CONTEXT_LIMIT,
    FIRST_TOKEN_KEY,
    FORCE_USAGE_KEY,
    enabled,
    handoff_params,
    identity,
    seed_output_state,
    seed_token,
)

_installed = ()
_cleanup_hooks = ()


def validate_request(request, config):
    params = request.kv_transfer_params
    handoff = handoff_params(params)
    if handoff is None:
        return
    transfer = config.kv_transfer_config
    if transfer is None or transfer.kv_connector != "HcuLayerSplitMooncakeConnector":
        raise ValueError("Mooncake first-token handoff requires HcuLayerSplitMooncakeConnector")
    is_producer = params.get("do_remote_decode") is True
    is_consumer = params.get("do_remote_prefill") is True
    if is_producer == is_consumer or not params.get("transfer_id"):
        raise ValueError("Invalid Mooncake first-token handoff direction")
    if transfer.kv_role != ("kv_producer" if is_producer else "kv_consumer"):
        raise ValueError("Mooncake first-token handoff direction does not match the connector role")
    if not uses_gpu_model_runner(config):
        raise ValueError("Mooncake first-token handoff requires the V2 model runner")
    if (request.n not in (None, 1) or request.stop or request.echo
            or request.logprobs is not None or request.prompt_logprobs is not None
            or request.return_weight_versions):
        raise ValueError("Unsupported Mooncake first-token completion options")
    if is_producer:
        if (handoff.get("release_only") or request.stream or request.max_tokens is None
                or request.max_tokens < 1 or not 0 <= request.min_tokens <= 1):
            raise ValueError("Invalid Mooncake first-token producer request")
        limit = handoff.get(DECODE_CONTEXT_LIMIT)
        if DECODE_CONTEXT_LIMIT in handoff and (type(limit) is not int or limit <= 0):
            raise ValueError("Invalid Decode context limit in Mooncake handoff")
        return
    if not params.get("remote_bootstrap_addr") or not params.get("remote_engine_id"):
        raise ValueError("Mooncake first-token consumer is missing its remote producer")
    if handoff.get("release_only") is True:
        if request.stream or request.max_tokens != 1:
            raise ValueError("Invalid Mooncake first-token release request")
        return
    prompt = request.prompt
    if (not request.stream or request.max_tokens is None or request.max_tokens <= 1
            or not isinstance(prompt, list) or not prompt
            or any(type(token_id) is not int for token_id in prompt)
            or request.add_special_tokens or request.truncate_prompt_tokens is not None):
        raise ValueError("Mooncake first-token consumer requires the original tokenized prompt")
    token_id = seed_token(params, len(prompt))
    if token_id >= config.model_config.get_vocab_size():
        raise ValueError("Mooncake first-token handoff ID exceeds the model vocabulary")


def install_completion(completion, *, first_token):
    original_create = completion.create_completion

    @wraps(original_create)
    async def create_completion(self, request, *args, **kwargs):
        params = request.kv_transfer_params or {}
        marker = params.get(FIRST_TOKEN_KEY)
        release_only = isinstance(marker, dict) and marker.get("release_only") is True
        if not first_token and not release_only:
            return await original_create(self, request, *args, **kwargs)
        if FIRST_TOKEN_KEY in params:
            try:
                validate_request(request, self.engine_client.vllm_config)
            except ValueError as exc:
                return self.create_error_response(str(exc))
            if release_only:
                # Submit an already-aborted request. Sending an ordinary generation
                # through a paused engine could itself trigger a second rejection.
                from vllm.entrypoints.openai.completion.protocol import CompletionResponse

                if error := await self._check_model(request):
                    return error
                raw_request = args[0] if args else kwargs.get("raw_request")
                await self.engine_client.notify_kv_transfer_request_rejected(
                    request.request_id, params,
                    data_parallel_rank=self._get_data_parallel_rank(raw_request),
                )
                return CompletionResponse(
                    model=request.model or self.models.model_name(None), choices=[],
                    usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                )
        response = await original_create(self, request, *args, **kwargs)
        if FIRST_TOKEN_KEY in params and params.get("do_remote_decode") and self.enable_force_include_usage:
            handoff = handoff_params(getattr(response, "kv_transfer_params", None))
            if handoff is not None:
                handoff[FORCE_USAGE_KEY] = True
        return response

    completion.create_completion = create_completion
    return (completion, "create_completion", create_completion)


def install(completion, output_processor, get_max_tokens, completion_request):
    original_stream = completion.completion_stream_generator
    original_add = output_processor.add_request
    original_sampling = completion_request.to_sampling_params
    original_render = getattr(completion, "render_completion_request", None)

    async def render_completion_request(self, request, *args, **kwargs):
        params = request.kv_transfer_params or {}
        handoff = handoff_params(params) if params.get("do_remote_decode") else None
        decode_limit = handoff.get(DECODE_CONTEXT_LIMIT) if handoff else None
        if decode_limit is None:
            return await original_render(self, request, *args, **kwargs)

        prefill_limit = self.model_config.max_model_len
        truncate = request.truncate_prompt_tokens
        if truncate is not None:
            if truncate > decode_limit:
                return self.create_error_response(
                    f"truncate_prompt_tokens={truncate} cannot exceed Decode max_model_len={decode_limit}.",
                    param="truncate_prompt_tokens",
                )
            # -1 leaves one output slot in D. Cap at the full P context
            # so a prompt that cannot fit on P is rejected, not cut shorter.
            limit = decode_limit - 1 if truncate == -1 else truncate
            request = request.model_copy(update={"truncate_prompt_tokens": min(limit, prefill_limit)})
        inputs = await original_render(self, request, *args, **kwargs)
        if isinstance(inputs, list) and inputs:
            length = self._extract_prompt_len(inputs[0])
            if length >= min(prefill_limit, decode_limit):
                return self.create_error_response(
                    f"Prompt has {length} tokens and leaves no room for a first token on Prefill or Decode.",
                    param="prompt",
                )
        return inputs

    @wraps(original_sampling)
    def to_sampling_params(request, *args, **kwargs):
        sampling = original_sampling(request, *args, **kwargs)
        params = request.kv_transfer_params or {}
        if params.get("do_remote_decode") and handoff_params(params) is not None:
            # Core has already rendered and validated the original request.
            sampling.max_tokens = 1
        return sampling

    @wraps(original_stream)
    async def completion_stream_generator(self, request, engine_inputs, result_generator, *args, **kwargs):
        params = request.kv_transfer_params
        handoff = handoff_params(params)
        pending_ack = handoff is not None and params.get("do_remote_prefill") is True
        if pending_ack:
            max_tokens = get_max_tokens(
                self.model_config.max_model_len,
                request.max_tokens,
                self._extract_prompt_len(engine_inputs[0]),
                self.default_sampling_params,
                self.override_max_tokens,
                truncate_prompt_tokens=request.truncate_prompt_tokens,
            )
            if max_tokens == 1:
                # D's budget is already consumed by P's token. The native
                # iterator submits work only once iterated, so close it here.
                await result_generator.aclose()
                marker = dict(identity(handoff), output_budget=max_tokens)
                if self.enable_force_include_usage:
                    marker[FORCE_USAGE_KEY] = True
                yield "data: " + json.dumps({FIRST_TOKEN_KEY: marker}) + "\n\n"
                yield "data: [DONE]\n\n"
                return

        stream = original_stream(self, request, engine_inputs, result_generator, *args, **kwargs)
        try:
            async for chunk in stream:
                if pending_ack and chunk.startswith("data: ") and chunk[6:].strip() != "[DONE]":
                    payload = json.loads(chunk[6:])
                    if payload.get("choices"):
                        payload[FIRST_TOKEN_KEY] = identity(handoff)
                        chunk = "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                        pending_ack = False
                yield chunk
        finally:
            await stream.aclose()

    @wraps(original_add)
    def add_request(self, request, *args, **kwargs):
        sampling = request.sampling_params
        params = ((sampling.extra_args if sampling is not None else None) or {}).get(
            "kv_transfer_params"
        )
        handoff = handoff_params(params)
        token_id = None
        if handoff is not None:
            if (not sampling.detokenize or sampling.stop or request.resumable
                    or sampling.logprobs is not None or sampling.prompt_logprobs is not None):
                raise ValueError("Unsupported Mooncake first-token sampling options")
            if params.get("do_remote_prefill") and not handoff.get("release_only"):
                token_id = seed_token(params, len(request.prompt_token_ids or ()))
        already_added = request.request_id in self.request_states
        result = original_add(self, request, *args, **kwargs)
        if token_id is not None and not already_added:
            seed_output_state(self.request_states[request.request_id], token_id)
        return result

    completion.completion_stream_generator = completion_stream_generator
    output_processor.add_request = add_request
    completion_request.to_sampling_params = to_sampling_params
    hooks = (
        install_completion(completion, first_token=True),
        (completion, "completion_stream_generator", completion_stream_generator),
        (output_processor, "add_request", add_request),
        (completion_request, "to_sampling_params", to_sampling_params),
    )
    if original_render is not None:
        completion.render_completion_request = wraps(original_render)(render_completion_request)
        hooks += ((completion, "render_completion_request", completion.render_completion_request),)
    return hooks


def activate(context):
    del context
    global _installed, _cleanup_hooks
    if not _cleanup_hooks:
        from . import mooncake_legacy_prompt, mooncake_rejection_receipt

        launcher = import_module("vllm.entrypoints.launchers.app")
        engine = import_module("vllm.v1.engine.async_llm")
        _cleanup_hooks = mooncake_rejection_receipt.install(
            launcher, engine.AsyncLLM, attach_routes=mooncake_legacy_prompt.attach_routes,
        ) + mooncake_legacy_prompt.install_render_checks()
    if _installed:
        return
    completion = import_module("vllm.entrypoints.openai.completion.serving")
    if not enabled():
        _installed = (install_completion(completion.OpenAIServingCompletion, first_token=False),)
        return
    output = import_module("vllm.v1.engine.output_processor")
    _installed = install(
        completion.OpenAIServingCompletion, output.OutputProcessor, completion.get_max_tokens,
        completion.CompletionRequest,
    )


def check_health():
    if not _cleanup_hooks or any(getattr(owner, name) is not hook for owner, name, hook in _cleanup_hooks):
        raise RuntimeError("Mooncake rejection cleanup receipt hooks are unavailable")
    if not _installed or any(
        getattr(owner, method) is not wrapper for owner, method, wrapper in _installed
    ):
        raise RuntimeError("Mooncake first-token frontend hooks are unavailable")


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-mooncake-first-token",
        api_version=1,
        priority=80,
        capabilities=frozenset({"mooncake-first-token"}),
        activate=activate,
        check_health=check_health,
    )
