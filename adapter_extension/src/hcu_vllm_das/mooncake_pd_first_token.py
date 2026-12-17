# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""P-side first-token handoff adapters for vLLM 0.33 Mooncake PD.

Installs four audited, zero-Core-mutation adapters:
1. ``OutputProcessor.add_request``: validates ``hcu_mooncake_pd_first_token`` handoff
   parameters before EngineCore admission and primes the incremental
   detokenizer on D with the token already emitted by P.
2. ``OpenAIServingCompletion.completion_stream_generator``: attaches a
   versioned acknowledgement to D's first SSE chunk so the proxy can verify
   D supports first-token continuation and strip the ack before forwarding.
3. ``MooncakeConnectorScheduler`` (``on_new_request``,
   ``get_num_new_matched_tokens``, ``request_finished``): keeps full prompt
   state ``h(N)`` on P (no Mamba last-token truncation), seeds ``y1`` into
   D's output history, handles ``release_only`` abort-before-allocation
   cleanup, and returns the versioned handoff payload from P.
4. ``OpenAIServingModels.show_available_models``: advertises the actual
   producer/consumer capability in the existing model discovery response.
"""

from __future__ import annotations

import functools
import inspect
import json
from importlib import import_module
from types import ModuleType

from .environment import _MASTER_SWITCH, _flag
from .first_token import (
    FIRST_TOKEN_KEY,
    FIRST_TOKEN_VERSION,
    FORCE_USAGE_KEY,
    handoff_params,
    seed_output_state,
    seed_token,
)

OUTPUT_PROCESSOR_MODULE = "vllm.v1.engine.output_processor"
MODELS_MODULE = "vllm.entrypoints.openai.models.serving"
COMPLETION_SERVING_MODULE = "vllm.entrypoints.openai.completion.serving"
MOONCAKE_MODULE = (
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
)

_OUTPUT_MARKER = "_hcu_first_token_output_processor_applied"
_OUTPUT_WRAPPER = "_hcu_first_token_output_processor_wrapper"
_COMPLETION_MARKER = "_hcu_first_token_completion_applied"
_COMPLETION_WRAPPER = "_hcu_first_token_completion_wrapper"
_MOONCAKE_MARKER = "_hcu_first_token_mooncake_applied"
_MOONCAKE_WRAPPER = "_hcu_first_token_mooncake_wrapper"
_ENGINE_RUNNER_MARKER = "_hcu_first_token_engine_runner_applied"
_ENGINE_RUNNER_WRAPPER = "_hcu_first_token_engine_runner_wrapper"
_ENGINE_RUNNER_TARGETS = (
    ("vllm.v1.engine.async_llm", "AsyncLLM"),
    ("vllm.v1.engine.llm_engine", "LLMEngine"),
)


class FirstTokenCompatibilityError(RuntimeError):
    """Raised when an audited vLLM 0.33 first-token seam drifts."""


def _load_exact_module(expected: str, module: ModuleType | None) -> ModuleType:
    target = import_module(expected) if module is None else module
    if not isinstance(target, ModuleType) or target.__name__ != expected:
        raise FirstTokenCompatibilityError(f"expected module {expected}, got {target!r}")
    return target


def _require_signature_prefix(fn, label: str, prefix: tuple[str, ...]) -> None:
    params = tuple(inspect.signature(fn).parameters)
    if params[: len(prefix)] != prefix:
        raise FirstTokenCompatibilityError(
            f"{label} signature changed: expected prefix {prefix}, got {params}"
        )


def _is_v2_model_runner_enabled(owner) -> bool:
    flag = getattr(owner, "_hcu_use_v2_model_runner", None)
    if flag is not None:
        return bool(flag)
    vllm_config = getattr(owner, "vllm_config", None)
    if vllm_config is not None:
        resolved = getattr(vllm_config, "use_v2_model_runner", None)
        if resolved is not None:
            return bool(resolved)
    from vllm import envs

    return bool(envs.VLLM_USE_V2_MODEL_RUNNER)


def apply_engine_runner_binding() -> int:
    """Propagate resolved vllm_config.use_v2_model_runner onto OutputProcessor."""
    applied = 0
    for mod_name, cls_name in _ENGINE_RUNNER_TARGETS:
        try:
            mod = import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name != mod_name:
                raise
            continue
        cls = getattr(mod, cls_name, None)
        if not isinstance(cls, type) or getattr(cls, _ENGINE_RUNNER_MARKER, False):
            continue
        orig_init = getattr(cls, "__init__", None)
        if not callable(orig_init):
            continue

        @functools.wraps(orig_init)
        def init_with_runner_flag(self, *args, _orig=orig_init, **kwargs):
            _orig(self, *args, **kwargs)
            output_processor = getattr(self, "output_processor", None)
            vllm_config = getattr(self, "vllm_config", None)
            if output_processor is not None and vllm_config is not None:
                resolved = getattr(vllm_config, "use_v2_model_runner", None)
                if resolved is not None:
                    output_processor._hcu_use_v2_model_runner = bool(resolved)

        setattr(init_with_runner_flag, _ENGINE_RUNNER_WRAPPER, True)
        cls._hcu_original_first_token_init = orig_init
        cls.__init__ = init_with_runner_flag
        setattr(cls, _ENGINE_RUNNER_MARKER, True)
        applied += 1
    return applied


def apply_output_processor(module: ModuleType | None = None) -> bool:
    target = _load_exact_module(OUTPUT_PROCESSOR_MODULE, module)
    cls = getattr(target, "OutputProcessor", None)
    if not isinstance(cls, type):
        raise FirstTokenCompatibilityError(
            f"{OUTPUT_PROCESSOR_MODULE}.OutputProcessor is unavailable"
        )
    add_request = getattr(cls, "add_request", None)
    if not callable(add_request):
        raise FirstTokenCompatibilityError(
            f"{OUTPUT_PROCESSOR_MODULE}.OutputProcessor.add_request is unavailable"
        )
    if getattr(cls, _OUTPUT_MARKER, False):
        if not getattr(add_request, _OUTPUT_WRAPPER, False):
            raise FirstTokenCompatibilityError(
                "HCU OutputProcessor first-token marker is stale"
            )
        return False
    _require_signature_prefix(
        add_request,
        f"{OUTPUT_PROCESSOR_MODULE}.OutputProcessor.add_request",
        ("self", "request", "prompt"),
    )
    if module is None:
        apply_engine_runner_binding()

    @functools.wraps(add_request)
    def hcu_add_request(self, request, prompt, *args, **kwargs):
        if not _flag(_MASTER_SWITCH, default=True):
            return add_request(self, request, prompt, *args, **kwargs)
        params = (getattr(request.sampling_params, "extra_args", None) or {}).get(
            "kv_transfer_params"
        )
        handoff = handoff_params(params)
        token_id = None
        # Validate before EngineCore admission so malformed internal protocol
        # requests become API errors instead of crashing the scheduler process.
        if handoff is not None:
            sampling = request.sampling_params
            if params.get("do_remote_decode") and sampling.max_tokens != 1:
                raise ValueError("HCU first-token producer requires max_tokens=1")
            if (
                sampling.stop
                or sampling.logprobs is not None
                or getattr(request, "resumable", False)
            ):
                raise ValueError("Unsupported HCU first-token sampling mode")
            if params.get("do_remote_prefill"):
                if handoff.get("release_only"):
                    # Reject before EngineCore admission so OpenAIServing's
                    # _with_kv_transfer_rejection_cleanup submits an
                    # abort_immediately release request and returns immediately
                    # without hanging waiting for an OutputProcessor output.
                    raise ValueError("HCU first-token release-only notification")
                if not _is_v2_model_runner_enabled(self):
                    raise ValueError("HCU first-token handoff requires V2 model runner")
                if sampling.max_tokens is None or sampling.max_tokens <= 1:
                    raise ValueError("HCU first-token decode requires max_tokens > 1")
                token_id = seed_token(params, len(request.prompt_token_ids or []))
        result = add_request(self, request, prompt, *args, **kwargs)
        if token_id is not None:
            seed_output_state(self.request_states[request.request_id], token_id)
        return result

    setattr(hcu_add_request, _OUTPUT_WRAPPER, True)
    cls._hcu_original_add_request = add_request
    cls.add_request = hcu_add_request
    setattr(cls, _OUTPUT_MARKER, True)
    return True


def apply_model_discovery(module: ModuleType | None = None) -> bool:
    """Advertise only the roles supported by this running engine."""
    target = _load_exact_module(MODELS_MODULE, module)
    cls = getattr(target, "OpenAIServingModels", None)
    original = getattr(cls, "show_available_models", None)
    if not inspect.iscoroutinefunction(original):
        raise FirstTokenCompatibilityError("OpenAIServingModels.show_available_models changed")
    if getattr(original, "_hcu_first_token_discovery", False):
        return False
    _require_signature_prefix(original, "show_available_models", ("self",))

    @functools.wraps(original)
    async def show_available_models(self, *args, **kwargs):
        models = await original(self, *args, **kwargs)
        if not _flag(_MASTER_SWITCH, default=True):
            return models
        engine = getattr(self, "engine_client", None)
        config = getattr(engine, "vllm_config", None)
        transfer = getattr(config, "kv_transfer_config", None)
        if getattr(transfer, "kv_connector", None) != "MooncakeConnector":
            return models
        # Never infer V2 from an environment default. Both the scheduler
        # config and the bound OutputProcessor must agree before admission.
        processor = getattr(engine, "output_processor", None)
        capability = {
            "version": FIRST_TOKEN_VERSION,
            "producer": transfer.is_kv_producer is True,
            "consumer": (
                transfer.is_kv_consumer is True
                and getattr(config, "use_v2_model_runner", None) is True
                and getattr(processor, "_hcu_use_v2_model_runner", None) is True
            ),
        }
        return models.model_copy(update={FIRST_TOKEN_KEY: capability})

    show_available_models._hcu_first_token_discovery = True
    cls.show_available_models = show_available_models
    return True


def apply_completion_serving(module: ModuleType | None = None) -> bool:
    target = _load_exact_module(COMPLETION_SERVING_MODULE, module)
    serving = getattr(target, "OpenAIServingCompletion", None)
    if not isinstance(serving, type):
        raise FirstTokenCompatibilityError(
            f"{COMPLETION_SERVING_MODULE}.OpenAIServingCompletion is unavailable"
        )
    original = getattr(serving, "completion_stream_generator", None)
    if not callable(original):
        raise FirstTokenCompatibilityError(
            f"{COMPLETION_SERVING_MODULE}.OpenAIServingCompletion."
            "completion_stream_generator is unavailable"
        )
    if getattr(serving, _COMPLETION_MARKER, False):
        if not getattr(original, _COMPLETION_WRAPPER, False):
            raise FirstTokenCompatibilityError(
                "HCU completion first-token marker is stale"
            )
        return False
    _require_signature_prefix(
        original,
        f"{COMPLETION_SERVING_MODULE}.OpenAIServingCompletion."
        "completion_stream_generator",
        ("self", "request", "engine_inputs", "result_generator"),
    )

    get_max_tokens = getattr(target, "get_max_tokens", None)

    @functools.wraps(original)
    async def stream(self, request, engine_inputs, result_generator, *args, **kwargs):
        if not _flag(_MASTER_SWITCH, default=True):
            async for chunk in original(
                self, request, engine_inputs, result_generator, *args, **kwargs
            ):
                yield chunk
            return
        params = getattr(request, "kv_transfer_params", None)
        handoff = handoff_params(params)
        pending_ack = bool(handoff is not None and params.get("do_remote_prefill"))
        if pending_ack and callable(get_max_tokens) and engine_inputs:
            model_config = getattr(self, "model_config", None)
            extract_prompt_len = getattr(self, "_extract_prompt_len", None)
            if model_config is not None and callable(extract_prompt_len):
                max_tokens = get_max_tokens(
                    model_config.max_model_len,
                    getattr(request, "max_tokens", None),
                    extract_prompt_len(engine_inputs[0]),
                    getattr(self, "default_sampling_params", None),
                    getattr(self, "override_max_tokens", None),
                    truncate_prompt_tokens=getattr(
                        request, "truncate_prompt_tokens", None
                    ),
                )
                if max_tokens == 1:
                    # D's effective budget is already consumed by P's first token.
                    # Close result_generator before iteration so D never admits it.
                    if result_generator is not None and hasattr(
                        result_generator, "aclose"
                    ):
                        await result_generator.aclose()
                    marker = {
                        key: handoff[key]
                        for key in ("version", "token_id", "prompt_tokens")
                    }
                    marker["output_budget"] = 1
                    if getattr(self, "enable_force_include_usage", False):
                        marker[FORCE_USAGE_KEY] = True
                    yield "data: " + json.dumps(
                        {FIRST_TOKEN_KEY: marker}, ensure_ascii=False
                    ) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return
        chunks = original(
            self, request, engine_inputs, result_generator, *args, **kwargs
        )
        try:
            async for chunk in chunks:
                if (
                    pending_ack
                    and chunk.startswith("data: ")
                    and chunk[6:].strip() != "[DONE]"
                ):
                    payload = json.loads(chunk[6:])
                    if payload.get("choices"):
                        payload[FIRST_TOKEN_KEY] = {
                            key: handoff[key]
                            for key in ("version", "token_id", "prompt_tokens")
                        }
                        chunk = (
                            "data: "
                            + json.dumps(payload, ensure_ascii=False)
                            + "\n\n"
                        )
                        pending_ack = False
                yield chunk
        finally:
            await chunks.aclose()

    orig_create = getattr(serving, "create_completion", None)
    if callable(orig_create) and not getattr(orig_create, _COMPLETION_WRAPPER, False):

        @functools.wraps(orig_create)
        async def create_completion(self, request, *args, **kwargs):
            response = await orig_create(self, request, *args, **kwargs)
            if not _flag(_MASTER_SWITCH, default=True):
                return response
            params = getattr(request, "kv_transfer_params", None) or {}
            if (
                FIRST_TOKEN_KEY in params
                and params.get("do_remote_decode")
                and getattr(self, "enable_force_include_usage", False)
            ):
                handoff = handoff_params(getattr(response, "kv_transfer_params", None))
                if handoff is not None:
                    handoff[FORCE_USAGE_KEY] = True
            return response

        setattr(create_completion, _COMPLETION_WRAPPER, True)
        serving._hcu_original_create_completion = orig_create
        serving.create_completion = create_completion

    setattr(stream, _COMPLETION_WRAPPER, True)
    serving._hcu_original_completion_stream_generator = original
    serving.completion_stream_generator = stream
    setattr(serving, _COMPLETION_MARKER, True)
    return True


def apply_mooncake_scheduler(module: ModuleType | None = None) -> bool:
    target = _load_exact_module(MOONCAKE_MODULE, module)
    sched_cls = getattr(target, "MooncakeConnectorScheduler", None)
    if not isinstance(sched_cls, type):
        raise FirstTokenCompatibilityError(
            f"{MOONCAKE_MODULE}.MooncakeConnectorScheduler is unavailable"
        )
    if getattr(sched_cls, _MOONCAKE_MARKER, False):
        return False

    orig_on_new = getattr(sched_cls, "on_new_request", None)
    orig_matched = getattr(sched_cls, "get_num_new_matched_tokens", None)
    orig_finished = getattr(sched_cls, "request_finished", None)
    if not all(callable(fn) for fn in (orig_on_new, orig_matched, orig_finished)):
        raise FirstTokenCompatibilityError(
            "MooncakeConnectorScheduler methods drifted from vLLM 0.33 API"
        )
    request_status = getattr(target, "RequestStatus", None)
    if request_status is None:
        from vllm.v1.request import RequestStatus as request_status

    @functools.wraps(orig_on_new)
    def on_new_request(self, request):
        if not _flag(_MASTER_SWITCH, default=True):
            return orig_on_new(self, request)
        params = request.kv_transfer_params
        # Core resubmits rejected consumer requests for cleanup, including
        # the original (possibly malformed) marker. Never seed these.
        if (
            params and params.get("do_remote_prefill") and FIRST_TOKEN_KEY in params
            and getattr(request, "abort_immediately", False)
        ):
            return
        handoff = handoff_params(params)
        if handoff is None:
            return orig_on_new(self, request)
        if params.get("do_remote_prefill"):
            if handoff.get("release_only"):
                # EngineCore aborts immediately after scheduler.add_request;
                # request_finished sends the empty receive notification.
                request.abort_immediately = True
                return
            if not _is_v2_model_runner_enabled(self):
                raise ValueError("HCU first-token handoff requires V2 model runner")
            token_id = seed_token(params, request.num_prompt_tokens)
            if request.max_tokens is None or request.max_tokens <= 1:
                raise ValueError("HCU first-token decode requires max_tokens > 1")
            if not getattr(request, "_hcu_first_token_seeded", False):
                if request.output_token_ids:
                    raise ValueError("HCU handoff requires an empty output history")
                request.append_output_token_ids(token_id)
                request._hcu_first_token_seeded = True
        elif params.get("do_remote_decode") and request.max_tokens != 1:
            raise ValueError("HCU first-token producer must generate exactly one token")
        # P computes h(N), including for GDN; D consumes y1 from h(N).
        return

    @functools.wraps(orig_matched)
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if not _flag(_MASTER_SWITCH, default=True):
            return orig_matched(self, request, num_computed_tokens)
        params = request.kv_transfer_params
        if (
            params
            and params.get("do_remote_prefill")
            and handoff_params(params) is not None
        ):
            assert not self.is_kv_producer
            token_ids = request.prompt_token_ids or []
            count = len(token_ids) - num_computed_tokens
            if count > 0:
                return count, True
            return 0, False
        return orig_matched(self, request, num_computed_tokens)

    @functools.wraps(orig_finished)
    def request_finished(self, request, block_ids):
        delay_free, response_params = orig_finished(self, request, block_ids)
        if not _flag(_MASTER_SWITCH, default=True):
            return delay_free, response_params
        params = request.kv_transfer_params
        if (
            not params
            or not params.get("transfer_id")
            or params.get("do_remote_prefill")
            or not params.get("do_remote_decode")
        ):
            return delay_free, response_params
        handoff = handoff_params(params)
        if handoff is not None and request.status in (
            request_status.FINISHED_LENGTH_CAPPED,
            request_status.FINISHED_STOPPED,
        ):
            if (
                request.num_computed_tokens < request.num_prompt_tokens
                or len(request.output_token_ids) != 1
            ):
                raise RuntimeError("Incomplete HCU first-token prefill")
            response_params = {
                FIRST_TOKEN_KEY: {
                    "version": FIRST_TOKEN_VERSION,
                    "prompt_tokens": request.num_prompt_tokens,
                    "token_id": request.output_token_ids[0],
                    "terminal": request.status == request_status.FINISHED_STOPPED,
                }
            }
        return delay_free, response_params

    for fn in (on_new_request, get_num_new_matched_tokens, request_finished):
        setattr(fn, _MOONCAKE_WRAPPER, True)
    sched_cls._hcu_original_on_new_request = orig_on_new
    sched_cls._hcu_original_get_num_new_matched_tokens = orig_matched
    sched_cls._hcu_original_request_finished = orig_finished
    sched_cls.on_new_request = on_new_request
    sched_cls.get_num_new_matched_tokens = get_num_new_matched_tokens
    sched_cls.request_finished = request_finished
    setattr(sched_cls, _MOONCAKE_MARKER, True)
    return True


def apply() -> tuple[bool, bool, bool]:
    """Install the handoff adapters before advertising support."""
    installed = (
        apply_output_processor(),
        apply_completion_serving(),
        apply_mooncake_scheduler(),
    )
    apply_model_discovery()
    return installed
