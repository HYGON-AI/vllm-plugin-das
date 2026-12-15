# SPDX-License-Identifier: Apache-2.0
"""Render truncated legacy PD inputs with the selected Decode frontend."""

from functools import wraps

from fastapi import Request
from fastapi.responses import JSONResponse
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.renderers.online_renderer import OnlineRenderer

from .mooncake_first_token import PROMPT_DIGEST_KEY, prompt_digest


def token_ids(rendered):
    inputs = rendered[1] if isinstance(rendered, tuple) else rendered
    if (isinstance(inputs, list) and len(inputs) == 1
            and inputs[0].get("type") == "token"):
        return inputs[0]["prompt_token_ids"]
    return None


def render_response(handler, rendered):
    if not isinstance(rendered, ErrorResponse):
        ids = token_ids(rendered)
        if ids:
            return {"prompt_token_ids": ids}
        rendered = handler.create_error_response(
            "Truncated Mooncake PD requests require one text or token-ID prompt.", param="prompt",
        )
    return JSONResponse(rendered.model_dump(), status_code=rendered.error.code)


def attach_routes(app):
    @app.post("/v1/completions/mooncake-prompt", include_in_schema=False)
    async def render_completion(request: CompletionRequest, raw: Request):
        handler = raw.app.state.openai_serving_completion
        if handler is None:
            raise NotImplementedError("The model does not support Completions API")
        return render_response(handler, await handler.render_completion_request(request))

    @app.post("/v1/chat/completions/mooncake-prompt", include_in_schema=False)
    async def render_chat(request: ChatCompletionRequest, raw: Request):
        handler = raw.app.state.openai_serving_chat
        if handler is None:
            raise NotImplementedError("The model does not support Chat Completions API")
        return render_response(handler, await handler.render_chat_request(request))


def install_render_checks(renderer=OnlineRenderer):
    def check_prompt(render):
        @wraps(render)
        async def checked(self, request, **kwargs):
            result = await render(self, request, **kwargs)
            params = getattr(request, "kv_transfer_params", None) or {}
            if (params.get("do_remote_prefill") and PROMPT_DIGEST_KEY in params
                    and not isinstance(result, ErrorResponse)):
                ids = token_ids(result)
                if not ids or prompt_digest(ids) != params[PROMPT_DIGEST_KEY]:
                    return self.create_error_response(
                        "Decode prompt changed after Mooncake PD rendering.", param="prompt",
                    )
            return result
        return checked

    hooks = []
    for name in ("render_completion", "render_chat"):
        wrapper = check_prompt(getattr(renderer, name))
        setattr(renderer, name, wrapper)
        hooks.append((renderer, name, wrapper))
    return tuple(hooks)
