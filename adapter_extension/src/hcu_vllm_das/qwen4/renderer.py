# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.utils.async_utils import make_async

from vllm.renderers.base import SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from vllm.renderers.hf import BaseHfRenderer
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt


class Qwen4Renderer(BaseHfRenderer):
    _server_owned_chat_template_kwargs = SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self._render_async = make_async(self._render, executor=self._executor)

    def validate_request_chat_template(self):
        raise VLLMValidationError("Qwen4 uses its native chat encoder.")

    def _render(self, conversation, params):
        kwargs = params.get_apply_chat_template_kwargs()
        kwargs.pop("chat_template", None)
        kwargs["tokenize"] = True
        try:
            ids = self.get_tokenizer().apply_chat_template(conversation, **kwargs)
        except (TypeError, ValueError) as exc:
            raise VLLMValidationError(str(exc)) from exc
        return parse_dec_only_prompt(ids)

    def render_messages(self, messages, params):
        conversation, mm_data, _ = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        if mm_data:
            raise VLLMValidationError("Qwen4 native chat currently accepts text only.")
        return conversation, self._render(conversation, params)

    async def render_messages_async(self, messages, params):
        conversation, mm_data, _ = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        if mm_data:
            raise VLLMValidationError("Qwen4 native chat currently accepts text only.")
        return conversation, await self._render_async(conversation, params)
