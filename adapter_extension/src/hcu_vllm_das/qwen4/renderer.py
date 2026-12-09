# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.utils.async_utils import make_async

from vllm.renderers import base as _renderer_base

# vLLM 0.33 predates the shared renderer constant. Keep the same native
# chat-encoder keyword ownership when running on either supported release.
SERVER_OWNED_CHAT_TEMPLATE_KWARGS = getattr(
    _renderer_base, "SERVER_OWNED_CHAT_TEMPLATE_KWARGS",
    frozenset({"tokenize", "padding", "max_length", "tokenizer_kwargs"}),
)
from vllm.renderers import hf as _hf_renderer

# These HF-compatible tokenization methods still live on BaseRenderer in
# vLLM 0.33, before their extraction into BaseHfRenderer.
BaseHfRenderer = getattr(
    _hf_renderer, "BaseHfRenderer", _renderer_base.BaseRenderer,
)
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

    def _content_format(self):
        mm_config = self.model_config.multimodal_config
        # The native encoder recognizes media only in typed content parts.
        # Encoding placeholder strings as user text escapes their special IDs.
        if mm_config is not None and not mm_config.language_model_only:
            return "openai"
        return "string"

    @staticmethod
    def _attach_multimodal(prompt, mm_data, mm_uuids):
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_messages(self, messages, params):
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format=self._content_format(),
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt = self._render(conversation, params)
        return conversation, self._attach_multimodal(prompt, mm_data, mm_uuids)

    async def render_messages_async(self, messages, params):
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format=self._content_format(),
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt = await self._render_async(conversation, params)
        return conversation, self._attach_multimodal(prompt, mm_data, mm_uuids)
