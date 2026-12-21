# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 uses the Qwen XML grammar with dedicated control token IDs."""

from vllm.parser.qwen3 import Qwen3Parser


class Qwen4Parser(Qwen3Parser):
    CONFIG_NAME = "qwen4"

    def adjust_request(self, request):
        request = super().adjust_request(request)
        # Retain control tokens without inserting whitespace at their boundaries.
        # Honor an explicit client choice, including spaces_between_special_tokens=True.
        if "spaces_between_special_tokens" not in request.model_fields_set:
            request.spaces_between_special_tokens = False
        return request

    def __init__(self, tokenizer, tools=None, **kwargs):
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        if chat_kwargs.get("reasoning_effort") == "off":
            chat_kwargs["enable_thinking"] = False
        kwargs["chat_template_kwargs"] = chat_kwargs
        super().__init__(tokenizer, tools, **kwargs)
        if self.reasoning_parser_cls is not None:
            self._reasoning_parser = self.reasoning_parser_cls(tokenizer, **kwargs)
            self._reasoning_parser._parser_engine = self
        if self.tool_parser_cls is not None:
            self._tool_parser = self.tool_parser_cls(tokenizer, tools, **kwargs)
            self._tool_parser._parser_engine = self
