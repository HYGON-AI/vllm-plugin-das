# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.adapters import ParserEngineToolAdapter
from .parser import Qwen4Parser


class Qwen4ToolParser(ParserEngineToolAdapter):
    _parser_engine_cls = Qwen4Parser
