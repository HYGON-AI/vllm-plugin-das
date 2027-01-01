# SPDX-License-Identifier: Apache-2.0
"""Count generated tokens after a prompt-supplied opener on Core 0.36."""

from collections.abc import Sequence

from hcu_adapter.infra import hcu_env
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser
from vllm.reasoning.deepseek_v3_reasoning_parser import DeepSeekV3ReasoningParser
from vllm.reasoning.hy_v3_reasoning_parser import HYV3ReasoningParser


class _PromptOpenCounter:
    _open_markers: tuple[int, int] | None = None

    def _counter_parser(self):
        return self if getattr(self, "_identity_parser", None) is None else None

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        self._open_markers = None
        super().set_prompt_token_ids(prompt_token_ids)
        parser = self._counter_parser()
        if parser is None or not hcu_env.vllm_custom_ops_allowed():
            return
        # The template can append a newline after <think>. An opening marker
        # inside a previous turn or quoted in the user message is insufficient.
        for token in reversed(prompt_token_ids):
            if token == parser.start_token_id:
                self._open_markers = (parser.start_token_id, parser.end_token_id)
                break
            if token == parser.end_token_id or not self.model_tokenizer.decode(
                [token]
            ).isspace():
                break

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        # Usage is computed from a cumulative prefix, possibly replayed on a
        # different parser. Do not carry state between calls or add fake ids.
        native = super().count_reasoning_tokens
        if (self._open_markers is None or not token_ids
                or token_ids[0] in self._open_markers
                or not hcu_env.vllm_custom_ops_allowed()):
            return native(token_ids)
        start, end = self._open_markers
        # A prompt-aware Core counts the first generated content token itself.
        # Testing the entire output here would confuse a later span with it.
        if native(token_ids[:1]):
            return native(token_ids)

        depth = 1
        count = 0
        for i, token in enumerate(token_ids):
            if token == start:
                depth += 1
            elif token == end:
                depth -= 1
                if not depth:
                    # The prompt-opened span is complete. Core owns every
                    # subsequent span, including an incomplete streaming tail.
                    return count + native(token_ids[i + 1:])
            else:
                count += 1
        return count


class PromptReasoningParser(_PromptOpenCounter, DeepSeekR1ReasoningParser):
    """Use Core's R1 extraction and include reasoning opened in the prompt."""


class PromptDeepSeekV3ReasoningParser(_PromptOpenCounter, DeepSeekV3ReasoningParser):
    """Keep Core's per-request choice between R1 and identity."""

    def _counter_parser(self):
        delegate = getattr(self, "_parser", None)
        return delegate if isinstance(delegate, DeepSeekR1ReasoningParser) else None


class PromptHYV3ReasoningParser(_PromptOpenCounter, HYV3ReasoningParser):
    """Keep Core's template suffix, effort selection and identity parser."""
