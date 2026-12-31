# SPDX-License-Identifier: Apache-2.0
"""Count generated tokens after a prompt-supplied opener on Core 0.36."""

from collections.abc import Sequence

from hcu_adapter.infra import hcu_env
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser
from vllm.reasoning.hy_v3_reasoning_parser import HYV3ReasoningParser


class _PromptOpenCounter:
    _prompt_open = False

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        self._prompt_open = False
        super().set_prompt_token_ids(prompt_token_ids)
        if getattr(self, "_identity_parser", None) is not None:
            return
        # The template can append a newline after <think>. An opening marker
        # inside a previous turn or quoted in the user message is insufficient.
        for token in reversed(prompt_token_ids):
            if token == self.start_token_id:
                self._prompt_open = True
                break
            if token == self.end_token_id or not self.model_tokenizer.decode(
                [token]
            ).isspace():
                break

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        # Usage is computed from a cumulative prefix, possibly replayed on a
        # different parser. Do not carry state between calls or add fake ids.
        native = super().count_reasoning_tokens
        if (not self._prompt_open or not token_ids
                or token_ids[0] in (self.start_token_id, self.end_token_id)
                or not hcu_env.vllm_custom_ops_allowed()):
            return native(token_ids)
        # A prompt-aware Core counts the first generated content token itself.
        # Testing the entire output here would confuse a later span with it.
        if native(token_ids[:1]):
            return native(token_ids)

        depth = 1
        count = 0
        for i, token in enumerate(token_ids):
            if token == self.start_token_id:
                depth += 1
            elif token == self.end_token_id:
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


class PromptHYV3ReasoningParser(_PromptOpenCounter, HYV3ReasoningParser):
    """Keep Core's template suffix, effort selection and identity parser."""
