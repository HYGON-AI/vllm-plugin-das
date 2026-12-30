# SPDX-License-Identifier: Apache-2.0
"""Count generated tokens after a prompt-supplied opener on Core 0.36."""

from collections.abc import Sequence

from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser


class PromptReasoningParser(DeepSeekR1ReasoningParser):
    _prompt_open = False

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        self._prompt_open = False
        super().set_prompt_token_ids(prompt_token_ids)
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
        # Core passes only generated ids, cumulative for streaming usage.
        # Keep its nested-marker handling when the output opens a span itself.
        if self._prompt_open and token_ids:
            # Respect a native fix, including one backported under the same
            # alias. Never pass a synthetic token to Core or edit its output.
            native = super().count_reasoning_tokens(token_ids)
            if native:
                return native
            for i, token in enumerate(token_ids):
                if token == self.start_token_id:
                    return native
                if token == self.end_token_id:
                    return i
            else:
                return len(token_ids)
        return super().count_reasoning_tokens(token_ids)
