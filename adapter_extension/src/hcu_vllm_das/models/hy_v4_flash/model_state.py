# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve Core state handling while preparing positions for PCP segments."""

from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

from .pcp_positions import prepare_pcp_positions


class HYV4FlashModelState(DeepseekV41ModelState):
    def prepare_inputs(self, input_batch, req_states):
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if input_batch.pcp is not None and self.rope_state is not None:
            # Core uses one request cursor for every segment of that request.
            # PCP's disjoint segments already carry their actual token positions.
            prepare_pcp_positions(self.rope_state, input_batch, req_states)
            model_inputs["positions"] = self.rope_state.get_positions(
                input_batch.num_tokens_after_padding
            )
        return model_inputs
