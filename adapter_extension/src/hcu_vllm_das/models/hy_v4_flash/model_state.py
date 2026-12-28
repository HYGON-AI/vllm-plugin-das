# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve Core state handling while preparing positions for PCP segments."""

from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

from .pcp_positions import prepare_pcp_positions


class HYV4FlashModelState(DeepseekV41ModelState):
    _flash_pcp = None

    def __init__(self, *args, **kwargs):
        from .pcp_runtime import check_stock_worker
        from .runtime import is_hcu_platform

        check_stock_worker()
        super().__init__(*args, **kwargs)
        # This hook belongs to the HY4 model worker, including workers that
        # never construct the plugin's PCP-specific runner.
        if is_hcu_platform():
            from .pcp_host_memory import configure_worker

            configure_worker()

    def configure_pcp(self, manager):
        if self._flash_pcp is not None and self._flash_pcp is not manager:
            raise RuntimeError("HY4 PCP manager changed during cache initialization")
        self._flash_pcp = manager

    def prepare_attn(
        self, input_batch, cudagraph_mode, block_tables, slot_mappings,
        attn_groups, kv_cache_config, for_capture=False, *args, **kwargs,
    ):
        # Both the V2 execute path and the graph capture path call this hook.
        metadata = super().prepare_attn(
            input_batch, cudagraph_mode, block_tables, slot_mappings,
            attn_groups, kv_cache_config, for_capture, *args, **kwargs,
        )
        if self._flash_pcp is None:
            return metadata
        return self._flash_pcp.attach_writes(
            metadata, cudagraph_mode, attn_groups, kv_cache_config, for_capture
        )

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
