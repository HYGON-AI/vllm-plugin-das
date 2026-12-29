# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash text, multimodal and PCP position handling."""

from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

from .pcp_positions import prepare_pcp_positions


class _FlashRopeState:
    """Keep Core's buffers and M-RoPE logic, with a fast text-only writer."""

    def __init__(self, state):
        import torch

        self._state = state
        self._text = torch.arange(
            state.max_model_len, dtype=torch.int32, device=state.device
        ).expand(state.num_dims, -1)

    def __getattr__(self, name):
        return getattr(self._state, name)

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features):
        if mm_features:
            return self._state.init_prefill_positions(
                req_idx, model, prefill_token_ids, mm_features
            )

        # HY4 Flash text uses the same zero-based positions on every axis.
        # Write all absolute positions, including the cached prefix. The
        # normal per-slot update resets a previous multimodal delta as well.
        length = len(prefill_token_ids)
        if length > self._state.max_model_len:
            raise ValueError("HY4 Flash text positions exceed the request capacity")
        self._state.update_prefill_positions(req_idx, self._text[:, :length], 0)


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
            if getattr(self, "rope_state", None) is not None:
                self.rope_state = _FlashRopeState(self.rope_state)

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
