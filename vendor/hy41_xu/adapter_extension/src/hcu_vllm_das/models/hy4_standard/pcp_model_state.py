# SPDX-License-Identifier: Apache-2.0
"""Build genuine global VL state, then select PCP-local token rows."""

from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from ...environment import custom_ops_enabled
from .pcp_manager import HYV4PCPProducerManager


class HYV4PCPProducerModelState(DefaultModelState):
    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0,
                     model_specific_attn_metadata=None):
        from ...hy4_d576 import PCPMetadata, enabled

        metadata = model_specific_attn_metadata
        if enabled() and not for_capture:
            metadata = PCPMetadata(input_batch, metadata)
        return super().prepare_attn(
            input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
            kv_cache_config, for_capture, ubatch_idx, metadata)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hy4_pcp_manager = None
        mm = self.model_config.multimodal_config
        self._hy4_text_positions = (
            custom_ops_enabled()
            and self.rope_state is not None
            and self.rope_state.num_dims == 3
            and not self.model_config.enable_prompt_embeds
            and mm is not None
            and all(mm.get_limit_per_prompt(kind) == 0 for kind in ("image", "video"))
        )
        if self._hy4_text_positions:
            # Keep the original dummy/profile layout. Real text forwards use
            # three views of Core's already-partitioned positions, preserving
            # the M-RoPE kernel and its strided Q/K handling without staging
            # every full prompt as three Python lists on every PCP rank.
            self._hy4_text_profile_rope = self.rope_state
            self.rope_state = None

    def add_request(self, req_index, new_req_data):
        if self._hy4_text_positions and new_req_data.mm_features:
            raise ValueError("HY4 text-only producer cannot accept media features")
        return super().add_request(req_index, new_req_data)

    def configure_pcp(self, manager):
        if not isinstance(manager, HYV4PCPProducerManager):
            raise TypeError("HY4 producer state requires its owned PCP manager")
        if self._hy4_pcp_manager not in (None, manager):
            raise RuntimeError("HY4 producer state PCP owner changed")
        self._hy4_pcp_manager = manager

    def _manager(self):
        if self._hy4_pcp_manager is None:
            raise RuntimeError("HY4 producer state has no attached PCP layout owner")
        return self._hy4_pcp_manager

    def prepare_inputs(self, input_batch, req_states):
        manager = self._manager()
        if self._hy4_text_positions:
            if manager.local_layout is not None:
                manager.require_live_batch(input_batch)
            inputs = super().prepare_inputs(input_batch, req_states)
            inputs["positions"] = input_batch.positions.unsqueeze(0).expand(3, -1)
            return inputs
        if manager.local_layout is None:
            return super().prepare_inputs(input_batch, req_states)
        global_batch, layout = manager.require_live_batch(input_batch)
        inputs = super().prepare_inputs(global_batch, req_states)
        if inputs.get("positions") is not None:
            inputs["positions"] = layout.select(inputs["positions"], token_dim=1)
        return inputs

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self._hy4_text_positions:
            inputs["positions"] = self._hy4_text_profile_rope.get_positions(num_tokens)
        return inputs

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        manager = self._manager()
        if manager.local_layout is None:
            return super().prepare_inputs_embeds(
                scheduled_encoder_inputs, input_batch, req_states
            )
        global_batch, layout = manager.require_live_batch(input_batch)
        embeddings = super().prepare_inputs_embeds(
            scheduled_encoder_inputs, global_batch, req_states
        )
        return layout.select(embeddings, token_dim=0)
