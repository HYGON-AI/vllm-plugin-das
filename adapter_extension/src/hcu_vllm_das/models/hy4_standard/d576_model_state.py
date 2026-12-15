# SPDX-License-Identifier: Apache-2.0
"""Publish exact standard HY4 prefill prefixes outside the PCP producer."""
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from ...hy4_d576 import PCPMetadata, enabled


class HYV4D576ModelState(DefaultModelState):
    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0,
                     model_specific_attn_metadata=None):
        metadata = model_specific_attn_metadata
        if (enabled() and not for_capture and input_batch.num_reqs > 0
                and bool(input_batch.is_prefilling_np[:input_batch.num_reqs].all())):
            metadata = PCPMetadata(input_batch, metadata)
        return super().prepare_attn(
            input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
            kv_cache_config, for_capture, ubatch_idx, metadata)
