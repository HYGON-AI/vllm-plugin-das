# SPDX-License-Identifier: Apache-2.0
"""Keep legacy Kimi chunk preparation on scheduler-owned CPU metadata."""
from __future__ import annotations

import os
from types import ModuleType

from ._common import KIMI_K3_KDA_METADATA_MODULE, load_exact_module, require_class

TARGET_MODULE = KIMI_K3_KDA_METADATA_MODULE
PATCH_ID = "worker.op_opt.kimi_k3.cpu_chunk_metadata"
TARGETS = (f"{TARGET_MODULE}.KimiK3ROCmKDAMetadataBuilder._build_chunk_metadata",)
_MARKER = "_vllm_hcu_kimi_cpu_chunk_metadata_applied"


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    builder = require_class(
        target, "KimiK3ROCmKDAMetadataBuilder", TARGETS[0]
    )
    original_build = builder.build

    def build_metadata(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        if (os.environ.get("VLLM_HCU_K3_FUSED_DECODE_METADATA", "1") == "1"
                and common_prefix_len == 0 and len(args) <= 3
                and not (set(kwargs) - {"num_accepted_tokens",
                                       "num_decode_draft_tokens_cpu", "fast_build"})):
            from ._kimi_k3_decode_metadata import try_build

            accepted = args[0] if args else kwargs.get("num_accepted_tokens")
            drafts = (args[1] if len(args) > 1
                      else kwargs.get("num_decode_draft_tokens_cpu"))
            result = try_build(self, common_attn_metadata, accepted, drafts)
            if result is not None:
                return result
        result = original_build(self, common_prefix_len, common_attn_metadata,
                                *args, **kwargs)
        from vllm_hcu.model_executor.layers.kimi_k3_prefill import (
            LENGTHS_KEY, enabled,
        )
        if (enabled("VLLM_HCU_USE_KIMI_PREFILL_CPU_LENGTHS")
                and result.num_prefills > 0
                and result.spec_sequence_masks is None):
            # Fresh list owned by this metadata object, not the scheduler's
            # reusable pinned buffer. Decode-first order matches convolution.
            boundaries = common_attn_metadata.query_start_loc_cpu
            lengths = boundaries[:result.num_decodes + result.num_prefills + 1].diff().tolist()
            if result.nums_dict is None:
                result.nums_dict = {}
            result.nums_dict[LENGTHS_KEY] = lengths
        return result

    builder.build = build_metadata
    original = builder._build_chunk_metadata

    def build(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
        if os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "1").lower() in (
            "0", "false"
        ):
            # Upstream's CPU path preserves the FLA fallback payload as well
            # as FlashKDA compatibility, without the three device metadata
            # launches introduced by the Kimi subclass in 028.
            return target.GDNAttentionMetadataBuilder._build_chunk_metadata(
                self, prefill_query_start_loc, prefill_query_start_loc_cpu, device
            )
        return original(
            self, prefill_query_start_loc, prefill_query_start_loc_cpu, device
        )

    builder._build_chunk_metadata = build
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
