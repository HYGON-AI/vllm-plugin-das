# SPDX-License-Identifier: Apache-2.0
"""Admission for the Qwen4 compressed-tensors expert checkpoint."""

from functools import wraps

from ..quantization.ct_w4a8_schema import packed_channel


def install_draft_config():
    # Core resolves MTP's own CT config after replacing the target config.
    # Keep its checkpoint mapping, ignore list and packed-module mappings.
    from vllm.models.qwen4_exp.amd import mtp

    original = getattr(mtp, "_make_draft_vllm_config", None)
    if original is None or getattr(original, "_hcu_w4a8", False):
        return

    @wraps(original)
    def make_draft(vllm_config, mtp_start_layer_idx):
        draft = original(vllm_config, mtp_start_layer_idx)
        source = draft.quant_config
        if draft.kernel_config.moe_backend == "aiter" and any(
            packed_channel(s, source.quant_format)
            for s in getattr(source, "target_scheme_map", {}).values()
        ):
            from .w4a8_moe import packed_config

            return packed_config(draft, source, mtp_start_layer_idx=mtp_start_layer_idx)
        return draft

    make_draft._hcu_w4a8 = True
    mtp._make_draft_vllm_config = make_draft
