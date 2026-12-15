# SPDX-License-Identifier: Apache-2.0
"""Admission for the Qwen4 compressed-tensors expert checkpoint."""

from functools import wraps

from ..quantization.ct_w4a8_schema import schema_matches


def packed_channel(scheme, default_format):
    if not scheme or (scheme.get("format") or default_format) != "pack-quantized":
        return False
    w, a = scheme.get("weights"), scheme.get("input_activations")
    return (
        schema_matches(w, a)
        and getattr(a, "group_size", None) in (None, -1)
        and not scheme.get("output_activations")
        and not any(
            getattr(q, key, None) is not None
            for q in (w, a)
            for key in ("actorder", "scale_dtype")
        )
    )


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

            selected = packed_config(draft, source)
            # Core remaps ignored_layers / exclude_modules, but CT uses
            # "ignore". Remap only our private copy, once per draft.
            if selected is not draft and getattr(source, "ignore", None):
                selected.quant_config.ignore = mtp._remap_ignored_layers(
                    source.ignore, mtp_start_layer_idx
                )
            return selected
        return draft

    make_draft._hcu_w4a8 = True
    mtp._make_draft_vllm_config = make_draft
