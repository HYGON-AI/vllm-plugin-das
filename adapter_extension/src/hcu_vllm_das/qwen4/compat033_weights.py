# SPDX-License-Identifier: Apache-2.0
"""Fused expert metadata names for the original vLLM 0.33 loader."""
import functools


def metadata_mappings(layer, mapping):
    """Prepend exact metadata matches while retaining native shard decisions."""
    import torch
    extra = []
    for param, weight, expert, shard in mapping:
        if param not in ("experts.w13_weight", "experts.w2_weight"):
            continue
        # The checkpoint stores [E, 2*N, 1] and [E, H, 1] channel scales.
        name = param.removeprefix("experts.").removesuffix("weight") + "weight_scale"
        if isinstance(getattr(layer, name, None), torch.nn.Parameter):
            extra.append(("experts." + name, weight + ".weight_scale", expert, shard))
    return extra + mapping


def install():
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    original = RoutedExperts.get_expert_mapping
    if getattr(original, "_hcu_qwen4_metadata033", False):
        return

    @functools.wraps(original)
    def mapping(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        ctx = get_current_vllm_config_or_none()
        if (
            ctx is not None
            and isinstance(ctx.quant_config, (SlimQuantConfig, CompressedTensorsConfig))
            and bool({"Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP"}.intersection(
                getattr(ctx.model_config.hf_config, "architectures", None) or []
            ))
        ):
            return metadata_mappings(self, result)
        return result

    mapping._hcu_qwen4_metadata033 = True
    RoutedExperts.get_expert_mapping = mapping
