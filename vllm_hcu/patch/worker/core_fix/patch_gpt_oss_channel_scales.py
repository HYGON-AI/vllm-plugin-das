"""Load GPT-OSS per-channel expert scales without treating them as weights."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import (
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.model_executor.models.gpt_oss"
PATCH_ID = "worker.core_fix.gpt_oss.channel_scales"
TARGET_SYMBOL = f"{TARGET_MODULE}.GptOssModel._load_weights_other"
_WRAPPER_MARKER = "_vllm_hcu_gpt_oss_channel_scales"


def apply_to_module(module: ModuleType) -> bool:
    gpt_oss = load_exact_module(TARGET_MODULE, module)
    model_class = require_class(gpt_oss, "GptOssModel", f"{TARGET_MODULE}.GptOssModel")
    original = require_callable(model_class, "_load_weights_other", TARGET_SYMBOL)
    if getattr(original, _WRAPPER_MARKER, False):
        return False
    require_exact_signature(
        original,
        TARGET_SYMBOL,
        positional=(
            "self", "ep_rank_end", "ep_rank_start", "heads_per_rank", "head_start",
            "weights", "stacked_params_mapping",
        ),
    )

    @functools.wraps(original)
    def load_with_channel_scales(
        self, ep_rank_end, ep_rank_start, heads_per_rank, head_start,
        weights, stacked_params_mapping,
    ):
        params = dict(self.named_parameters())
        loaded_scales = set()
        use_ep = self.parallel_config.enable_expert_parallel
        tp_size, tp_rank = gpt_oss.FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp(
            tp_size=gpt_oss.get_tensor_model_parallel_world_size(),
            dp_size=gpt_oss.get_dp_group().world_size,
            dp_rank=gpt_oss.get_dp_group().rank_in_group,
            pcp_size=gpt_oss.get_pcp_group().world_size,
            pcp_rank=gpt_oss.get_pcp_group().rank_in_group,
        )
        partition = gpt_oss.cdiv(self.config.intermediate_size, tp_size)
        start = tp_rank * partition
        end = min(start + partition, self.config.intermediate_size)

        def weights_without_channel_scales():
            for name, weight in gpt_oss.remap_moe_expert_weights(weights, params):
                if not name.endswith((".w13_weight_scale", ".w2_weight_scale")):
                    yield name, weight
                    continue
                if gpt_oss.is_pp_missing_parameter(name, self):
                    continue
                if name not in params:
                    streamed = (
                        self._get_streamed_expert_info(name, params)
                        if name.endswith(".w2_weight_scale") else None
                    )
                    if streamed is None:
                        yield name, weight
                        continue
                    expert_id, fused_name, _ = streamed
                    if getattr(params[fused_name], "quant_method", None) != "channel":
                        yield name, weight
                        continue
                    experts = self.get_submodule(fused_name.rsplit(".", 1)[0])
                    local_id = experts._map_global_expert_id_to_local_expert_id(expert_id)
                    if local_id == -1:
                        continue
                    if weight.ndim != 2 or weight.shape[0] != 1:
                        raise ValueError(
                            "Expected GPT-OSS streamed down scales [1, channels] "
                            f"for {name}, got {tuple(weight.shape)}"
                        )
                    scale = weight.t().contiguous()
                    parameter = params[fused_name][local_id]
                    if parameter.shape != scale.shape:
                        raise ValueError(
                            f"GPT-OSS channel scale shape mismatch for {name}: "
                            f"expected {tuple(parameter.shape)}, got {tuple(scale.shape)}"
                        )
                    parameter.copy_(scale)
                    loaded_scales.add(fused_name)
                    continue
                if getattr(params[name], "quant_method", None) != "channel":
                    yield name, weight
                    continue
                if weight.ndim != 3 or weight.shape[1] != 1:
                    raise ValueError(
                        "Expected GPT-OSS channel scales [experts, 1, channels] "
                        f"for {name}, got {tuple(weight.shape)}"
                    )
                if use_ep:
                    scale = weight[ep_rank_start:ep_rank_end]
                elif name.endswith(".w13_weight_scale"):
                    scale = weight[:, :, 2 * start : 2 * end]
                else:
                    scale = weight
                scale = scale.transpose(1, 2).contiguous()
                parameter = params[name]
                if parameter.shape != scale.shape:
                    raise ValueError(
                        f"GPT-OSS channel scale shape mismatch for {name}: "
                        f"expected {tuple(parameter.shape)}, got {tuple(scale.shape)}"
                    )
                parameter.copy_(scale)
                loaded_scales.add(name)

        loaded = original(
            self, ep_rank_end, ep_rank_start, heads_per_rank, head_start,
            weights_without_channel_scales(), stacked_params_mapping,
        )
        return loaded | loaded_scales

    setattr(load_with_channel_scales, _WRAPPER_MARKER, True)
    model_class._load_weights_other = load_with_channel_scales
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGET_SYMBOL", "apply", "apply_to_module"]
