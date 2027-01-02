"""Decode the explicit V4 SlimQuant INT4-expert / INT8-linear policy."""

import copy

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.platforms import current_platform

from ..adapter_api import adapter_module
from ..slimquant import SlimQuantConfig

NAME = "hcu_dsv4_slimquant_w4a8"
MIXED_POLICY = {
    "attention": "w8a8-int8-channel except wo_a bf16 by default",
    "int4_scale_divisor": 16.0,
    "mtp_main_proj": "w8a8-int8-channel",
    "routed_experts": "w4a8-int4-channel",
    "shared_experts": "w8a8-int8-channel",
}
_INT8_SUFFIXES = (
    ".attn.fused_wqa_wkv", ".attn.wq_b", ".attn.wo_b",
    ".attn.indexer.wq_b", ".ffn.shared_experts.gate_up_proj",
    ".ffn.shared_experts.down_proj", ".main_proj",
)


def is_hcu():
    return current_platform.is_rocm() and current_platform.device_name == "hcu"


def is_v4(config):
    model_type = config.get("model_type") if isinstance(config, dict) else getattr(config, "model_type", None)
    architectures = config.get("architectures") if isinstance(config, dict) else getattr(config, "architectures", None)
    return model_type in ("deepseek_v4", "deepseek_v4_dspark") or (
        model_type == "deepseek_mtp" and "DeepSeekV4MTPModel" in (architectures or ())
    )


class HcuDSV4SlimQuantConfig(SlimQuantConfig):
    @classmethod
    def get_name(cls):
        return NAME

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (
            not is_hcu() or not is_v4(hf_config)
            or user_quant not in (None, "slimquant_w4a8", NAME)
            or not isinstance(hf_quant_cfg, dict)
            or hf_quant_cfg.get("quant_method") != "slimquant_w4a8"
            or "mixed_quantization" not in hf_quant_cfg
        ):
            return None
        from ..dsv4_slimquant_activation import check_health

        check_health()
        return NAME

    def __init__(self, config):
        if (
            config.get("quant_method") != "slimquant_w4a8"
            or config.get("activation_scheme") != "dynamic"
            or config.get("mixed_quantization") != MIXED_POLICY
            or config.get("ignore")
            or "mixed_precision" in config
        ):
            raise ValueError("V4 SlimQuant requires its complete INT4/INT8/BF16 mixed_quantization policy")
        super().__init__(copy.deepcopy(config))

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            if not prefix.endswith(".ffn.experts"):
                raise ValueError("V4 SlimQuant only admits Core's routed FFN expert group")
            from vllm.config import get_current_vllm_config
            from ..moe.dsv4_slimquant import HcuDSV4SlimQuantMoEMethod

            config = get_current_vllm_config()
            if (layer.moe_config.moe_backend == "aiter"
                    and config.parallel_config.tensor_parallel_size == 8):
                from ..moe.int8_experts import _device_architecture

                # Only gfx936 overrides the existing HIPC route, including on TP8.
                if _device_architecture() == "gfx936":
                    from ..moe.dsv4_aiter import V4AiterTP8Method

                    return V4AiterTP8Method(layer.moe_config, config)
            if getattr(layer.moe_config, "moe_backend", None) == "humming":
                from ..moe.humming_w4a8 import (
                    HcuHummingChannelW4A8MoEMethod,
                    supports_humming_w4a8_moe,
                )

                if supports_humming_w4a8_moe(None, layer.moe_config):
                    return HcuHummingChannelW4A8MoEMethod.from_slimquant(
                        layer.moe_config, prefix, quant_config=self
                    )
            return HcuDSV4SlimQuantMoEMethod(layer.moe_config, config)
        if isinstance(layer, LinearBase):
            if not prefix.endswith(_INT8_SUFFIXES):
                return UnquantizedLinearMethod()
            super().get_quant_method(layer, prefix)
            return adapter_module("dsv41_int8_linear").HcuDSV41Int8LinearMethod(self)
        return None
