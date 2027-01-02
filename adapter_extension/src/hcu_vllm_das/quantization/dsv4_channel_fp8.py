"""Keep Core CT linears while selecting owned V4 channel-FP8 experts."""

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)

from .dsv41_channel_fp8 import _field, _is_hcu

NAME = "hcu_dsv4_channel_fp8"


def is_dsv4(config):
    model_type = _field(config, "model_type")
    return model_type in ("deepseek_v4", "deepseek_v4_dspark") or (
        model_type == "deepseek_mtp"
        and "DeepSeekV4MTPModel" in (_field(config, "architectures") or ())
    )


def is_channel_scheme(scheme, quant_format):
    if scheme is None:
        return False
    weights, inputs = scheme.get("weights"), scheme.get("input_activations")
    return (
        (scheme.get("format") or quant_format) == "float-quantized"
        and scheme.get("output_activations") is None
        and all(
            _field(value, key) == expected
            for value, fields in (
                (weights, {"type": "float", "num_bits": 8, "strategy": "channel",
                           "dynamic": False, "symmetric": True}),
                (inputs, {"type": "float", "num_bits": 8, "strategy": "token",
                          "dynamic": True, "symmetric": True}),
            )
            for key, expected in fields.items()
        )
        and all(_field(value, name) is None for value in (weights, inputs)
                for name in ("block_structure", "group_size", "actorder"))
    )


class HcuDSV4ChannelFP8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return NAME

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (
            not _is_hcu()
            or not is_dsv4(hf_config)
            or user_quant not in (None, "compressed-tensors", NAME)
            or not isinstance(hf_quant_cfg, dict)
            or hf_quant_cfg.get("quant_method") != "compressed-tensors"
        ):
            return None
        groups = hf_quant_cfg.get("config_groups")
        if not isinstance(groups, dict):
            return None
        from .. import dsv4_decode, dsv4_prefill

        if dsv4_prefill.is_active() or dsv4_decode.is_active():
            return None
        for group in groups.values():
            if not isinstance(group, dict):
                continue
            if is_channel_scheme(group, hf_quant_cfg.get("format")):
                return NAME
        return None

    def get_quant_method(self, layer, prefix):
        if (
            not isinstance(layer, RoutedExperts)
            or layer.moe_config.moe_backend not in ("deep_gemm", "deep_gemm_mega_moe")
        ):
            return super().get_quant_method(layer, prefix)
        self._add_fused_moe_to_target_scheme_map()
        schemes = [
            self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}")
            for expert in range(layer.moe_config.num_logical_experts)
            for projection in (
                layer.ckpt_gate_proj_name,
                layer.ckpt_up_proj_name,
                layer.ckpt_down_proj_name,
            )
        ]
        if not schemes or not all(
            is_channel_scheme(scheme, self.quant_format) for scheme in schemes
        ):
            return super().get_quant_method(layer, prefix)
        if any(scheme != schemes[0] for scheme in schemes[1:]):
            raise ValueError("DeepSeek V4 channel-FP8 experts require identical schemes")
        if any(value is not None for value in (
            self.kv_cache_scheme, self.transform_config, self.online_quantization_config,
        )):
            raise ValueError("DeepSeek V4 channel-FP8 experts do not support CT transforms or KV schemes")
        from .channel_fp8_moe import create_channel_fp8_moe_method

        return create_channel_fp8_moe_method(
            schemes[0]["weights"], schemes[0]["input_activations"],
            layer.moe_config, prefix,
        )
