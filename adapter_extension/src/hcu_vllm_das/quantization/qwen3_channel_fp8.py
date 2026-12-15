# SPDX-License-Identifier: Apache-2.0
"""Restore Qwen3, Qwen3-VL and Qwen3.5 CT channel-FP8 weights with Core Triton."""

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsKVCacheMethod,
)
from vllm.model_executor.utils import is_weights_pre_processed

from ..qwen3_channel_fp8_activation import QUANTIZATION
from .channel_fp8_linear import channel_fp8_linear, is_channel_fp8


class Qwen3ChannelFp8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION:
            return None
        # Core rewrites the Qwen3.5 HF architecture for its MTP draft and
        # inherits the target's explicit quantization selection.
        supported_architectures = {
            "qwen3": ("Qwen3ForCausalLM",),
            "qwen3_moe": ("Qwen3MoeForCausalLM",),
            "qwen3_vl": ("Qwen3VLForConditionalGeneration",),
            "qwen3_5": ("Qwen3_5ForConditionalGeneration",),
            "qwen3_5_moe": ("Qwen3_5MoeForConditionalGeneration",),
            "qwen3_5_mtp": ("Qwen3_5MTP", "Qwen3_5MoeMTP"),
        }.get(getattr(hf_config, "model_type", None), ())
        architectures = getattr(hf_config, "architectures", None) or ()
        if (
            len(architectures) == 1
            and architectures[0] in supported_architectures
            and hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and hf_quant_cfg.get("format") == "float-quantized"
        ):
            return QUANTIZATION
        raise ValueError(
            "Qwen3 channel FP8 IPC requires a supported Qwen3-family CT FP8 checkpoint"
        )

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            from .qwen35_channel_fp8 import Qwen35ChannelFp8Method
            from .qwen3_235b_channel_fp8 import Qwen3235BChannelFp8Method

            moe = layer.moe_config
            if (
                moe.num_logical_experts == 128
                and moe.hidden_dim == 4096
                and moe.intermediate_size_per_partition == 384
                and moe.moe_parallel_config.tp_size == 4
            ):
                method_class = Qwen3235BChannelFp8Method
            else:
                method_class = Qwen35ChannelFp8Method

            self._add_fused_moe_to_target_scheme_map()
            projections = (
                layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name,
            )
            scheme = self.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
            if not is_channel_fp8(scheme) or any(
                self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}") != scheme
                for expert in range(layer.moe_config.num_logical_experts)
                for projection in projections
            ):
                raise ValueError("Qwen3 channel FP8 IPC requires uniform channel FP8 routed experts")
            return method_class(
                scheme["weights"], scheme["input_activations"], layer.moe_config
            )

        method = super().get_quant_method(layer, prefix)
        if type(method) is CompressedTensorsKVCacheMethod:
            if self.kv_cache_scheme is not None:
                raise ValueError("Qwen3 channel FP8 IPC requires the uncalibrated KV cache scheme")
            return Qwen3ChannelFp8KVCacheMethod(self)
        return channel_fp8_linear(self, layer, prefix, method, require_channel=True)


class Qwen3ChannelFp8KVCacheMethod(CompressedTensorsKVCacheMethod):
    def process_weights_after_loading(self, layer):
        if not is_weights_pre_processed():
            super().process_weights_after_loading(layer)
            return

        for name in ("_k_scale", "_v_scale", "_q_scale"):
            scale = getattr(layer, name)
            if scale.is_meta or scale.shape != (1,) or scale.dtype != torch.float32:
                raise ValueError(f"Invalid mapped Qwen3 FP8 KV buffer {name}")

            setattr(layer, f"{name}_float", scale.item())

        # The CT producer already consumed the loader parameters. Keep the
        # mapped device buffers and restore the scalar CPU copies used by
        # attention backends.
        for name in ("k_scale", "v_scale", "q_scale", "k_zero_point", "v_zero_point", "q_zero_point"):
            delattr(layer, name)
        layer._k_scale_cpu = layer._k_scale.detach().reshape(()).to("cpu")
        layer._v_scale_cpu = layer._v_scale.detach().reshape(()).to("cpu")
