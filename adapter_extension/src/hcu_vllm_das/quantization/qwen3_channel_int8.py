# SPDX-License-Identifier: Apache-2.0
"""Restore Qwen3 and Qwen3.5 CT channel INT8 weights over IPC."""

from compressed_tensors.quantization import QuantizationStrategy
import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsKVCacheMethod,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Int8,
)

from ..moe.int8_experts import is_bw1100_qwen35_ep
from ..qwen3_channel_int8_activation import QUANTIZATION
from ..slimquant import SlimQuantInt8Linear
from .channel_int8_ipc_moe import ChannelInt8IpcMoEMethod, is_channel_int8
from .qwen3_channel_fp8 import Qwen3ChannelFp8KVCacheMethod


class Qwen3ChannelInt8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION:
            return None
        supported_architectures = {
            "qwen3": ("Qwen3ForCausalLM",),
            "qwen3_5": ("Qwen3_5ForConditionalGeneration",),
            "qwen3_5_moe": ("Qwen3_5MoeForConditionalGeneration",),
            "qwen3_5_mtp": ("Qwen3_5MTP", "Qwen3_5MoeMTP"),
        }.get(getattr(hf_config, "model_type", None), ())
        architectures = getattr(hf_config, "architectures", None) or ()
        if (
            len(architectures) == 1
            and architectures[0] in supported_architectures
            and hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and hf_quant_cfg.get("format") == "int-quantized"
        ):
            return QUANTIZATION
        raise ValueError(
            "Qwen3 channel INT8 IPC requires a supported Qwen3 or Qwen3.5 CT INT8 checkpoint"
        )

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            moe = layer.moe_config
            parallel = moe.moe_parallel_config
            a3b_tp1 = (
                moe.moe_backend == "aiter"
                and moe.in_dtype == torch.bfloat16
                and parallel.tp_size == parallel.dp_size == parallel.pcp_size == parallel.sp_size == 1
                and not parallel.use_ep
                and not parallel.enable_eplb
                and moe.num_logical_experts == 256
                and moe.experts_per_token == 8
                and moe.hidden_dim == 2048
                and moe.intermediate_size_per_partition == 512
            )
            if not (a3b_tp1 or is_bw1100_qwen35_ep(moe)):
                raise ValueError("Qwen3.5 Channel INT8 IPC requires AITER A3B TP1 or BW1100 EP2/EP8")

            self._add_fused_moe_to_target_scheme_map()
            projections = (
                layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name,
            )
            scheme = self.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
            if not is_channel_int8(scheme) or any(
                self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}") != scheme
                for expert in range(moe.num_logical_experts)
                for projection in projections
            ):
                raise ValueError("Qwen3.5 requires uniform channel-INT8 routed experts")
            return ChannelInt8IpcMoEMethod(
                scheme["weights"], scheme["input_activations"], moe, prefix,
                # Retain the normal AITER selection and whole-call fallback on EP.
                vendor_solution="asm" if a3b_tp1 else None,
            )

        method = super().get_quant_method(layer, prefix)
        if type(method) is CompressedTensorsKVCacheMethod:
            if self.kv_cache_scheme is not None:
                raise ValueError("Qwen3 channel INT8 IPC requires the uncalibrated KV cache scheme")
            return Qwen3ChannelFp8KVCacheMethod(self)
        if type(method) is not CompressedTensorsLinearMethod:
            return method
        scheme = layer.scheme
        if (
            type(scheme) is not CompressedTensorsW8A8Int8
            or scheme.strategy != QuantizationStrategy.CHANNEL
            or scheme.is_static_input_scheme
            or not scheme.input_symmetric
        ):
            raise ValueError("Qwen3 channel INT8 IPC requires dynamic symmetric token quantization")
        return Qwen3ChannelInt8LinearMethod(self)


@register_weight_loader_v2_supported_method
class Qwen3ChannelInt8LinearMethod(SlimQuantInt8Linear):
    """Reuse the CT INT8 tensor-layout contract with its normal V2 loader."""
