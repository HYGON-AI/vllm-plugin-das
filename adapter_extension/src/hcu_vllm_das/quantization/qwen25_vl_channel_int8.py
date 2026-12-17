# SPDX-License-Identifier: Apache-2.0
"""Restore Qwen2.5-VL CT channel-INT8 weights over strict IPC."""

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsKVCacheMethod,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Int8,
)

from ..qwen25_vl_channel_int8_activation import QUANTIZATION
from .channel_int8_ipc_moe import is_channel_int8
from .qwen3_channel_fp8 import Qwen3ChannelFp8KVCacheMethod
from .qwen3_channel_int8 import Qwen3ChannelInt8LinearMethod


class Qwen25VLChannelInt8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION:
            return None
        if (
            getattr(hf_config, "model_type", None) == "qwen2_5_vl"
            and getattr(hf_config, "architectures", None)
            == ["Qwen2_5_VLForConditionalGeneration"]
            and hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and hf_quant_cfg.get("format") == "int-quantized"
            and hf_quant_cfg.get("kv_cache_scheme") is None
        ):
            return QUANTIZATION
        raise ValueError("Qwen2.5-VL IPC requires a matching CT INT8 checkpoint")

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            raise ValueError("Qwen2.5-VL IPC does not support routed experts")
        method = super().get_quant_method(layer, prefix)
        if type(method) is CompressedTensorsKVCacheMethod:
            if self.kv_cache_scheme is not None:
                raise ValueError("Qwen2.5-VL IPC requires an uncalibrated KV scheme")
            return Qwen3ChannelFp8KVCacheMethod(self)
        if type(method) is not CompressedTensorsLinearMethod:
            return method
        if (
            type(layer.scheme) is not CompressedTensorsW8A8Int8
            or not is_channel_int8(self.get_scheme_dict(layer, prefix))
        ):
            raise ValueError("Qwen2.5-VL IPC requires channel INT8 and dynamic token INT8")
        return Qwen3ChannelInt8LinearMethod(self)
