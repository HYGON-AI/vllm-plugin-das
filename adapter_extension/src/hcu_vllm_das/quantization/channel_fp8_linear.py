# SPDX-License-Identifier: Apache-2.0
"""Canonical CT channel-FP8 linear weights shared by Qwen3 and Qwen4Exp."""

import torch
from compressed_tensors.quantization import QuantizationStrategy, QuantizationType
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonFP8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Fp8,
)
from vllm.model_executor.utils import is_weights_pre_processed


def is_channel_fp8(scheme):
    if scheme is None or scheme.get("format") != "float-quantized":
        return False
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    return (
        weight is not None
        and activation is not None
        and scheme.get("output_activations") is None
        and weight.type == activation.type == QuantizationType.FLOAT
        and weight.num_bits == activation.num_bits == 8
        and weight.strategy == QuantizationStrategy.CHANNEL
        and activation.strategy == QuantizationStrategy.TOKEN
        and weight.symmetric
        and activation.symmetric
        and not weight.dynamic
        and activation.dynamic is True
        and weight.block_structure is None
        and activation.block_structure is None
    )


def channel_fp8_linear(config, layer, prefix, method, *, require_channel):
    # Preserve Core's ignored layers, embeddings and transform wrappers.
    if type(method) is not CompressedTensorsLinearMethod:
        return method
    if (
        type(layer.scheme) is not CompressedTensorsW8A8Fp8
        or not is_channel_fp8(config.get_scheme_dict(layer, prefix))
    ):
        if not require_channel:
            # Preserve ordinary Qwen4 loading. Core will reject unsupported IPC.
            return method
        raise ValueError(
            "Qwen channel FP8 IPC requires channel weights and dynamic token quantization"
        )
    return ChannelFp8LinearMethod(config)


@register_weight_loader_v2_supported_method
class ChannelFp8LinearMethod(CompressedTensorsLinearMethod):
    supports_pre_processed_weights = True

    def process_weights_after_loading(self, layer):
        kernel = layer.scheme.fp8_linear
        if type(kernel) is not TritonFP8ScaledMMLinearKernel:
            raise ValueError("Qwen channel FP8 IPC requires the Core Triton scaled-MM layout")

        if not is_weights_pre_processed():
            super().process_weights_after_loading(layer)
        # The producer already transposed the checkpoint's [N, K] weights.
        # The consumer's create_weights call rebuilt the same Triton kernel.
        # Restore the non-tensor attributes without replacing either tensor.
        n, k = kernel.config.weight_shape
        if (
            layer.weight.is_meta
            or layer.weight_scale.device != layer.weight.device
            or layer.weight.shape != (k, n)
            or layer.weight.dtype != kernel.fp8_dtype
            or layer.weight.stride() != (1, k)
            or layer.weight_scale.shape != (n, 1)
            or layer.weight_scale.dtype != torch.float32
            or not layer.weight_scale.is_contiguous()
        ):
            raise ValueError("Invalid mapped Qwen channel FP8 linear tensor layout")
        layer.processed_weight_dims = (0, 1)
        layer.input_scale = None
