# SPDX-License-Identifier: Apache-2.0
"""Preserve MTP hyperconnection axes through INT8 scaled MM."""

from compressed_tensors.quantization import QuantizationStrategy
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonInt8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Int8,
)


class HcInt8LinearMethod(CompressedTensorsLinearMethod):
    def apply(self, layer, x, bias=None):
        # MTP sends [tokens, HC branches, hidden] to its projection. Scaled MM
        # and its fake implementation both consume matrices.
        rows = x.reshape(-1, x.shape[-1])
        output = super().apply(layer, rows, bias)
        return output.reshape(*x.shape[:-1], sum(layer.logical_widths))


def configure_hc_int8(layer):
    # Leave Core's loader, weight conversion and TP gather intact. In
    # particular, a disk-loaded CT layer does not opt in to IPC restoration.
    method = getattr(layer, "quant_method", None)
    scheme = getattr(layer, "scheme", None)
    if (
        type(method) is CompressedTensorsLinearMethod
        and type(scheme) is CompressedTensorsW8A8Int8
        and scheme.strategy == QuantizationStrategy.CHANNEL
        and not scheme.is_static_input_scheme
        and scheme.input_symmetric
        and type(scheme.kernel) is TritonInt8ScaledMMLinearKernel
    ):
        layer.quant_method = HcInt8LinearMethod(method.quantization_config)
