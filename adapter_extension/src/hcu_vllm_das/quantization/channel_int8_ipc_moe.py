# SPDX-License-Identifier: Apache-2.0
"""Restore canonical CT channel-INT8 experts through the registered AITER backend."""

from compressed_tensors.quantization import QuantizationStrategy, QuantizationType
from vllm.model_executor.layers.fused_moe.oracle.int8 import (
    convert_to_int8_moe_kernel_format,
    make_int8_moe_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import (  # noqa: E501
    CompressedTensorsW8A8Int8MoEMethod,
)

from ..moe.int8_experts import HcuAiterInt8Experts


def is_channel_int8(scheme):
    if scheme is None:
        return False
    w, a = scheme.get("weights"), scheme.get("input_activations")
    return (
        w is not None
        and a is not None
        and scheme.get("format") == "int-quantized"
        and scheme.get("output_activations") is None
        and w.type == a.type == QuantizationType.INT
        and w.num_bits == a.num_bits == 8
        and w.strategy == QuantizationStrategy.CHANNEL
        and a.strategy == QuantizationStrategy.TOKEN
        and w.symmetric
        and a.symmetric
        and not w.dynamic
        and a.dynamic is True
        and w.block_structure is None
        and a.block_structure is None
    )



class ChannelInt8IpcMoEMethod(CompressedTensorsW8A8Int8MoEMethod):
    supports_pre_processed_weights = True

    def __init__(self, weight_quant, input_quant, moe, layer_name, *, vendor_solution):
        super().__init__(weight_quant, input_quant, moe, layer_name)
        if self.experts_cls is not HcuAiterInt8Experts:
            raise ValueError("Channel INT8 IPC requires the Plugin AITER experts")
        self.vendor_solution = vendor_solution

    def process_weights_after_loading(self, layer):
        w1, w2 = layer.w13_weight, layer.w2_weight
        checked = convert_to_int8_moe_kernel_format(
            int8_backend=self.int8_backend, w13=w1, w2=w2, layer=layer,
            w13_scale=layer.w13_weight_scale,
        )
        if checked[0] is not w1 or checked[1] is not w2:
            raise ValueError("Channel INT8 IPC requires the AITER raw-weight layout")
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_int8_moe_kernel(
            int8_backend=self.int8_backend,
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )
        experts = self.moe_kernel.fused_experts
        experts.required_vendor_solution = self.vendor_solution
        experts.process_weights_after_loading(layer)
