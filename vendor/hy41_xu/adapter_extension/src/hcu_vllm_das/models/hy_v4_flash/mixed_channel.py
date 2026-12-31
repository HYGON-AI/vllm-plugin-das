# SPDX-License-Identifier: Apache-2.0
"""Hy4.1 per-channel dense weights with FP8 activation QDQ and BF16 GEMM."""

import re

import torch
from torch import nn
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.utils import set_weight_attrs


from .opt_qdq import block_qdq

def qdq(x, group=0):
    if group == 128 and x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16 and x.numel() > 0 and x.numel() % 128 == 0:
        return block_qdq(x)
    a = x.float()
    if group:
        a = a.reshape(-1, group)
    s = a.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    y = (a / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return y.reshape_as(x).to(torch.bfloat16)


class FP8Channel(LinearMethodBase):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **attrs,
    ):
        m, n = sum(output_partition_sizes), input_size_per_partition
        if n % 128:
            raise ValueError("FP8 projection width must be divisible by 128")
        for name, shape, typ in [
            ("weight", (m, n), torch.float8_e4m3fn),
            ("weight_scale", (m, 1), torch.float32),
        ]:
            p = nn.Parameter(torch.empty(shape, dtype=typ), requires_grad=False)
            layer.register_parameter(name, p)
            params = dict(attrs, output_dim=0)
            if name == "weight":
                params["input_dim"] = 1
            set_weight_attrs(p, params)

    def process_weights_after_loading(self, layer):
        if layer.weight.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected E4M3FN weights")
        torch._assert_async(
            torch.all(torch.isfinite(layer.weight_scale) & (layer.weight_scale > 0))
        )
        layer.weight.data = (layer.weight.float() * layer.weight_scale).to(torch.bfloat16)

    def apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(qdq(x, 128), layer.weight, bias)


class MixedCT(CompressedTensorsConfig):
    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            raise ValueError("Native EP8 method required; refusing reference fallback")
        if isinstance(layer, LinearBase):
            match = re.search(
                r"(?:^|\.)layers\.(\d+)\.self_attn\.(linear_gate|q_b_proj|o_proj)$", prefix
            )
            if match and 1 <= int(match[1]) <= 41:
                return FP8Channel()
            return UnquantizedLinearMethod()
        return None
