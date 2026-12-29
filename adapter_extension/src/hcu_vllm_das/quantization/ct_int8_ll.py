# SPDX-License-Identifier: Apache-2.0
"""Batched channel INT8 experts for mixed compressed-tensors checkpoints."""
from types import SimpleNamespace

import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
)
from vllm.model_executor.utils import replace_parameter

from ..moe.ct_w4a8_runtime import HcuCTMaskedExperts, make_prepare
from .channel_w4a8 import CompressedTensorsW8A8Int8MoEMethod
from .ct_w4a8 import validate_topology
from .ct_w4a8_method import _resolve_deferred_reduction


def _masked_ops():
    import deepgemm
    from lightop import activation

    pack = getattr(deepgemm, "pack_i8_masked_weight", None)
    gemm = getattr(deepgemm, "m_grouped_i8_gemm_nt_masked", None)
    fuse_silu_mul_quant_ep = getattr(activation, "fuse_silu_mul_quant_ep", None)
    if not all(map(callable, (pack, gemm, fuse_silu_mul_quant_ep))):
        raise RuntimeError("DeepEP LL needs DeepGEMM masked INT8 pack/GEMM and LightOp SiLU")

    def masked(a, b, output, counts, hint):
        # DeepEP and Core use [E,M,1] / [E,N,1]. DeepGEMM expects matrices.
        x, sx = a
        w, sw = b
        gemm((x, sx.view(x.shape[:2])), (w, sw.view(output.shape[0], output.shape[2])),
             output, counts, hint)

    return SimpleNamespace(pack=pack, gemm_masked=masked, silu_quant_ep=fuse_silu_mul_quant_ep)


def _pack(weight, scale, pack):
    if (weight.ndim != 3 or weight.dtype != torch.int8 or not weight.is_contiguous()
            or weight.shape[1] % 32 or weight.shape[2] % 64
            or scale.shape != (*weight.shape[:2], 1) or scale.dtype != torch.float32
            or scale.device != weight.device):
        raise ValueError("Expected aligned INT8 [E,N,K] with FP32 channel scales [E,N,1]")
    packed = pack(weight)
    if (packed.dtype != weight.dtype or packed.device != weight.device
            or packed.numel() != weight.numel() or packed.shape[0] != weight.shape[0]
            or not packed.is_contiguous()):
        raise ValueError("DeepGEMM INT8 pack changed the expert storage contract")
    return packed


class MaskedChannelInt8Experts(HcuCTMaskedExperts):
    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return (weight_key, activation_key) == (kInt8StaticChannelSym, kInt8DynamicTokenSym)


class MaskedChannelInt8Method(CompressedTensorsW8A8Int8MoEMethod):
    """Reuse Core's weight loader, apply and quantization, and the CT LL dispatcher."""

    def __init__(self, weight, activation, moe):
        # The caller has already exhausted the Core INT8 oracle.
        CompressedTensorsMoEMethod.__init__(self, moe)
        self._config = get_current_vllm_config()
        validate_topology(self._config, moe)
        if (moe.has_bias or moe.in_dtype != torch.bfloat16 or not moe.is_act_and_mul
                or getattr(moe.activation, "value", moe.activation) != "silu"
                or moe.swiglu_alpha not in (None, 1.0) or moe.swiglu_beta not in (None, 0.0)
                or moe.swiglu_limit not in (None, 0.0)):
            raise ValueError("Masked INT8 requires bias-free BF16 gated SiLU without clamping")
        self.weight_quant, self.input_quant = weight, activation
        self.static_input_scales = False
        self.experts_cls = MaskedChannelInt8Experts
        self._ops = _masked_ops()

    def get_fused_moe_quant_config(self, layer):
        return int8_w8a8_moe_quant_config(
            layer.w13_weight_scale, layer.w2_weight_scale, None, None,
            per_act_token_quant=True, per_out_ch_quant=True,
        )

    def process_weights_after_loading(self, layer):
        if self.moe_kernel is not None:
            raise RuntimeError("Masked INT8 weights are already packed")
        validate_topology(self._config, self.moe)
        quant = self.get_fused_moe_quant_config(layer)
        prepare = make_prepare(self.moe, quant, layer._expert_routing_tables(), self._config)
        names = ("w13_weight", "w2_weight")
        packed = [_pack(getattr(layer, name), getattr(layer, name + "_scale"), self._ops.pack)
                  for name in names]
        for name, tensor in zip(names, packed):
            replace_parameter(layer, name, tensor)
        experts = self.experts_cls(
            self.moe, quant, (layer.w13_weight, layer.w2_weight), self._ops,
            prepare.max_num_tokens_per_rank(), prepare.num_dispatchers(),
        )
        self.moe_quant_config = quant
        self.moe_kernel = FusedMoEKernel(prepare, experts)
        _resolve_deferred_reduction(self._config, self.moe, self.moe_kernel)
