# SPDX-License-Identifier: Apache-2.0
"""Small-row FP8 activation quantization with native BF16 call boundaries."""
import os
from types import MethodType

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from vllm.utils.torch_utils import direct_register_custom_op

_native_quantizer = None
_native_activation = None


@triton.jit
def _small_quant(X, Q, S, K: tl.constexpr, B: tl.constexpr, SILU: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    stride: tl.constexpr = 2 * K if SILU else K
    x = tl.load(X + row * stride + col, col < K, other=0).to(tl.float32)
    if SILU:
        up = tl.load(X + row * stride + K + col, col < K, other=0).to(tl.float32)
        x = (tl.div_rn(x, 1.0 + libdevice.exp(-x)) * up).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    scale = tl.maximum(tl.div_rn(maximum, 448.0), 4.359654017857143e-06)
    q = tl.minimum(tl.maximum(x * tl.div_rn(1.0, scale), -448.0), 448.0)
    tl.store(Q + row * K + col, q, col < K)
    tl.store(S + row, scale)


def small_quant(x: torch.Tensor, silu: bool) -> tuple[torch.Tensor, torch.Tensor]:
    m, width = x.shape
    k = width // 2 if silu else width
    if (1 <= m <= 4 and k in (512, 2048) and (not silu or k == 512)
        and x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16):
        q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
        s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        _small_quant[(m,)](x, q, s, k, triton.next_power_of_2(k), silu, num_warps=4)
        return q, s
    assert _native_quantizer is not None
    if silu:
        assert _native_activation is not None
        x = _native_activation(x)
    return _native_quantizer(x, None, None)


def _fake(x: torch.Tensor, silu: bool):
    k = x.shape[1] // 2 if silu else x.shape[1]
    return (x.new_empty((x.shape[0], k), dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], 1), dtype=torch.float32))


direct_register_custom_op('hcu_qwen4_fp8_small_quant', small_quant, fake_impl=_fake)


class SmallQuantFP8(torch.nn.Module):
    def __init__(self, native):
        super().__init__()
        global _native_quantizer
        self.native = native
        if _native_quantizer is None:
            _native_quantizer = native

    def forward(self, x, scale=None, scale_ub=None):
        if scale is not None or scale_ub is not None:
            return self.native(x, scale, scale_ub)
        return torch.ops.vllm.hcu_qwen4_fp8_small_quant(x, False)


def enable_qwen4_fp8_shared_quant(module):
    if os.getenv('HCU_QWEN4_FP8_SHARED_ACT_QUANT', '0') != '1':
        return
    from vllm.config import get_current_vllm_config_or_none
    from .low_latency_fp8 import Qwen4DecodeFp8Kernel
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    context = get_current_vllm_config_or_none()
    if not isinstance(getattr(context, 'quant_config', None), CompressedTensorsConfig):
        return
    if 'Qwen4ExpForConditionalGeneration' not in (getattr(context.model_config.hf_config, 'architectures', None) or []):
        return
    if any(getattr(context.parallel_config, name) != 1 for name in ('tensor_parallel_size', 'pipeline_parallel_size', 'data_parallel_size')) or context.parallel_config.enable_expert_parallel:
        return
    global _native_quantizer, _native_activation
    from . import low_latency_fp8_pointwise  # noqa: F401 -- Register the opaque shared gate op.

    def compatible(layer):
        down = layer.down_proj
        kernel = getattr(getattr(down, 'scheme', None), 'fp8_linear', None)
        return (type(kernel) is Qwen4DecodeFp8Kernel and down.weight.shape == (512, 2048)
                and getattr(down, 'bias', None) is None
                and down.weight.dtype == torch.float8_e4m3fn
                and down.weight_scale.shape == (2048, 1))

    def forward(layer, x):
        if not compatible(layer):
            return layer._hcu_fp8_original_forward(x)
        gate_up, _ = layer.gate_up_proj(x)
        q, scale = torch.ops.vllm.hcu_qwen4_fp8_small_quant(gate_up, True)
        down = layer.down_proj
        out = down.scheme.fp8_linear.apply_scaled_mm(
            A=q, B=down.weight, out_dtype=gate_up.dtype, As=scale,
            Bs=down.weight_scale, bias=None,
            output_shape=[*gate_up.shape[:-1], down.weight.shape[1]])
        if layer.expert_gate is not None:
            gate = layer.expert_gate(x)[0]
            if os.getenv('HCU_QWEN4_FP8_SHARED_GATE', '0') == '1':
                out = torch.ops.vllm.hcu_qwen4_fp8_shared_gate(out, gate)
            else:
                out = torch.sigmoid(gate) * out
        return out

    count = 0
    for layer in module.modules():
        if (type(layer).__name__ == 'Qwen2MoeMLP'
            and type(getattr(layer, 'act_fn', None)).__name__ == 'SiluAndMul'
            and hasattr(layer, 'down_proj') and hasattr(layer, 'gate_up_proj')
            and type(getattr(getattr(layer.down_proj, 'scheme', None), 'fp8_linear', None)) is Qwen4DecodeFp8Kernel
            and not hasattr(layer, '_hcu_fp8_original_forward')):
            if _native_activation is None:
                _native_activation = layer.act_fn
            if _native_quantizer is None:
                quantizer = layer.down_proj.scheme.fp8_linear.quant_fp8
                _native_quantizer = getattr(quantizer, 'native', quantizer)
            layer._hcu_fp8_original_forward = layer.forward
            layer.forward = MethodType(forward, layer)
            count += 1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled Qwen4 FP8 shared activation/quantization fusion on %d MLPs', count)
