# SPDX-License-Identifier: Apache-2.0
"""Adapted from HY4 Channel best_tpm for Flash normal and SWA widths. Elementwise attention gating followed by native token INT8 scaling."""

import torch
from triton.language.extra import libdevice
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.triton_utils import tl, triton


@triton.jit
def _gate_quant(A, G, Q, S, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    offset = row * WIDTH + tl.arange(0, WIDTH)
    attn = tl.load(A + offset).to(tl.float32)
    gate = tl.load(G + offset).to(tl.float32)
    # Preserve both BF16 rounding steps before computing the INT8 row scale.
    sigmoid = (1.0 / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    value = (attn * sigmoid).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    denom = tl.where(amax == 0.0, 1.0, amax)
    tl.store(Q + offset, libdevice.nearbyint(value * (127.0 / denom)).to(tl.int8))
    tl.store(S + row, amax / 127.0)


def quantize_gated_output(attention, gate):
    if (attention.ndim != 2 or attention.shape[1] not in (8192, 16384) or not attention.numel()
            or attention.dtype != torch.bfloat16 or not attention.is_cuda
            or gate.shape != attention.shape or gate.dtype != attention.dtype
            or gate.device != attention.device or not gate.is_contiguous()
            or not attention.is_contiguous()):
        return None
    rows, width = attention.shape
    codes = torch.empty_like(attention, dtype=torch.int8)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=attention.device)
    _gate_quant[(rows,)](attention, gate, codes, scales, width, num_warps=4,
                         num_stages=1, enable_fp_fusion=False)
    return QuantizedActivation(codes, scales, attention.dtype, attention.shape,
                               kInt8DynamicTokenSym)


def gated_projection(layer, attention, gate):
    """Match Core033 TritonInt8ScaledMMLinearKernel for unsharded O only."""
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )
    kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
    if (attention.shape[0] < 1024 or layer.tp_size != 1 or layer.bias is not None
            or not layer.input_is_parallel or type(kernel) is not TritonInt8ScaledMMLinearKernel
            or "apply_weights" in kernel.__dict__
            or kernel.config.is_static_input_scheme or not kernel.config.input_symmetric
            or not kernel.config.is_channelwise):
        return None
    w, ws, ins, inz, azp = kernel._get_layer_params(layer)
    if (ins is not None or inz is not None or azp is not None
            or w.dtype != torch.int8 or w.shape[0] != attention.shape[1]
            or ws.dtype != torch.float32 or ws.numel() != w.shape[1]):
        return None
    quant = quantize_gated_output(attention, gate)
    if quant is None:
        return None
    return torch.ops.vllm.int8_scaled_mm_func(
        quant.data, w, quant.scale, ws, attention.dtype, None)
