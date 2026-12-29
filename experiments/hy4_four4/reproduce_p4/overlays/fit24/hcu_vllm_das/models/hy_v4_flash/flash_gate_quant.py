# SPDX-License-Identifier: Apache-2.0
"""Adapted from HY4 Channel best_tpm for Flash normal and SWA widths. Elementwise attention gating followed by native token INT8 scaling.

Live PCP4 C34 widths are SWA 4096 and DSA 8192. The original admission only
accepted 8192/16384, so SWA never entered this kernel.
"""

import torch
from triton.language.extra import libdevice
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.triton_utils import tl, triton

# Live C34 rank-local o_proj inputs: SWA xnumel/rows=4096, DSA=8192.
# Keep 16384 for the unsharded SWA width used by older recipes.
GATE_QUANT_WIDTHS = (4096, 8192, 16384)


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
    if (attention.ndim != 2 or attention.shape[1] not in GATE_QUANT_WIDTHS or not attention.numel()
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


_REJECT_LOGGED = False
_SKIP_LOGGED = False
_BIND_LOGGED = False


def _reject(reason):
    global _REJECT_LOGGED
    if not _REJECT_LOGGED:
        print("HY4_GATE_QUANT reject=%s" % reason, flush=True)
        _REJECT_LOGGED = True
    return None


def gated_projection(layer, attention, gate):
    """Match Core033 TritonInt8ScaledMMLinearKernel for unsharded O only."""
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )
    scheme = getattr(layer, "scheme", None)
    kernel = getattr(scheme, "kernel", None)
    if attention.shape[0] < 1024:
        return _reject("rows")
    if layer.tp_size != 1:
        return _reject("tp_size=%s" % layer.tp_size)
    if layer.bias is not None:
        return _reject("bias")
    if not getattr(layer, "input_is_parallel", False):
        return _reject("input_is_parallel")
    if type(kernel) is not TritonInt8ScaledMMLinearKernel:
        # Layer 0 o_proj is intentionally unquantized BF16. Skip quietly so
        # later INT8 layers can still bind; do not treat this as a hard reject.
        weight = getattr(layer, "weight", None)
        if (
            kernel is None
            and type(getattr(layer, "quant_method", None)).__name__ == "UnquantizedLinearMethod"
            and getattr(weight, "dtype", None) == torch.bfloat16
        ):
            global _SKIP_LOGGED
            if not _SKIP_LOGGED:
                print(
                    "HY4_GATE_QUANT skip_unquantized weight=%s/%s"
                    % (weight.dtype, tuple(weight.shape)),
                    flush=True,
                )
                _SKIP_LOGGED = True
            return None
        return _reject(
            "kernel=%s scheme=%s quant=%s weight=%s/%s scale=%s"
            % (
                type(kernel).__name__,
                type(scheme).__name__,
                type(getattr(layer, "quant_method", None)).__name__,
                getattr(weight, "dtype", None),
                tuple(getattr(weight, "shape", ())),
                type(getattr(layer, "weight_scale", None)).__name__,
            )
        )
    # Direct int8_scaled_mm_func does not call kernel.apply_weights, so an
    # HCU LightOp apply_weights rebind must not block the fused producer.
    if kernel.config.is_static_input_scheme or not kernel.config.input_symmetric:
        return _reject("quant_scheme")
    if not kernel.config.is_channelwise:
        return _reject("channelwise")
    w, ws, ins, inz, azp = kernel._get_layer_params(layer)
    if ins is not None or inz is not None or azp is not None:
        return _reject("azp")
    if w.dtype != torch.int8 or w.shape[0] != attention.shape[1]:
        return _reject("weight dtype=%s shape=%s attn=%s" % (w.dtype, tuple(w.shape), tuple(attention.shape)))
    if ws.dtype != torch.float32 or ws.numel() != w.shape[1]:
        return _reject("weight_scale")
    quant = quantize_gated_output(attention, gate)
    if quant is None:
        return _reject(
            "quant attn=%s gate=%s contig=%s/%s"
            % (
                tuple(attention.shape),
                tuple(gate.shape),
                attention.is_contiguous(),
                gate.is_contiguous(),
            )
        )
    out = torch.ops.vllm.int8_scaled_mm_func(
        quant.data, w, quant.scale, ws, attention.dtype, None)
    global _BIND_LOGGED
    if not _BIND_LOGGED:
        print(
            "HY4_GATE_QUANT bind rows=%s width=%s w=%s/%s"
            % (attention.shape[0], attention.shape[1], w.dtype, tuple(w.shape)),
            flush=True,
        )
        _BIND_LOGGED = True
    return out
