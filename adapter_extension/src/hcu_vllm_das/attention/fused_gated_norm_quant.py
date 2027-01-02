# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Fused GDN per-head gated RMSNorm + dynamic FP8/INT8 quantization.

Fuses ``RMSNormGated(norm_before_gate=True, activation='silu')`` with per-token
dynamic FP8/INT8 quantization in a single register-resident 2D Triton kernel
(1.38x-1.85x faster than LightOp ``HcuRMSNormGated + scaled_fp8_quant`` in HIP
Graph replay on gfx938) and passes a Core ``QuantizedActivation`` directly into
``QwenGatedDeltaNetAttention.out_proj``.
"""

from __future__ import annotations

from functools import lru_cache, wraps
import logging

import torch
import triton
import triton.language as tl
from vllm import envs
from vllm.utils.torch_utils import direct_register_custom_op

from ..adapter_api import adapter_module
from ..environment import optional_custom_ops_allowed

logger = logging.getLogger("vllm.hcu_vllm_das.attention.fused_gated_norm_quant")

_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256})
_SUPPORTED_HEAD_COUNTS = frozenset({4, 8, 16, 32})
_MAX_TOTAL_WIDTH = 8192
_FP8_MIN_SCALE = 1.0 / (448.0 * 512.0)
_INT8_MIN_SCALE = 1e-10
_OP_REGISTERED = False


def _op_disabled() -> bool:
    try:
        return bool(
            adapter_module("kill_switch").op_disabled("vllm_fused_gated_norm_quant")
        )
    except Exception:
        return False


@lru_cache(maxsize=16)
def _device_arch(device_index: int) -> str:
    if not torch.version.hip or not torch.cuda.is_available():
        return ""
    if device_index < 0 or device_index >= torch.cuda.device_count():
        return ""
    props = torch.cuda.get_device_properties(device_index)
    return str(getattr(props, "gcnArchName", "")).split(":", 1)[0].strip()


@triton.jit
def _gated_rmsnorm_dynamic_quant_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    x_stride_m,
    x_stride_h,
    z_stride_m,
    z_stride_h,
    H: tl.constexpr,
    D: tl.constexpr,
    eps,
    max_q,
    min_scale,
    IS_FP8: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    offs_h = tl.arange(0, H)[:, None]
    offs_d = tl.arange(0, D)[None, :]
    x_offs = row * x_stride_m + offs_h * x_stride_h + offs_d
    z_offs = row * z_stride_m + offs_h * z_stride_h + offs_d
    xv = tl.load(x_ptr + x_offs).to(tl.float32)
    zv = tl.load(z_ptr + z_offs).to(tl.float32)
    w = tl.load(w_ptr + offs_d).to(tl.float32)

    var = tl.sum(xv * xv, axis=1)[:, None] / D
    y = (xv * tl.rsqrt(var + eps) * w) * (zv * tl.sigmoid(zv))
    if IS_BF16:
        y_cast = y.to(tl.bfloat16).to(tl.float32)
    else:
        y_cast = y.to(tl.float16).to(tl.float32)
    amax = tl.max(tl.abs(y_cast))
    scale = tl.maximum(amax / max_q, min_scale)
    tl.store(scale_ptr + row, scale)

    # Quantize the same BF16/FP16-rounded activation used for amax so fused
    # quantization matches step-by-step gated_rmsnorm -> dynamic_quant bit-for-bit.
    q = tl.clamp(y_cast / scale, -max_q, max_q)
    out_offs = row * (H * D) + offs_h * D + offs_d
    if IS_FP8:
        tl.store(out_ptr + out_offs, q.to(tl.float8e4nv))
    else:
        tl.store(out_ptr + out_offs, tl.extra.hip.libdevice.rint(q).to(tl.int8))


def _hcu_gated_rmsnorm_dynamic_quant_impl(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    rows, num_heads, head_dim = x.shape
    width = num_heads * head_dim
    x_t = x if x.stride(-1) == 1 else x.contiguous()
    z_t = z if z.stride(-1) == 1 else z.contiguous()
    w_t = weight if weight.is_contiguous() else weight.contiguous()
    out_q = torch.empty((rows, width), dtype=out_dtype, device=x.device)
    out_s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows > 0:
        max_q = 448.0 if is_fp8 else 127.0
        min_scale = _FP8_MIN_SCALE if is_fp8 else _INT8_MIN_SCALE
        _gated_rmsnorm_dynamic_quant_kernel[(rows,)](
            x_t,
            z_t,
            w_t,
            out_q,
            out_s,
            x_t.stride(0),
            x_t.stride(1),
            z_t.stride(0),
            z_t.stride(1),
            H=num_heads,
            D=head_dim,
            eps=eps,
            max_q=max_q,
            min_scale=min_scale,
            IS_FP8=is_fp8,
            IS_BF16=(x.dtype == torch.bfloat16),
            num_warps=8,
        )
    return out_q, out_s


def _hcu_gated_rmsnorm_dynamic_quant_fake(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del z, weight, eps
    out_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    rows, num_heads, head_dim = x.shape
    out_q = torch.empty(
        (rows, num_heads * head_dim),
        dtype=out_dtype,
        device=x.device,
        memory_format=torch.contiguous_format,
    )
    out_s = torch.empty(
        (rows, 1),
        dtype=torch.float32,
        device=x.device,
        memory_format=torch.contiguous_format,
    )
    return out_q, out_s


def _ensure_op_registered() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    if hasattr(torch.ops.vllm, "hcu_gated_rmsnorm_dynamic_quant"):
        _OP_REGISTERED = True
        return
    direct_register_custom_op(
        op_name="hcu_gated_rmsnorm_dynamic_quant",
        op_func=_hcu_gated_rmsnorm_dynamic_quant_impl,
        mutates_args=[],
        fake_impl=_hcu_gated_rmsnorm_dynamic_quant_fake,
    )
    _OP_REGISTERED = True


def _gated_norm_opted_out(norm: object) -> bool:
    """Return True when the gated RMSNorm op is opted out or dispatched to native."""
    norm_name = getattr(norm, "name", None) or "rms_norm_gated"
    try:
        from vllm.model_executor.custom_op import get_cached_compilation_config

        custom_ops = get_cached_compilation_config().custom_ops
        if f"-{norm_name}" in custom_ops:
            return True
    except Exception:
        pass
    selected = getattr(norm, "_forward_method", None)
    native = getattr(norm, "forward_native", None)
    if (
        selected is not None
        and native is not None
        and getattr(selected, "__func__", selected)
        is getattr(native, "__func__", native)
    ):
        return True
    return False


def _is_eligible(
    norm: object,
    x: torch.Tensor,
    z: torch.Tensor | None,
    quant_key: object,
) -> bool:
    if (
        z is None
        or not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
        or _op_disabled()
        or _gated_norm_opted_out(norm)
    ):
        return False
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kInt8DynamicTokenSym,
    )

    if quant_key not in (kFp8DynamicTokenSym, kInt8DynamicTokenSym):
        return False
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(z, torch.Tensor)
        and x.is_cuda
        and z.device == x.device
        and x.ndim == 3
        and z.ndim == 3
        and x.shape == z.shape
        and x.dtype in (torch.bfloat16, torch.float16)
        and z.dtype == x.dtype
    ):
        return False
    num_heads, head_dim = x.shape[1], x.shape[2]
    if (
        not isinstance(num_heads, int)
        or not isinstance(head_dim, int)
        or num_heads not in _SUPPORTED_HEAD_COUNTS
        or head_dim not in _SUPPORTED_HEAD_DIMS
        or num_heads * head_dim > _MAX_TOTAL_WIDTH
    ):
        return False
    weight = getattr(norm, "weight", None)
    if not (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 1
        and weight.shape[0] == head_dim
        and weight.dtype == x.dtype
        and weight.device == x.device
        and getattr(norm, "bias", None) is None
        and getattr(norm, "norm_before_gate", False) is True
        and getattr(norm, "activation", None) == "silu"
        and getattr(norm, "group_size", None) in (None, head_dim)
    ):
        return False
    arch = _device_arch(x.device.index if x.device.index is not None else 0)
    if quant_key == kFp8DynamicTokenSym and arch != "gfx938":
        return False
    if quant_key == kInt8DynamicTokenSym and arch not in ("gfx936", "gfx938"):
        return False
    return True


def install() -> bool:
    """Install fused GDN gated RMSNorm + quant on QwenGatedDeltaNetAttention."""
    _ensure_op_registered()
    if torch.cuda.is_available():
        _device_arch(torch.cuda.current_device())
    try:
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kInt8DynamicTokenSym,
        )
    except Exception:
        return False

    original = getattr(QwenGatedDeltaNetAttention, "_output_projection", None)
    if not callable(original):
        return False
    if getattr(original, "_hcu_fused_gated_norm_quant", False):
        return True

    @wraps(original)
    def output_projection_with_fused_norm_quant(self, core_attn_out, z):
        key = get_input_quant_key(self.out_proj)
        if (
            getattr(self.out_proj, "input_scale_ub", None) is None
            and _is_eligible(self.norm, core_attn_out, z, key)
        ):
            is_fp8 = key == kFp8DynamicTokenSym
            data, scale = torch.ops.vllm.hcu_gated_rmsnorm_dynamic_quant(
                core_attn_out,
                z,
                self.norm.weight,
                float(self.norm.eps),
                is_fp8,
            )
            qa = QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=core_attn_out.dtype,
                orig_shape=data.shape,
                quant_key=key,
            )
            output, _ = self.out_proj(qa)
            return output
        return original(self, core_attn_out, z)

    output_projection_with_fused_norm_quant._hcu_fused_gated_norm_quant = True
    output_projection_with_fused_norm_quant._hcu_original = original
    QwenGatedDeltaNetAttention._output_projection = output_projection_with_fused_norm_quant
    return True


__all__ = ["install", "_is_eligible", "_ensure_op_registered"]
