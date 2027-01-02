# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Fused attention output sigmoid gating + dynamic FP8/INT8 quantization.

Accelerates Qwen3Next/Qwen3.5/Qwen3.6 gated attention output projection
(``attn_output * sigmoid(gate)`` + dynamic per-token FP8/INT8 quantization)
in a single Triton pass (1.74x-2.21x faster in HIP Graph replay on gfx938)
and feeds ``self.o_proj`` via Core's official ``QuantizedActivation`` contract.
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

logger = logging.getLogger("vllm.hcu_vllm_das.attention.fused_gate_quant")

_MAX_FUSED_WIDTH = 8192
_FP8_MIN_SCALE = 1.0 / (448.0 * 512.0)
_INT8_MIN_SCALE = 1e-10
_OP_REGISTERED = False


def _op_disabled() -> bool:
    try:
        return bool(adapter_module("kill_switch").op_disabled("vllm_fused_gate_quant"))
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
def _sigmoid_mul_dynamic_quant_kernel(
    y_ptr,
    g_ptr,
    out_ptr,
    scale_ptr,
    y_stride_m,
    g_stride_m,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    max_q,
    min_scale,
    IS_FP8: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    yv = tl.load(y_ptr + row * y_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + row * g_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    out = yv * tl.sigmoid(gv)
    if IS_BF16:
        out_cast = out.to(tl.bfloat16).to(tl.float32)
    else:
        out_cast = out.to(tl.float16).to(tl.float32)
    amax = tl.max(tl.where(mask, tl.abs(out_cast), 0.0), axis=0)
    scale = tl.maximum(amax / max_q, min_scale)
    tl.store(scale_ptr + row, scale)
    # Quantize the same BF16/FP16-rounded activation used for amax so fused
    # quantization matches step-by-step gate -> dynamic_quant bit-for-bit.
    q = tl.clamp(out_cast / scale, -max_q, max_q)
    if IS_FP8:
        tl.store(out_ptr + row * W + offs, q.to(tl.float8e4nv), mask=mask)
    else:
        tl.store(
            out_ptr + row * W + offs,
            tl.extra.hip.libdevice.rint(q).to(tl.int8),
            mask=mask,
        )


def _hcu_sigmoid_mul_dynamic_quant_impl(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    width = attn_output.shape[-1]
    y2d = attn_output.reshape(-1, width)
    g2d = gate.reshape(-1, width)
    if y2d.stride(-1) != 1:
        y2d = y2d.contiguous()
    if g2d.stride(-1) != 1:
        g2d = g2d.contiguous()
    rows = y2d.shape[0]
    out_q = torch.empty((rows, width), dtype=out_dtype, device=attn_output.device)
    out_s = torch.empty((rows, 1), dtype=torch.float32, device=attn_output.device)
    if rows > 0:
        block_w = triton.next_power_of_2(width)
        max_q = 448.0 if is_fp8 else 127.0
        min_scale = _FP8_MIN_SCALE if is_fp8 else _INT8_MIN_SCALE
        _sigmoid_mul_dynamic_quant_kernel[(rows,)](
            y2d,
            g2d,
            out_q,
            out_s,
            y2d.stride(0),
            g2d.stride(0),
            W=width,
            BLOCK_W=block_w,
            max_q=max_q,
            min_scale=min_scale,
            IS_FP8=is_fp8,
            IS_BF16=(attn_output.dtype == torch.bfloat16),
            num_warps=8,
        )
    return out_q.view(attn_output.shape), out_s.view(*attn_output.shape[:-1], 1)


def _hcu_sigmoid_mul_dynamic_quant_fake(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del gate
    out_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    out_q = torch.empty(
        attn_output.shape,
        dtype=out_dtype,
        device=attn_output.device,
        memory_format=torch.contiguous_format,
    )
    out_s = torch.empty(
        (*attn_output.shape[:-1], 1),
        dtype=torch.float32,
        device=attn_output.device,
        memory_format=torch.contiguous_format,
    )
    return out_q, out_s


def _ensure_op_registered() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    if hasattr(torch.ops.vllm, "hcu_sigmoid_mul_dynamic_quant"):
        _OP_REGISTERED = True
        return
    direct_register_custom_op(
        op_name="hcu_sigmoid_mul_dynamic_quant",
        op_func=_hcu_sigmoid_mul_dynamic_quant_impl,
        mutates_args=[],
        fake_impl=_hcu_sigmoid_mul_dynamic_quant_fake,
    )
    _OP_REGISTERED = True


def _is_eligible(
    attn_output: torch.Tensor,
    gate: torch.Tensor | None,
    quant_key: object,
) -> bool:
    if (
        gate is None
        or not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
        or _op_disabled()
    ):
        return False
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kInt8DynamicTokenSym,
    )

    if quant_key not in (kFp8DynamicTokenSym, kInt8DynamicTokenSym):
        return False
    if not (
        isinstance(attn_output, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and attn_output.is_cuda
        and gate.device == attn_output.device
        and attn_output.dtype in (torch.bfloat16, torch.float16)
        and gate.dtype == attn_output.dtype
        and attn_output.ndim == 2
        and gate.shape == attn_output.shape
    ):
        return False
    width = attn_output.shape[-1]
    if not isinstance(width, int) or width <= 0 or width > _MAX_FUSED_WIDTH:
        return False
    arch = _device_arch(attn_output.device.index if attn_output.device.index is not None else 0)
    if quant_key == kFp8DynamicTokenSym and arch != "gfx938":
        return False
    if quant_key == kInt8DynamicTokenSym and arch not in ("gfx936", "gfx938"):
        return False
    return True


def install() -> bool:
    """Install fused attention output gating + dynamic quant on Qwen3NextAttention."""
    _ensure_op_registered()
    if torch.cuda.is_available():
        _device_arch(torch.cuda.current_device())
    try:
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kInt8DynamicTokenSym,
        )
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    except Exception:
        return False

    original = getattr(Qwen3NextAttention, "forward", None)
    if not callable(original):
        return False
    if getattr(original, "_hcu_fused_gate_quant", False):
        return True

    @wraps(original)
    def forward_with_fused_gate_quant(self, positions, hidden_states):
        if (
            not getattr(self, "attn_output_gate", False)
            or not optional_custom_ops_allowed()
            or envs.VLLM_BATCH_INVARIANT
            or _op_disabled()
        ):
            return original(self, positions, hidden_states)
        key = get_input_quant_key(self.o_proj)
        if (
            key not in (kFp8DynamicTokenSym, kInt8DynamicTokenSym)
            or getattr(self.o_proj, "input_scale_ub", None) is not None
        ):
            return original(self, positions, hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        attn_output = self.attn(q, k, v)
        if _is_eligible(attn_output, gate, key):
            is_fp8 = key == kFp8DynamicTokenSym
            data, scale = torch.ops.vllm.hcu_sigmoid_mul_dynamic_quant(
                attn_output, gate, is_fp8
            )
            attn_output = QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=attn_output.dtype,
                orig_shape=attn_output.shape,
                quant_key=key,
            )
        elif gate is not None:
            attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    forward_with_fused_gate_quant._hcu_fused_gate_quant = True
    forward_with_fused_gate_quant._hcu_original = original
    Qwen3NextAttention.forward = forward_with_fused_gate_quant
    return True


__all__ = ["install", "_is_eligible", "_ensure_op_registered"]
