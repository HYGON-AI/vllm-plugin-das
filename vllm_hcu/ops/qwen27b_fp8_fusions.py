"""Prefill fusions for the dense Qwen 27B channelwise FP8 experiment."""

import os

import torch
import triton
import triton.language as tl

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.pytorch import (
    ChannelWiseTorchFP8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.utils.torch_utils import direct_register_custom_op

_PREFILL_ROWS = 4096
_BATCH_SWEEP = os.environ.get("VLLM_HCU_QWEN27B_BATCH_SWEEP") == "1"


def _decode_rows(rows, tuned_rows):
    return 1 <= rows <= 256 if _BATCH_SWEEP else rows in tuned_rows
_DECODE_RMS = os.environ.get("VLLM_HCU_QWEN27B_DECODE_RMS") == "1"
_DECODE_RMS_WIDE = os.environ.get("VLLM_HCU_QWEN27B_DECODE_RMS_WIDE") == "1"
_DECODE_SWIGLU = os.environ.get("VLLM_HCU_QWEN27B_DECODE_SWIGLU") == "1"
_PREFILL_SWIGLU_TILED = os.environ.get("VLLM_HCU_QWEN27B_PREFILL_SWIGLU_TILED") == "1"


@triton.jit
def qwen27b_rms_quant(
    X, R, W, Q, S, SIZE: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
    KEEP_NORM: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < SIZE
    offset = row * SIZE + col
    x = tl.load(X + offset, mask, 0).to(tl.float32)
    residual = tl.load(R + offset, mask, 0).to(tl.float32)
    weight = tl.load(W + col, mask, 0).to(tl.float32)
    summed = x + residual
    variance = tl.sum(summed * summed, axis=0) / SIZE
    norm = ((summed * tl.rsqrt(variance + EPS)) * (weight + 1.0)).to(tl.bfloat16)
    rounded = norm.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(rounded), axis=0) / 448.0, 1.0 / (448.0 * 512.0))
    fp8 = tl.minimum(tl.maximum(rounded / scale, -448.0), 448.0)
    tl.store(R + offset, summed.to(tl.bfloat16), mask)
    if KEEP_NORM:
        tl.store(X + offset, norm, mask)
    tl.store(Q + offset, fp8, mask)
    tl.store(S + row, scale)


def _rms_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
    eps: float, keep_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )


def _rms_impl(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
    eps: float, keep_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        (x.shape[0] >= _PREFILL_ROWS or _DECODE_RMS and _decode_rows(x.shape[0], (8, 16, 32)))
        and x.dtype == residual.dtype == torch.bfloat16
        and x.shape[-1] == 5120 and x.is_contiguous() and residual.is_contiguous()
        and weight.is_contiguous()
    ):
        quantized, scale = _rms_fake(x, residual, weight, eps, keep_norm)
        qwen27b_rms_quant[(x.shape[0],)](
            x, residual, weight, quantized, scale, x.shape[-1], 8192, eps,
            keep_norm, num_warps=16 if _DECODE_RMS_WIDE and x.shape[0] == 32 else 4,
            enable_fp_fusion=False,
        )
        return quantized, scale

    from lightop.norm import gemma_fused_add_rmsnorm

    gemma_fused_add_rmsnorm(x, residual, weight, eps)
    return ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)


@triton.jit
def _prefill_swiglu_values(X, row, col):
    gate = tl.load(X + row * 34816 + col).to(tl.float32)
    up = tl.load(X + row * 34816 + 17408 + col).to(tl.float32)
    silu = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    return (silu * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def qwen27b_prefill_swiglu_fp8(X, Q, S):
    row = tl.program_id(0)
    body = tl.arange(0, 16384)
    tail = 16384 + tl.arange(0, 1024)
    values = _prefill_swiglu_values(X, row, body)
    tail_values = _prefill_swiglu_values(X, row, tail)
    amax = tl.maximum(tl.max(tl.abs(values)), tl.max(tl.abs(tail_values)))
    scale = tl.maximum(amax * (1.0 / 448.0), 1.0 / (448.0 * 512.0))
    reciprocal = 1.0 / scale
    values = tl.minimum(tl.maximum(values * reciprocal, -448.0), 448.0)
    tail_values = tl.minimum(tl.maximum(tail_values * reciprocal, -448.0), 448.0)
    tl.store(Q + row * 17408 + body, values)
    tl.store(Q + row * 17408 + tail, tail_values)
    tl.store(S + row, scale)


def _swiglu_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((x.shape[0], x.shape[1] // 2), dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )


def _swiglu_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _PREFILL_SWIGLU_TILED
        and x.ndim == 2 and x.shape[0] >= 4096 and x.shape[1] == 34816
        and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    ):
        quantized, scale = _swiglu_fake(x)
        qwen27b_prefill_swiglu_fp8[(x.shape[0],)](
            x, quantized, scale, num_warps=4, enable_fp_fusion=False,
        )
        return quantized, scale

    if (
        (x.shape[0] >= _PREFILL_ROWS or _DECODE_SWIGLU and _decode_rows(x.shape[0], (32,)))
        and x.dtype == torch.bfloat16 and x.is_contiguous()
    ):
        from lightop import fuse_silu_mul_fp8_quant

        return fuse_silu_mul_fp8_quant(x)

    activation = torch.ops.vllm.silu_and_mul_opt_lightop(x)
    return ops.scaled_fp8_quant(activation, use_per_token_if_dynamic=True)


direct_register_custom_op(
    "qwen27b_rms_fp8", _rms_impl, mutates_args=["x", "residual"], fake_impl=_rms_fake,
)
direct_register_custom_op(
    "qwen27b_swiglu_fp8", _swiglu_impl, fake_impl=_swiglu_fake,
)


def supports_prequantized(projection):
    # Direct GEMM dispatch must not bypass wrappers such as LoRA.
    if not isinstance(projection, LinearBase):
        return False
    kernel = getattr(getattr(projection, "scheme", None), "fp8_linear", None)
    return (
        projection.tp_size == 1
        and projection.bias is None
        and isinstance(kernel, ChannelWiseTorchFP8ScaledMMLinearKernel)
        and getattr(kernel, "_hcu_fp8_patch_applied", False)
        and kernel.fp8_dtype == torch.float8_e4m3fn
        and kernel.config.activation_quant_key == kFp8DynamicTokenSym
        and kernel.config.weight_quant_key == kFp8StaticChannelSym
    )


def rms_fp8(norm, x, residual, keep_norm):
    return torch.ops.vllm.qwen27b_rms_fp8(
        x, residual, norm.weight, norm.variance_epsilon, keep_norm,
    )


def project(projection, activation, dtype):
    quantized, scale = activation
    kernel = projection.scheme.fp8_linear
    return kernel.apply_scaled_mm(
        A=quantized, B=projection.weight, As=scale, Bs=projection.weight_scale,
        bias=None, out_dtype=kernel.config.out_dtype or dtype,
        output_shape=[quantized.shape[0], projection.weight.shape[1]],
    )


def mlp_forward(mlp, x, gate_up):
    if gate_up is None:
        gate_up, _ = mlp.gate_up_proj(x)

    if supports_prequantized(mlp.down_proj):
        activation = torch.ops.vllm.qwen27b_swiglu_fp8(gate_up)
        return project(mlp.down_proj, activation, gate_up.dtype)

    return mlp.down_proj(mlp.act_fn(gate_up))[0]
