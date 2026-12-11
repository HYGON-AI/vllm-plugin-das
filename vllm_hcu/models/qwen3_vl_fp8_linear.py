# SPDX-License-Identifier: Apache-2.0
"""Expose the gfx938 Torch per-tensor FP8 kernel and tile wide Qwen FFN."""

import math
import os
from functools import lru_cache

import torch
from vllm import envs
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.model_executor.kernels.linear.scaled_mm.pytorch import (
    PerTensorTorchFP8ScaledMMLinearKernel,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import PlatformEnum

_TILE_ROWS = 4096
_WEIGHT_SHAPE = (4096, 24576)
_COMPILE_FACTOR = "VLLM_HCU_QWEN3_VL_FP8_LINEAR_POLICY"


@lru_cache(maxsize=1)
def _scaled_mm_out():
    if not hasattr(torch.ops.aten._scaled_mm, "out"):
        return None
    if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::_scaled_mm.out", "CUDA"):
        return None
    return torch.ops.aten._scaled_mm.out


def _direct_tiles_enabled() -> bool:
    return (
        os.getenv("HCU_VLLM_QWEN3_VL_FP8_DIRECT_TILES") == "1"
        and _scaled_mm_out() is not None
    )


def _compile_policy() -> str:
    return "tiled-direct" if _direct_tiles_enabled() else "tiled-concatenate"


@torch.library.custom_op("vllm_hcu::qwen3_vl_wide_fp8_mm", mutates_args=())
def _wide_fp8_mm(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor,
    scale_b: torch.Tensor, bias: torch.Tensor | None, out_dtype: torch.dtype,
) -> torch.Tensor:
    def scaled_mm(tile):
        return torch._scaled_mm(
            tile, b, scale_a=scale_a, scale_b=scale_b, bias=bias, out_dtype=out_dtype,
        )

    if a.shape[0] <= _TILE_ROWS:
        return scaled_mm(a)
    tiles = a.split(_TILE_ROWS)
    if bias is not None or not _direct_tiles_enabled():
        return torch.cat([scaled_mm(tile) for tile in tiles], dim=0)

    output = a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)
    direct_mm = _scaled_mm_out()
    for tile, destination in zip(tiles, output.split(_TILE_ROWS), strict=True):
        direct_mm(
            tile, b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype, out=destination,
        )
    return output


@_wide_fp8_mm.register_fake
def _wide_fp8_mm_fake(a, b, scale_a, scale_b, bias, out_dtype):
    return a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)


class Gfx938Qwen3VLFP8Kernel(PerTensorTorchFP8ScaledMMLinearKernel):
    """Use the DTK scaled-MM kernel on BF16-output per-tensor FP8 layers."""

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_rocm() or not torch.cuda.is_available():
            return False, "requires a visible ROCm device"
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        arch = getattr(properties, "gcnArchName", "").split(":", 1)[0]
        if arch == "gfx938" or (
            arch == "gfx946" and os.getenv("HCU_VLLM_QWEN3_VL_GFX946") == "1"
        ):
            return True, None
        return False, "requires gfx938 or opted-in gfx946"

    @classmethod
    def can_implement(cls, config):
        if config.out_dtype != torch.bfloat16:
            return False, "requires BF16 output"
        return super().can_implement(config)

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        if B.shape != _WEIGHT_SHAPE:
            return super().apply_scaled_mm(
                A=A, B=B, out_dtype=out_dtype, As=As, Bs=Bs, bias=bias, output_shape=output_shape,
            )
        output = _wide_fp8_mm(A, B, As.reshape(1), Bs.reshape(1), bias, out_dtype)
        return output.narrow(0, 0, math.prod(output_shape[:-1])).view(*output_shape)


def register_qwen3_vl_fp8_kernel():
    registry = envs.environment_variables
    existing = registry.get(_COMPILE_FACTOR)
    if existing is _compile_policy:
        return
    if existing is not None:
        raise RuntimeError("Qwen3-VL FP8 compile policy already has another owner")
    _compile_policy()
    register_linear_kernel(Gfx938Qwen3VLFP8Kernel, PlatformEnum.ROCM, kernel_type="fp8")
    registry[_COMPILE_FACTOR] = _compile_policy
