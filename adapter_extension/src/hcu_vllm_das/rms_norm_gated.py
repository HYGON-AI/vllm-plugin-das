# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""LightOp fast path for Qwen3.5 GDN gated RMSNorm via vLLM's OOT hook."""

from __future__ import annotations

import logging

import torch

from vllm import envs
from vllm.model_executor.custom_op import get_cached_compilation_config
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .environment import rms_norm_gated_enabled

logger = logging.getLogger("vllm.hcu_vllm_das.rms_norm_gated")

# Verified Qwen3.5/Qwen3.6 decode and chunked-prefill geometries. Unmeasured
# shapes retain vLLM's configured dispatch.
_VERIFIED_QWEN_ROWS = frozenset(
    {
        1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 144, 192,
        256, 384, 512, 768, 1024,
    }
)
_VERIFIED_QWEN_WIDTHS = frozenset({128, 256})


def _lightop_layer_norm_fwd_1pass_opt():
    """Resolve and validate the gated ABI on its first eligible use."""
    from .extension import get_lightop_gated_norm

    provider = get_lightop_gated_norm()
    return provider.layer_norm_fwd_1pass_opt


def _rows_per_block(rows: int, compute_units: int) -> int:
    value = max(1, (rows + 2 * compute_units - 1) // (2 * compute_units))
    return min(1 << (value - 1).bit_length(), 4)


def _vllm_qwen_rmsnorm_gated_fallback(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        rmsnorm_fn,
    )

    return rmsnorm_fn(
        x,
        weight,
        None,
        z=z,
        eps=eps,
        group_size=None,
        norm_before_gate=True,
        activation="silu",
    ).contiguous()


def _is_lightop_runtime_tensor_eligible(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    check_rows: bool = True,
) -> bool:
    return (
        x.ndim >= 2
        and weight.ndim == 1
        and x.shape[-1] in _VERIFIED_QWEN_WIDTHS
        and z.ndim == x.ndim
        and z.shape[-1] == x.shape[-1]
        and (not check_rows or (
            z.shape == x.shape and x.numel() // x.shape[-1] in _VERIFIED_QWEN_ROWS
        ))
        and weight.shape[0] == x.shape[-1]
        and x.dtype is torch.bfloat16
        and z.dtype is x.dtype
        and weight.dtype is x.dtype
        and x.is_cuda
        and z.device == x.device
        and weight.device == x.device
        and weight.is_contiguous()
    )


def _hcu_lightop_qwen_rmsnorm_gated_impl(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if not _is_lightop_runtime_tensor_eligible(x, z, weight):
        return _vllm_qwen_rmsnorm_gated_fallback(x, z, weight, eps)

    layer_norm_fwd_1pass_opt = _lightop_layer_norm_fwd_1pass_opt()
    if layer_norm_fwd_1pass_opt is None:
        return _vllm_qwen_rmsnorm_gated_fallback(x, z, weight, eps)

    output_shape = x.shape
    width = x.shape[-1]
    # Core passes [tokens, value_heads, head_dim], including split gate views.
    # The native ABI normalizes rows; materialize layouts it cannot represent.
    x = x.reshape(-1, width).contiguous()
    z = z.reshape(-1, width).contiguous()
    rows = x.shape[0]
    output = torch.empty_like(x)
    rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
    compute_units = torch.cuda.get_device_properties(x.device).multi_processor_count
    with torch.cuda.device(x.device):
        layer_norm_fwd_1pass_opt(
            x,
            output,
            weight,
            None,
            z,
            None,
            rstd,
            x.stride(0),
            output.stride(0),
            z.stride(0),
            rows,
            width,
            eps,
            width,
            _rows_per_block(rows, compute_units),
            False,
            True,
            True,
            True,
            "silu",
        )
    return output.reshape(output_shape)


def _hcu_lightop_qwen_rmsnorm_gated_fake(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del z, weight, eps
    # The native ABI materializes contiguous rows, including for transposed x.
    # Match that layout instead of preserving x's strides in compiled graphs.
    return torch.empty_like(x, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="hcu_lightop_qwen_rmsnorm_gated",
    op_func=_hcu_lightop_qwen_rmsnorm_gated_impl,
    mutates_args=[],
    fake_impl=_hcu_lightop_qwen_rmsnorm_gated_fake,
)


def _is_qwen_gated_rmsnorm_eligible(
    layer: RMSNormGated,
    x: torch.Tensor,
    z: torch.Tensor | None,
) -> bool:
    if not rms_norm_gated_enabled() or envs.VLLM_BATCH_INVARIANT:
        return False
    if z is None or not _is_lightop_runtime_tensor_eligible(
        x, z, layer.weight, check_rows=not torch.compiler.is_compiling()
    ):
        return False
    effective_group_size = (
        x.shape[-1] if layer.group_size is None else layer.group_size
    )
    return bool(
        getattr(layer, "bias", None) is None
        and effective_group_size == x.shape[-1]
        and layer.norm_before_gate is True
        and layer.activation == "silu"
    )


@RMSNormGated.register_oot
class HcuRMSNormGated(RMSNormGated):
    """Route verified Qwen3.5 gated RMSNorm calls to LightOp, else Core."""

    def dispatch_forward(self, compile_native: bool):
        core_forward = super().dispatch_forward(compile_native=compile_native)
        custom_ops = get_cached_compilation_config().custom_ops
        if (not current_platform.is_rocm() or not rms_norm_gated_enabled()
                or f"-{self.name}" in custom_ops):
            return core_forward
        self._core_forward = core_forward
        self._core_uses_fla = core_forward == self.forward_hip
        return self._forward_with_lightop

    def _forward_with_lightop(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if torch.compiler.is_compiling() and not self._core_uses_fla:
            return self._core_forward(x, z)
        if _is_qwen_gated_rmsnorm_eligible(self, x, z):
            assert z is not None
            return torch.ops.vllm.hcu_lightop_qwen_rmsnorm_gated(
                x,
                z,
                self.weight,
                self.eps,
            )
        return self._core_forward(x, z)


HcuRMSNormGated.name = RMSNormGated.name


__all__ = [
    "HcuRMSNormGated",
    "_hcu_lightop_qwen_rmsnorm_gated_impl",
    "_is_qwen_gated_rmsnorm_eligible",
    "_lightop_layer_norm_fwd_1pass_opt",
]
