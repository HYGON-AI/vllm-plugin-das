# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""LightOp fast path for Qwen3.5 GDN gated RMSNorm via vLLM's OOT hook."""

from __future__ import annotations

import logging

import torch

from vllm import envs
from vllm.model_executor.custom_op import get_cached_compilation_config
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.utils.torch_utils import direct_register_custom_op

from .environment import rms_norm_gated_enabled

logger = logging.getLogger("vllm.hcu_vllm_das.rms_norm_gated")

# Verified Qwen3.5/Qwen3.6 decode and chunked-prefill geometries. Unmeasured
# shapes retain vLLM's canonical Triton path.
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
) -> bool:
    return (
        x.ndim >= 2
        and weight.ndim == 1
        and x.shape[-1] in _VERIFIED_QWEN_WIDTHS
        and x.numel() // x.shape[-1] in _VERIFIED_QWEN_ROWS
        and z.shape == x.shape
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
    if x.ndim < 2 or x.shape[-1] not in _VERIFIED_QWEN_WIDTHS:
        return False
    if z is None or z.shape != x.shape:
        return False
    weight = layer.weight
    if not x.is_cuda or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        return False
    if (
        x.dtype is not torch.bfloat16
        or z.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
    ):
        return False
    if not weight.is_contiguous():
        return False
    if x.device != z.device or x.device != weight.device:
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

    @classmethod
    def enabled(cls) -> bool:
        # Evaluate Core first so conflicting directives retain its error, and
        # an explicit negative directive always wins over the Plugin default.
        core_enabled = super().enabled()
        custom_ops = get_cached_compilation_config().custom_ops
        return core_enabled or (
            rms_norm_gated_enabled() and f"-{cls.name}" not in custom_ops
        )

    def forward_hip(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if _is_qwen_gated_rmsnorm_eligible(self, x, z):
            assert z is not None
            return torch.ops.vllm.hcu_lightop_qwen_rmsnorm_gated(
                x,
                z,
                self.weight,
                self.eps,
            )
        return super().forward_cuda(x, z)


HcuRMSNormGated.name = RMSNormGated.name


__all__ = [
    "HcuRMSNormGated",
    "_hcu_lightop_qwen_rmsnorm_gated_impl",
    "_is_qwen_gated_rmsnorm_eligible",
    "_lightop_layer_norm_fwd_1pass_opt",
]
