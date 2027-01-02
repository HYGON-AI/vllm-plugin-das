# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared LightOp fused sigmoid+bias MoE routing for vLLM 0.36.

vLLM 0.36's ``grouped_topk`` gates its fused CUDA kernel on
``(is_cuda() or is_xpu())``, leaving HCU (ROCm platform without AITER fused
MoE) on an unfused multi-kernel PyTorch path. Similarly, non-grouped
sigmoid+bias routing (``vllm_topk_sigmoid``) benefits from
``lightop.moe_fused_gate`` for large expert counts (128..512).

This module hooks both shared entry points once under the process-wide
``VLLM_HCU_USE_CUSTOM_OPS`` master switch, validates the exact LightOp native
ABI contract, stays ``torch.compile`` and HIP-Graph safe via a registered
functional custom op, and falls back cleanly to upstream Core for every
unsupported shape, dtype, scoring function, or rollback switch.
"""

from __future__ import annotations

from functools import wraps
import math
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .environment import optional_custom_ops_allowed

_LOCK = threading.Lock()
_OPS_REGISTERED = False
_GROUPED_HOOKED = False
_TOPK_SIGMOID_HOOKED = False
_PROVIDER = None
_PROVIDER_FAILED = False

# Exact validated configurations accepted by LightOp C++ moe_fused_gate
# (DTK 26.10 lightop 0.6.0, shared_experts == 0).
_GROUP1_EXPERTS = frozenset({128, 160, 192, 256, 288, 384, 512})
_GROUP1_TOPK = frozenset({7, 8, 14, 22})
_MULTI_GROUP_SHAPES = frozenset({
    (128, 4),
    (256, 8),
    (384, 4),
    (384, 8),
    (384, 16),
})
_SUPPORTED_DTYPE_NAMES = frozenset({
    ("float32", "float32"),
    ("bfloat16", "bfloat16"),
    ("bfloat16", "float32"),
    ("float16", "float16"),
})


def _logger():
    from vllm.logger import init_logger

    return init_logger(f"vllm.{__name__}")


def _get_lightop_moe_fused_gate():
    global _PROVIDER, _PROVIDER_FAILED
    if _PROVIDER is not None:
        return _PROVIDER
    if _PROVIDER_FAILED:
        return None
    import torch

    if torch.compiler.is_compiling():
        return None
    with _LOCK:
        if _PROVIDER is not None:
            return _PROVIDER
        if _PROVIDER_FAILED:
            return None
        try:
            import lightop

            fn = getattr(lightop, "moe_fused_gate", None)
            if not callable(fn):
                _PROVIDER_FAILED = True
                return None
            _PROVIDER = fn
            return fn
        except Exception:
            _PROVIDER_FAILED = True
            return None


def _is_supported_shape(
    num_experts: int,
    num_expert_group: int,
    topk_group: int,
    topk: int,
) -> bool:
    if topk <= 0 or num_expert_group <= 0 or topk_group <= 0:
        return False
    if topk_group > num_expert_group:
        return False
    if num_expert_group == 1:
        if num_experts == 896 and topk == 16:
            return True
        return num_experts in _GROUP1_EXPERTS and topk in _GROUP1_TOPK
    if (num_experts, num_expert_group) not in _MULTI_GROUP_SHAPES:
        return False
    if topk > topk_group * (num_experts // num_expert_group):
        return False
    if topk > 4 * num_expert_group:
        return False
    if num_experts == 384 and topk < 2:
        return False
    return True


def _custom_op_disabled(name: str = "grouped_topk") -> bool:
    try:
        from vllm.model_executor.custom_op import get_cached_compilation_config

        custom_ops = get_cached_compilation_config().custom_ops
        return f"-{name}" in custom_ops
    except Exception:
        return False


def _can_use_lightop_gate(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    num_expert_group: int,
    topk_group: int,
    scoring_func: str,
    routed_scaling_factor: float,
) -> bool:
    if not optional_custom_ops_allowed():
        return False
    import torch
    from vllm import envs
    from vllm._aiter_ops import rocm_aiter_ops

    if envs.VLLM_BATCH_INVARIANT or rocm_aiter_ops.is_fused_moe_enabled():
        return False
    if _custom_op_disabled("grouped_topk"):
        return False
    if scoring_func != "sigmoid" or not renormalize:
        return False
    if e_score_correction_bias is None:
        return False
    if not isinstance(routed_scaling_factor, (int, float)) or not math.isfinite(
        routed_scaling_factor
    ):
        return False
    if (
        not isinstance(gating_output, torch.Tensor)
        or not isinstance(e_score_correction_bias, torch.Tensor)
        or not gating_output.is_cuda
        or not e_score_correction_bias.is_cuda
        or gating_output.device != e_score_correction_bias.device
        or gating_output.ndim != 2
        or e_score_correction_bias.ndim != 1
        or gating_output.shape[0] <= 0
        or gating_output.shape[1] != e_score_correction_bias.shape[0]
        or not gating_output.is_contiguous()
        or not e_score_correction_bias.is_contiguous()
    ):
        return False
    dtype_pair = (
        gating_output.dtype,
        e_score_correction_bias.dtype,
    )
    supported_dtypes = (
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
    )
    if dtype_pair not in supported_dtypes:
        return False
    if not _is_supported_shape(
        int(gating_output.shape[1]),
        int(num_expert_group),
        int(topk_group),
        int(topk),
    ):
        return False
    return _get_lightop_moe_fused_gate() is not None


def _moe_fused_gate_impl(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    fn = _get_lightop_moe_fused_gate()
    if fn is None:
        raise RuntimeError("lightop.moe_fused_gate is unavailable")
    return fn(
        gating_output,
        e_score_correction_bias,
        num_expert_group,
        topk_group,
        topk,
        0,
        float(routed_scaling_factor),
        True,
        False,
    )


def _moe_fused_gate_fake(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    del e_score_correction_bias, num_expert_group, topk_group, routed_scaling_factor
    num_tokens = gating_output.shape[0]
    weights = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=gating_output.device
    )
    indices = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device=gating_output.device
    )
    return weights, indices


def _ensure_custom_op_registered() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    with _LOCK:
        if _OPS_REGISTERED:
            return
        import torch
        from vllm.utils.torch_utils import direct_register_custom_op

        globals()["torch"] = torch
        direct_register_custom_op(
            op_name="hcu_moe_fused_gate_lightop",
            op_func=_moe_fused_gate_impl,
            mutates_args=[],
            fake_impl=_moe_fused_gate_fake,
        )
        _OPS_REGISTERED = True


def _run_lightop_gate(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    _ensure_custom_op_registered()
    topk_weights, topk_ids = torch.ops.vllm.hcu_moe_fused_gate_lightop(
        gating_output,
        e_score_correction_bias,
        int(num_expert_group),
        int(topk_group),
        int(topk),
        float(routed_scaling_factor),
    )
    if is_padding is not None:
        mask = is_padding.unsqueeze(1)
        topk_weights = topk_weights.masked_fill(mask, 0)
        topk_ids = topk_ids.masked_fill(mask, -1)
    return topk_weights, topk_ids


def _bind_grouped_topk_router(module) -> None:
    global _GROUPED_HOOKED
    original = getattr(module, "grouped_topk", None)
    if original is None or getattr(original, "_hcu_lightop_grouped_topk", False):
        _GROUPED_HOOKED = True
        return

    @wraps(original)
    def hcu_grouped_topk(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        num_expert_group: int = 0,
        topk_group: int = 0,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _can_use_lightop_gate(
            gating_output=gating_output,
            e_score_correction_bias=e_score_correction_bias,
            topk=topk,
            renormalize=renormalize,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
        ):
            import torch

            assert hidden_states.size(0) == gating_output.size(0), (
                "Number of tokens mismatch"
            )
            if not torch.compiler.is_compiling():
                _logger().info_once(
                    "HCU LightOp moe_fused_gate active for grouped_topk "
                    "(experts=%d, groups=%d, topk_group=%d, topk=%d, dtype=%s)",
                    gating_output.shape[1],
                    num_expert_group,
                    topk_group,
                    topk,
                    gating_output.dtype,
                )
            return _run_lightop_gate(
                gating_output=gating_output,
                e_score_correction_bias=e_score_correction_bias,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                topk=topk,
                routed_scaling_factor=routed_scaling_factor,
                is_padding=is_padding,
            )
        return original(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            num_expert_group,
            topk_group,
            scoring_func,
            routed_scaling_factor,
            e_score_correction_bias,
            is_padding,
        )

    hcu_grouped_topk._hcu_lightop_grouped_topk = True
    hcu_grouped_topk._hcu_original = original
    module.grouped_topk = hcu_grouped_topk
    _GROUPED_HOOKED = True


def _bind_fused_topk_bias_router(module) -> None:
    global _TOPK_SIGMOID_HOOKED
    original = getattr(module, "vllm_topk_sigmoid", None)
    if original is None or getattr(original, "_hcu_lightop_topk_sigmoid", False):
        _TOPK_SIGMOID_HOOKED = True
        return

    @wraps(original)
    def hcu_vllm_topk_sigmoid(
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        token_expert_indices: torch.Tensor,
        gating_output: torch.Tensor,
        renormalize: bool = False,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
    ) -> tuple[torch.Tensor, ...]:
        import torch

        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        topk = int(topk_indices.shape[1]) if topk_indices.ndim == 2 else 0
        # Core's `_moe_C.topk_sigmoid` handles int64 output and `is_padding`
        # natively inside one fused kernel; adding cast or masked_fill kernels
        # around `lightop.moe_fused_gate` regresses latency. Only take LightOp
        # when output is already int32 and no padding mask is active.
        is_padding = get_moe_padding_mask(topk_indices.shape[0])
        if (
            is_padding is None
            and topk_weights.dtype == torch.float32
            and topk_indices.dtype == torch.int32
            and _can_use_lightop_gate(
                gating_output=gating_output,
                e_score_correction_bias=e_score_correction_bias,
                topk=topk,
                renormalize=renormalize,
                num_expert_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                routed_scaling_factor=routed_scaling_factor,
            )
        ):
            if not torch.compiler.is_compiling():
                _logger().info_once(
                    "HCU LightOp moe_fused_gate active for vllm_topk_sigmoid "
                    "(experts=%d, topk=%d, dtype=%s)",
                    gating_output.shape[1],
                    topk,
                    gating_output.dtype,
                )
            return _run_lightop_gate(
                gating_output=gating_output,
                e_score_correction_bias=e_score_correction_bias,
                num_expert_group=1,
                topk_group=1,
                topk=topk,
                routed_scaling_factor=routed_scaling_factor,
                is_padding=None,
            )
        return original(
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
            e_score_correction_bias,
            routed_scaling_factor,
        )

    hcu_vllm_topk_sigmoid._hcu_lightop_topk_sigmoid = True
    hcu_vllm_topk_sigmoid._hcu_original = original
    module.vllm_topk_sigmoid = hcu_vllm_topk_sigmoid
    _TOPK_SIGMOID_HOOKED = True


def install() -> bool:
    """Register custom op, resolve provider, and hook MoE sigmoid+bias routing."""
    from hcu_adapter.infra import post_import

    _ensure_custom_op_registered()
    _get_lightop_moe_fused_gate()
    post_import.on_module_loaded(
        "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
        _bind_grouped_topk_router,
    )
    post_import.on_module_loaded(
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
        _bind_fused_topk_bias_router,
    )
    return True


def check_health() -> None:
    """No-op health check; lazy provider resolution validates on first use."""
    return None


__all__ = [
    "check_health",
    "install",
]
