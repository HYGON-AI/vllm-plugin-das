# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared AITER topk_softmax acceleration for Core FusedTopKRouter (E <= 256).

Hardware benchmarks on gfx938 show aiter.topk_softmax is 1.24x-1.40x faster
than Core ops.topk_softmax in HIP Graph replay for num_experts <= 256, while
regressing at E >= 384. We register an opaque custom op so torch.compile
and AOT caches never break graphs, and wrap Core's shared vllm_topk_softmax
entry point without per-model wiring or extra env vars.
"""

from __future__ import annotations

from functools import wraps
import logging
import threading

import torch
from vllm import envs
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.utils.torch_utils import direct_register_custom_op

from .adapter_api import adapter_module
from .environment import optional_custom_ops_allowed

logger = logging.getLogger("vllm.hcu_vllm_das.router_topk_softmax")

_MAX_AITER_EXPERTS = 256
_LOCK = threading.Lock()
_UNSET = object()
_PROVIDER: object = _UNSET
_OP_REGISTERED = False


def _op_disabled() -> bool:
    try:
        return bool(adapter_module("kill_switch").op_disabled("vllm_aiter_topk_softmax"))
    except Exception:
        return False


def _resolve_provider():
    global _PROVIDER
    cached = _PROVIDER
    if cached is not _UNSET:
        return cached
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    with _LOCK:
        if _PROVIDER is _UNSET:
            try:
                import aiter

                fn = getattr(aiter, "topk_softmax", None)
                _PROVIDER = fn if callable(fn) else None
            except Exception:
                _PROVIDER = None
        return _PROVIDER


def _hcu_aiter_topk_softmax_impl(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
) -> None:
    if gating_output.shape[0] == 0:
        return
    provider = _resolve_provider()
    if provider is None:
        raise RuntimeError("aiter.topk_softmax provider unavailable")
    provider(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        bool(renormalize),
    )


def _hcu_aiter_topk_softmax_fake(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool,
) -> None:
    del topk_weights, topk_indices, token_expert_indices, gating_output, renormalize
    return None


def _ensure_op_registered() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    if hasattr(torch.ops.vllm, "hcu_aiter_topk_softmax"):
        _OP_REGISTERED = True
        return
    direct_register_custom_op(
        op_name="hcu_aiter_topk_softmax",
        op_func=_hcu_aiter_topk_softmax_impl,
        mutates_args=["topk_weights", "topk_indices", "token_expert_indices"],
        fake_impl=_hcu_aiter_topk_softmax_fake,
    )
    _OP_REGISTERED = True


def _is_eligible(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
) -> bool:
    if (
        not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
        or _op_disabled()
    ):
        return False
    if _PROVIDER is None or _PROVIDER is _UNSET:
        return False
    if not (
        gating_output.is_cuda
        and gating_output.ndim == 2
        and gating_output.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and gating_output.is_contiguous()
    ):
        return False
    num_experts = gating_output.shape[1]
    if not isinstance(num_experts, int) or num_experts <= 0 or num_experts > _MAX_AITER_EXPERTS:
        return False
    if not (
        topk_weights.is_cuda
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
        and topk_weights.ndim == 2
        and topk_indices.is_cuda
        and topk_indices.dtype == torch.int32
        and topk_indices.is_contiguous()
        and topk_indices.ndim == 2
        and token_expert_indices.is_cuda
        and token_expert_indices.dtype == torch.int32
        and token_expert_indices.is_contiguous()
        and token_expert_indices.ndim == 2
    ):
        return False
    topk = topk_weights.shape[1]
    if not isinstance(topk, int) or topk <= 0 or topk > num_experts:
        return False
    if (
        topk_indices.shape[1] != topk
        or token_expert_indices.shape[1] != topk
    ):
        return False
    if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
        rows = gating_output.shape[0]
        if (
            rows <= 0
            or topk_weights.shape[0] != rows
            or topk_indices.shape[0] != rows
            or token_expert_indices.shape[0] != rows
        ):
            return False
    return True


def install() -> bool:
    """Wrap Core ``vllm_topk_softmax`` once to use ``aiter.topk_softmax`` for E <= 256."""
    from vllm.model_executor.layers.fused_moe.router import fused_topk_router as mod

    _ensure_op_registered()
    # Pre-resolve AITER provider outside Dynamo tracing / graph capture only when
    # switches allow, avoiding unnecessary aiter imports when disabled.
    if (
        optional_custom_ops_allowed()
        and not envs.VLLM_BATCH_INVARIANT
        and not _op_disabled()
    ):
        _resolve_provider()

    original = getattr(mod, "vllm_topk_softmax", None)
    if not callable(original):
        return False
    if getattr(original, "_hcu_aiter_topk_softmax", False):
        return True

    @wraps(original)
    def wrapped_vllm_topk_softmax(
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        token_expert_indices: torch.Tensor,
        gating_output: torch.Tensor,
        renormalize: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if _is_eligible(topk_weights, topk_indices, token_expert_indices, gating_output):
            torch.ops.vllm.hcu_aiter_topk_softmax(
                topk_weights,
                topk_indices,
                token_expert_indices,
                gating_output,
                bool(renormalize),
            )
            padding = get_moe_padding_mask(topk_indices.shape[0])
            if padding is not None:
                topk_weights.masked_fill_(padding[:, None], 0.0)
                topk_indices.masked_fill_(padding[:, None], -1)
            return topk_weights, topk_indices
        return original(
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
        )

    wrapped_vllm_topk_softmax._hcu_aiter_topk_softmax = True
    wrapped_vllm_topk_softmax._hcu_original = original
    mod.vllm_topk_softmax = wrapped_vllm_topk_softmax
    return True


__all__ = ["install", "_is_eligible", "_MAX_AITER_EXPERTS"]
