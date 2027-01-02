# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared LightOp EP scatter/gather fast path for DeepGEMM contiguous MoE."""

from __future__ import annotations

import logging
import threading

import torch
from vllm import envs
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
    deepgemm_unpermute_and_reduce,
    ep_gather as core_ep_gather,
    ep_scatter as core_ep_scatter,
)

from ..adapter_api import adapter_module
from ..environment import optional_custom_ops_allowed

logger = logging.getLogger("vllm.hcu_vllm_das.moe.lightop_ep_permute")

_LOCK = threading.Lock()
_UNSET = object()
_SCATTER: object = _UNSET
_GATHER: object = _UNSET


def _op_disabled() -> bool:
    try:
        return bool(adapter_module("kill_switch").op_disabled("vllm_lightop_ep_permute"))
    except Exception:
        return False


def _resolve_providers():
    global _SCATTER, _GATHER
    if _SCATTER is not _UNSET and _GATHER is not _UNSET:
        return _SCATTER, _GATHER
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None, None
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return None, None
    with _LOCK:
        if _SCATTER is _UNSET or _GATHER is _UNSET:
            try:
                import lightop.moe as lightop_moe

                scatter = getattr(lightop_moe, "ep_scatter", None)
                gather = getattr(lightop_moe, "ep_gather", None)
                _SCATTER = scatter if callable(scatter) else None
                _GATHER = gather if callable(gather) else None
            except Exception:
                _SCATTER = None
                _GATHER = None
    return _SCATTER, _GATHER


def warmup() -> bool:
    scatter, gather = _resolve_providers()
    return scatter is not None and gather is not None


def _remap_local_topk(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    num_local_experts: int | None = None,
) -> torch.Tensor:
    """Map global/sentinel expert IDs to local [0, E_local) or -1 without OOB access."""
    if expert_map is not None:
        if expert_map.numel() == 0:
            local_topk = torch.full(
                topk_ids.shape, -1, dtype=torch.int32, device=topk_ids.device
            )
        else:
            valid = (topk_ids >= 0) & (topk_ids < expert_map.numel())
            clamped = topk_ids.clamp(0, expert_map.numel() - 1)
            mapped = expert_map[clamped]
            if num_local_experts is not None:
                valid = valid & (mapped >= 0) & (mapped < num_local_experts)
            local_topk = torch.where(valid, mapped, torch.full_like(mapped, -1))
    else:
        local_topk = topk_ids
        if num_local_experts is not None:
            valid = (local_topk >= 0) & (local_topk < num_local_experts)
            local_topk = torch.where(
                valid, local_topk, torch.full_like(local_topk, -1)
            )
        else:
            local_topk = torch.where(
                local_topk >= 0, local_topk, torch.full_like(local_topk, -1)
            )
    if local_topk.dtype != torch.int32:
        local_topk = local_topk.to(torch.int32)
    if not local_topk.is_contiguous():
        local_topk = local_topk.contiguous()
    return local_topk


def _can_use_lightop_scatter(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    counts: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    align_m: int,
    block_size: int,
    pack_ue8m0: bool,
    use_psum_layout: bool,
) -> bool:
    if (
        not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
        or _op_disabled()
    ):
        return False
    if align_m != 256 or pack_ue8m0 or use_psum_layout:
        return False
    if not (
        recv_x.is_cuda
        and recv_x.ndim == 2
        and recv_x.dtype in (torch.float8_e4m3fn, torch.int8)
        and recv_x.is_contiguous()
    ):
        return False
    rows, hidden = recv_x.shape
    if not (
        recv_x_scale.is_cuda
        and recv_x_scale.ndim == 2
        and recv_x_scale.shape[0] == rows
        and recv_x_scale.dtype == torch.float32
        and recv_x_scale.is_contiguous()
        and recv_topk.is_cuda
        and recv_topk.ndim == 2
        and recv_topk.shape[0] == rows
        and recv_topk.is_contiguous()
        and counts.is_cuda
        and counts.ndim == 1
        and counts.shape[0] > 0
        and counts.dtype == torch.int32
        and counts.is_contiguous()
        and expert_start_loc.is_cuda
        and expert_start_loc.ndim == 1
        and expert_start_loc.shape[0] >= counts.shape[0]
        and output_tensor.is_cuda
        and output_tensor.ndim == 2
        and output_tensor.shape[1] == hidden
        and output_tensor.dtype == recv_x.dtype
        and output_tensor.is_contiguous()
        and output_tensor_scale.is_cuda
        and output_tensor_scale.ndim == 2
        and output_tensor_scale.shape[0] == output_tensor.shape[0]
        and output_tensor_scale.shape[1] == recv_x_scale.shape[1]
        and output_tensor_scale.dtype == torch.float32
        and output_tensor_scale.is_contiguous()
        and m_indices.is_cuda
        and m_indices.ndim == 1
        and m_indices.shape[0] == output_tensor.shape[0]
        and m_indices.dtype == torch.int32
        and m_indices.is_contiguous()
        and output_index.is_cuda
        and output_index.shape == recv_topk.shape
        and output_index.dtype == torch.int32
        and output_index.is_contiguous()
    ):
        return False
    # LightOp ep_scatter requires aligned output_tensor rows to cover sum of
    # 256-aligned expert counts without overflowing.
    return output_tensor.shape[0] % 256 == 0


def ep_scatter_fast(
    *,
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    expert_start_loc: torch.Tensor,
    expert_map: torch.Tensor | None,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    align_m: int = 256,
    block_size: int = 128,
    pack_ue8m0: bool = False,
    use_psum_layout: bool = False,
) -> None:
    """Dispatch contiguous EP scatter to LightOp when eligible, else Core Triton.

    NOTE: ``lightop.moe.ep_scatter`` mutates its ``counts`` buffer in-place as a
    running write cursor. We pass a private clone of ``num_recv_tokens_per_expert``
    so caller-owned counts are never mutated, populate ``expert_start_loc`` on
    device matching Core's contract, and initialize ``output_index`` to ``-1`` so
    unmapped/padding slots remain safely ignored by ``ep_gather``.
    """
    scatter_fn, _ = _resolve_providers()
    if scatter_fn is not None and _can_use_lightop_scatter(
        recv_x,
        recv_x_scale,
        recv_topk,
        num_recv_tokens_per_expert,
        expert_start_loc,
        output_tensor,
        output_tensor_scale,
        m_indices,
        output_index,
        align_m,
        block_size,
        pack_ue8m0,
        use_psum_layout,
    ):
        num_local_experts = int(num_recv_tokens_per_expert.shape[0])
        local_topk = _remap_local_topk(
            recv_topk, expert_map, num_local_experts=num_local_experts
        )
        # Populate expert_start_loc on device (graph-safe, zero host sync) to
        # match Core ep_scatter's post-scatter contract:
        #   _fwd_kernel_ep_scatter_1 sets starts[i] = sum_{j < i} align_up(counts[j], align_m)
        #   _fwd_kernel_ep_scatter_2 atomically increments each entry by counts[i]
        #   so after ep_scatter returns, expert_start_loc[i] == starts[i] + counts[i] (ends).
        align_i = int(align_m)
        counts_i64 = num_recv_tokens_per_expert.to(torch.int64)
        aligned_counts = ((counts_i64 + align_i - 1) // align_i) * align_i
        ends = torch.cumsum(aligned_counts, dim=0) - aligned_counts + counts_i64
        expert_start_loc[:num_local_experts].copy_(ends.to(expert_start_loc.dtype))

        output_index.fill_(-1)
        # CRITICAL: LightOp ep_scatter mutates counts in-place into the running
        # offset cursor; pass a fresh raw clone so caller's counts stay intact.
        counts_scratch = num_recv_tokens_per_expert.clone()
        scatter_fn(
            recv_x,
            recv_x_scale,
            local_topk,
            None,
            counts_scratch,
            output_tensor,
            output_tensor_scale,
            m_indices,
            output_index,
            num_local_experts,
            align_i,
        )
        return

    core_ep_scatter(
        recv_x=recv_x,
        recv_x_scale=recv_x_scale,
        recv_topk=recv_topk,
        num_recv_tokens_per_expert=num_recv_tokens_per_expert,
        expert_start_loc=expert_start_loc,
        expert_map=expert_map,
        output_tensor=output_tensor,
        output_tensor_scale=output_tensor_scale,
        m_indices=m_indices,
        output_index=output_index,
        align_m=align_m,
        block_size=block_size,
        pack_ue8m0=pack_ue8m0,
        use_psum_layout=use_psum_layout,
    )


def _can_use_lightop_gather(
    input_tensor: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    input_index: torch.Tensor,
    output_tensor: torch.Tensor,
) -> bool:
    if (
        not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
        or _op_disabled()
    ):
        return False
    return bool(
        input_tensor.is_cuda
        and input_tensor.ndim == 2
        and input_tensor.dtype in (torch.bfloat16, torch.float16)
        and input_tensor.is_contiguous()
        and output_tensor.is_cuda
        and output_tensor.dtype == input_tensor.dtype
        and output_tensor.ndim == 2
        and output_tensor.shape[1] == input_tensor.shape[1]
        and output_tensor.is_contiguous()
        and topk_ids.is_cuda
        and topk_ids.ndim == 2
        and topk_ids.shape[0] == output_tensor.shape[0]
        and topk_weights.is_cuda
        and topk_weights.shape == topk_ids.shape
        and topk_weights.dtype == torch.float32
        and input_index.is_cuda
        and input_index.dtype == torch.int32
        and input_index.shape == topk_ids.shape
        and input_index.is_contiguous()
    )


def ep_gather_fast(
    *,
    input_tensor: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weight: torch.Tensor,
    input_index: torch.Tensor,
    expert_map: torch.Tensor | None,
    output_tensor: torch.Tensor,
    num_local_experts: int | None = None,
    fallback_unpermute: bool = False,
) -> None:
    """Dispatch contiguous EP gather+reduce to LightOp when eligible, else Core.

    Masks out-of-range local expert IDs consistently with ``ep_scatter_fast``
    (via ``num_local_experts``) and masks any slot with ``input_index < 0`` to
    ``-1`` so slots rejected during scatter can never be resurrected in gather.
    """
    _, gather_fn = _resolve_providers()
    if gather_fn is not None and _can_use_lightop_gather(
        input_tensor,
        recv_topk_ids,
        recv_topk_weight,
        input_index,
        output_tensor,
    ):
        local_topk = _remap_local_topk(
            recv_topk_ids,
            expert_map,
            num_local_experts=num_local_experts,
        )
        local_topk = torch.where(
            input_index >= 0, local_topk, torch.full_like(local_topk, -1)
        )
        weights = recv_topk_weight if recv_topk_weight.is_contiguous() else recv_topk_weight.contiguous()
        gather_fn(
            input_tensor,
            local_topk,
            weights,
            input_index,
            None,
            output_tensor,
        )
        return

    if fallback_unpermute:
        deepgemm_unpermute_and_reduce(
            a=input_tensor,
            topk_ids=recv_topk_ids,
            topk_weights=recv_topk_weight,
            inv_perm=input_index,
            expert_map=expert_map,
            output=output_tensor,
        )
    else:
        core_ep_gather(
            input_tensor=input_tensor,
            recv_topk_ids=recv_topk_ids,
            recv_topk_weight=recv_topk_weight,
            input_index=input_index,
            expert_map=expert_map,
            output_tensor=output_tensor,
        )


__all__ = ["ep_scatter_fast", "ep_gather_fast", "warmup"]
