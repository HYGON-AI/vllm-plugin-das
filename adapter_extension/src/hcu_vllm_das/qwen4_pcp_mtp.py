# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Synchronize MTP draft/verification decisions across Qwen4 PCP head owners.

The target GDN states are disjoint head slices (in ``head`` mode) or token-owned
slices (in ``prefix_scan`` mode), and every PCP rank maintains identical request
states (PLE history, QSA compression caches, accepted/rejected counts). Numeric
ties can still differ across ranks after distributed expert reductions, so rank 0
broadcasts draft tokens and target verification decisions before any rank updates
its recurrent state.

On vLLM 0.33, ``TargetDependentARSpeculator.propose`` runs step 0 (draft prefill)
on ``pcp_manager.draft_prefill_batch`` (rank-local tokens) and subsequent decode
steps (steps 1+) replicated (``draft_prefill_batch is None``). Wrapping
``speculator._run_model`` binds ``qwen4_pcp_batch_scope`` ONLY while step-0 draft
prefill is active so the draft QSA layer gathers global K/V and attends with local
queries, then runs normal replicated QSA on steps 1+.
"""

from __future__ import annotations

from functools import wraps
import logging

import torch

from .qwen4_pcp_config import is_qwen4_pcp

logger = logging.getLogger(f"vllm.{__name__}")


def _broadcast_tensor(group, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    contiguous = tensor.contiguous()
    result = group.broadcast(contiguous, src=src)
    return contiguous if result is None else result


def install_qwen4_pcp_mtp(runner) -> None:
    """Install PCP token/verification sync and draft prefill scope on ``runner``."""
    config = runner.vllm_config
    if not is_qwen4_pcp(config):
        return
    from vllm.distributed import get_pcp_group

    group = get_pcp_group()
    if group.world_size != config.parallel_config.prefill_context_parallel_size:
        raise RuntimeError("Qwen4 PCP group does not match configuration")

    # Always synchronize sampled tokens across PCP ranks so PLE n-gram history
    # and GDN head states stay bit-identical even when MTP is disabled.
    runner._qwen4_pcp_sync_group = group

    speculator = getattr(runner, "speculator", None)
    if speculator is None:
        return
    if getattr(runner, "_qwen4_pcp_mtp_group", None) is not None:
        return

    original_sample_draft = speculator.sample_draft

    @wraps(original_sample_draft)
    def sample_draft(*args, **kwargs):
        tokens = original_sample_draft(*args, **kwargs)
        if tokens is not None and tokens.numel():
            tokens = _broadcast_tensor(group, tokens, src=0)
        return tokens

    speculator.sample_draft = sample_draft

    original_run_model = getattr(speculator, "_run_model", None)
    if callable(original_run_model) and not getattr(
        original_run_model, "_hcu_qwen4_pcp_draft_wrapped", False
    ):
        from .qwen4_pcp import qwen4_pcp_batch_scope

        @wraps(original_run_model)
        def run_model(*args, **kwargs):
            pcp_manager = getattr(speculator, "pcp_manager", None)
            draft_prefill = getattr(pcp_manager, "draft_prefill_batch", None)
            batch = (
                getattr(runner, "_qwen4_pcp_last_batch", None)
                if draft_prefill is not None
                else None
            )
            with qwen4_pcp_batch_scope(batch):
                return original_run_model(*args, **kwargs)

        run_model._hcu_qwen4_pcp_draft_wrapped = True  # type: ignore[attr-defined]
        speculator._run_model = run_model

    runner._qwen4_pcp_mtp_group = group
    logger.info(
        "Qwen4 PCP MTP: synchronized draft tokens, step-0 PCP draft prefill, "
        "and GDN rollback; PCP=%d",
        group.world_size,
    )


def sync_qwen4_pcp_sampler_output(runner, out):
    """Broadcast rank-0 sampled tokens and MTP accept/reject counts across PCP."""
    group = getattr(runner, "_qwen4_pcp_mtp_group", None) or getattr(
        runner, "_qwen4_pcp_sync_group", None
    )
    if group is None:
        return out
    output, accepted, rejected = out
    tokens = output.sampled_token_ids
    if tokens is None or tokens.ndim != 2:
        if getattr(runner, "_qwen4_pcp_mtp_group", None) is not None:
            raise RuntimeError(
                "Qwen4 MTP requires 2D sampled_token_ids and verification counts"
            )
        return out
    n, width = tokens.shape
    if not n:
        return out
    if accepted is None or rejected is None:
        if getattr(runner, "_qwen4_pcp_mtp_group", None) is not None:
            raise RuntimeError(
                "Qwen4 MTP requires tokens and verification counts"
            )
        synced = _broadcast_tensor(group, tokens, src=0)
        tokens.copy_(synced)
        return out
    if accepted.shape != (n,) or rejected.shape != (n,):
        raise RuntimeError("Qwen4 MTP verification batch dimensions disagree")
    columns = torch.arange(width, device=tokens.device)
    valid = tokens.masked_fill(columns[None, :] >= accepted[:, None], -1)
    decisions = torch.cat((valid.reshape(-1).long(), accepted.long(), rejected.long()))
    decisions = _broadcast_tensor(group, decisions, src=0)
    end = n * width
    tokens.copy_(decisions[:end].view(n, width))
    accepted.copy_(decisions[end : end + n])
    rejected.copy_(decisions[end + n : end + 2 * n])
    output.num_sampled = accepted
    output.num_rejected = rejected
    return out
