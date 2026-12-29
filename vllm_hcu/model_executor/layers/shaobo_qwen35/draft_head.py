# SPDX-License-Identifier: Apache-2.0
"""Optional full-vocabulary FP8 proposal head for a bound gfx946 MTP worker."""

import logging
from functools import wraps

import torch

from .tuned.kernels import q27_signed

logger = logging.getLogger("vllm.hcu.shaobo_qwen35")


def pack(x):
    """One float scale per row. All caller rows have 5120 contiguous values."""
    n = x.size(0)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n, 1), dtype=torch.float32, device=x.device)
    q27_signed[(n,)](x, y, scale, 4096, 1024, 4, num_warps=4, enable_fp_fusion=False)
    return y, scale


def _check_cache_layout(cache):
    # Gumbel stores by token ID without a vocabulary stride. Its stock
    # implementation has the same restriction, so falling back is unsafe.
    if cache.ndim != 3 or not cache.numel() or cache.stride(2) != 1:
        raise ValueError("MTP draft logits need a nonempty, unit-stride vocabulary")
    if cache.is_contiguous():
        return
    # Accept padding and either ordering of the request and draft-step axes.
    span = cache.size(2)
    for stride, size in sorted(zip(cache.stride()[:2], cache.shape[:2])):
        if size > 1:
            if stride < span:
                raise ValueError("MTP draft logits require non-overlapping rows")
            span += (size - 1) * stride


def guard_cache(draft, method):
    """Keep graph writes and rejection reads on the same bound allocation."""
    cache = draft.draft_logits

    def signature():
        return (
            cache.shape,
            cache.stride(),
            cache.dtype,
            cache.device,
            cache.data_ptr(),
            getattr(draft, "max_num_reqs", None),
            draft.num_speculative_steps,
        )

    bound = signature()

    @wraps(method)
    def checked(*args, **kwargs):
        if draft.draft_logits is not cache or signature() != bound:
            raise ValueError(
                "MTP draft logits changed after binding, restart the worker"
            )
        return method(*args, **kwargs)

    return checked


def make_sampler(draft, hit):
    # A proposal may have a different distribution from the target. Keep
    # all target weights and the target temperature, top-k, top-p untouched.
    if (
        type(draft).__name__ != "MTPSpeculator"
        or draft.use_local_argmax_reduction
        or draft.speculative_config.draft_sample_method != "probabilistic"
        or draft.speculative_config.rejection_sample_method not in ("standard", "block")
        or draft.num_speculative_steps != 3
        or draft.draft_logits is None
        or draft.draft_logits.shape[1:] != (3, 248320)
        or draft.draft_logits.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    _check_cache_layout(draft.draft_logits)
    capacity = draft.draft_logits.size(0)
    if capacity < getattr(draft, "max_num_reqs", capacity):
        raise ValueError("MTP draft logits have too few request slots")
    head = getattr(draft.model, "lm_head", None)
    w = getattr(head, "weight", None)
    if not (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.is_contiguous()
        and w.dtype == torch.bfloat16
        and w.shape == (248320, 5120)
        and w.device == draft.draft_logits.device
        and head.tp_size == 1
        and getattr(head, "bias", None) is None
        and type(head.quant_method).__name__
        in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")
    ):
        return None
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    from .gemm import triton_call
    from .tuned.fusions import gemv

    weight, scales = pack(w.detach())
    # Apply the draft-only gain before sampling and caching the same logits.
    scales.mul_(1.125)
    orig = draft.sample_draft

    def sample_draft(
        hidden_states,
        sample_src_positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
    ):
        x = hidden_states
        if draft_logits is not draft.draft_logits:
            if draft_logits is not None:
                _check_cache_layout(draft_logits)
            raise ValueError("MTP draft logits must use the bound cache")
        if not (
            x.ndim == 2
            and 1 <= x.shape[0] <= 64
            and x.shape[1] == 5120
            and x.dtype == torch.bfloat16
            and x.device == w.device
            and x.is_contiguous()
            and head.weight is w
        ):
            return orig(
                x,
                sample_src_positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
            )
        m = x.shape[0]
        a, sa = pack(x)
        if m == 1:
            logits = gemv(a, weight, sa, scales)
        else:
            tile = (
                (16, 64, 256, 2, 1)
                if m <= 16
                else ((32, 64, 128, 2, 1) if m <= 32 else (64, 64, 128, 4, 1))
            )
            logits = triton_call((a, weight.T, sa, scales, torch.bfloat16, None), tile)
        hit(f"mtp-fp8-proposal {m}")
        # The rejection sampler must see exactly the logits sampled by Gumbel.
        return gumbel_sample(
            logits,
            idx_mapping,
            temperature,
            seeds,
            sample_src_positions,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=draft_logits,
            logits_cache_col=draft_step,
            use_fp64=draft.use_fp64_gumbel,
        )

    logger.info("Q27 MTP full-vocabulary FP8 draft head x1.125, target unchanged")
    return guard_cache(draft, sample_draft)
