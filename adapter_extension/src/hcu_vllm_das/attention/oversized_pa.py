"""Route oversized FP8 paged caches to Core's stride-aware unified attention.

The vendor's direct paged-attention ABI addresses the cache with signed
32-bit indexing. A fused K/V cache doubles the virtual page span, so a small
model on a large device can exceed the addressable range at startup even
though neither the allocator nor the cache contents are wrong. Core's
``unified_attention`` keeps the strided pages, applies the FP8 scales and
uses 64-bit addressing, so the cache is never copied or materialized.

Ported from v0.28.1-dev ``vllm_hcu/v1/attention/backends/fa_utils.py``
(commit 7ca340c, "preserve LSE for oversized paged caches").
"""

from __future__ import annotations

from typing import Any

import torch

_INT32_MAX = torch.iinfo(torch.int32).max


def exceeds_vendor_int32_span(*caches: Any) -> bool:
    """Report whether any cache span outgrows the vendor's 32-bit indexing."""
    return any(
        isinstance(cache, torch.Tensor)
        and cache.numel() * cache.element_size() > _INT32_MAX
        for cache in caches
    )


def run_stride_aware_paged_attention(arguments: dict[str, Any]) -> Any:
    """Use Core's stride-aware FP8 kernel without copying the allocated cache."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    if (
        arguments.get("dropout_p", 0.0) != 0.0
        or arguments.get("return_softmax_lse", False)
        or arguments.get("return_attn_probs", False)
        or arguments.get("q_v") is not None
        or arguments.get("cp_world_size", 1) != 1
    ):
        raise NotImplementedError(
            "HCU stride-aware PA fallback requires local inference without "
            "LSE/probabilities"
        )

    query, key, value = (arguments[name] for name in ("q", "k", "v"))
    if arguments.get("layout", "bshd") == "bhsd":
        key, value = key.transpose(1, 2), value.transpose(1, 2)

    window = arguments.get("window_size") or (-1, -1)
    causal = arguments.get("causal", False)
    if not causal and (window[0] >= 0 or window[1] >= 0):
        raise NotImplementedError(
            "HCU stride-aware PA requires global noncausal attention"
        )
    slopes = arguments.get("alibi_slopes")
    if slopes is not None and slopes.ndim != 1:
        raise NotImplementedError("HCU stride-aware PA requires per-head ALiBi slopes")

    quantized = key.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    scales: dict[str, torch.Tensor | None] = {}
    for name in ("q_descale", "k_descale", "v_descale"):
        scale = arguments.get(name)
        if scale is not None and scale.numel() != 1:
            raise NotImplementedError("HCU stride-aware PA requires scalar descales")
        if scale is None and quantized:
            scale = torch.ones(1, device=query.device, dtype=torch.float32)
        scales[name] = scale

    # BF16 Q also avoids the native FP8 probability-rounding error and works
    # for E5M2 queries when Core's platform default FP8 format is E4M3.
    if query.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        query = (query.float() * scales["q_descale"]).to(torch.bfloat16)
        scales["q_descale"] = None

    output = arguments.get("out")
    dtype = (
        torch.bfloat16
        if key.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        else query.dtype
    )
    native_output = (
        output
        if output is not None and output.is_contiguous()
        else torch.empty(query.shape, device=query.device, dtype=dtype)
    )

    scale = arguments.get("softmax_scale")
    unified_attention(
        q=query.contiguous(),
        k=key,
        v=value,
        out=native_output,
        cu_seqlens_q=arguments["cu_seqlens_q"].contiguous(),
        max_seqlen_q=arguments["max_seqlen_q"],
        seqused_k=arguments["seqused_k"].contiguous(),
        max_seqlen_k=arguments["max_seqlen_k"],
        softmax_scale=query.shape[-1] ** -0.5 if scale is None else scale,
        causal=causal,
        window_size=window,
        block_table=arguments["block_table"].contiguous(),
        softcap=arguments.get("softcap", 0.0),
        alibi_slopes=slopes,
        sinks=arguments.get("s_aux"),
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR if quantized else KVQuantMode.NONE,
        **scales,
    )

    if output is not None and output is not native_output:
        output.copy_(native_output)
        return output
    return native_output


__all__ = ["exceeds_vendor_int32_span", "run_stride_aware_paged_attention"]
