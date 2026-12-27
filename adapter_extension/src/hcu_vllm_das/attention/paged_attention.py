"""Adapt dense-within-page KV views to the vendor's contiguous PA ABI.

Core owns physical pages and their writer views. For packed [K0,V0,K1,V1]
storage, expose dense read-only K=[K0,V0,K1] and V=[V0,K1,V1] views and
double the block indices. Each real K/V page keeps its original address;
neither the allocator nor the cache contents change. Only the small block
table and noncontiguous query/metadata need materialization during decode.

A cache whose virtual page span outgrows the vendor's signed-32-bit indexing
is routed to Core's stride-aware kernel instead, which keeps the original
strided pages and never materializes the allocated cache.
"""

from collections.abc import Callable
from functools import lru_cache
from math import prod
from typing import Any

import torch

from hcu_vllm_das.attention.dense_varlen import run_dense_varlen
from hcu_vllm_das.attention.oversized_pa import (
    exceeds_vendor_int32_span,
    run_stride_aware_paged_attention,
)


def _page_view(cache: torch.Tensor) -> tuple[torch.Tensor, int | None]:
    if cache.is_contiguous():
        return cache, 1
    if cache.ndim != 4 or cache.shape[0] == 0 or not cache[0].is_contiguous():
        raise ValueError("HCU PA requires dense contents within each KV page")
    page_elements = prod(cache.shape[1:])
    if cache.stride(0) < page_elements:
        raise ValueError("HCU PA KV pages overlap")
    if cache.stride(0) % page_elements:
        return cache, None
    ratio = cache.stride(0) // page_elements
    # Stop at the end of the final real page, including for an offset V view.
    # Expanding to num_blocks * ratio would overrun the final allocation.
    shape = ((cache.shape[0] - 1) * ratio + 1, *cache.shape[1:])
    view = torch.as_strided(cache, shape, (page_elements, *cache.stride()[1:]))
    return view, ratio


@lru_cache(maxsize=None)
def _cache_arch(device: torch.device) -> str:
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":")[0]


def _unsupported_fp8_direct_decode(arguments: dict[str, Any]) -> bool:
    key, value = arguments["k"], arguments["v"]
    page_axis = 2 if arguments.get("layout") == "bhsd" else 1
    # Match the vendor's single-token direct-PA geometry. The two cache
    # formats have different native targets. Keep other geometries unchanged.
    if (
        key.device.type != "cuda"
        or key.dtype not in (torch.float8_e5m2, torch.float8_e4m3fn)
        or value.dtype != key.dtype
        or key.shape[page_axis] != 64
        or arguments["q"].shape[-1] != key.shape[-1]
        or key.shape[-1] != value.shape[-1]
    ):
        return False
    from hcu_adapter.bridges.vllm_capabilities import FP8_KV_DTYPE

    requested = "fp8_e5m2" if key.dtype == torch.float8_e5m2 else "fp8_e4m3"
    arch = _cache_arch(key.device)
    if FP8_KV_DTYPE.get(arch) != requested:
        return True
    # On gfx938, native E4M3 PA with four BF16 queries per KV head
    # exceeds the FP32 reference tolerance even with byte-exact KV pages.
    # Core can read those pages directly without gathering the full context.
    query = arguments["q"]
    kv_heads = key.shape[1 if page_axis == 2 else 2]
    return (
        arch == "gfx938" and key.dtype == torch.float8_e4m3fn
        and key.shape[-1] == 128 and query.dtype == torch.bfloat16
        and query.shape[-2] == 4 * kv_heads
    )


def run_paged_attention(vendor: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    if kwargs.get("block_table") is None:
        return run_dense_varlen(vendor, kwargs)
    max_q = kwargs.get("max_seqlen_q")
    if max_q != 1:
        # The vendor's 64-token E5M2 gather promotes Q/K/V to BF16 but
        # leaves the caller's FP16 output unchanged. Gather the original
        # bytes into query precision after run_e5m2_attention handles scales.
        query = kwargs.get("q")
        page_axis = 2 if kwargs.get("layout") == "bhsd" else 1
        if (
            max_q is not None and max_q > 1
            and isinstance(query, torch.Tensor) and query.dtype == torch.float16
            and kwargs["k"].dtype == kwargs["v"].dtype == torch.float8_e5m2
            and kwargs["k"].shape[page_axis] == 64
            and query.shape[-1] == kwargs["k"].shape[-1] == kwargs["v"].shape[-1]
        ):
            return _run_gathered_fallback(vendor, kwargs)
        return vendor(**kwargs)
    arguments = dict(kwargs)
    key, kratio = _page_view(arguments["k"])
    value, vratio = _page_view(arguments["v"])
    if kratio != vratio:
        raise ValueError("HCU PA requires K and V to have the same page stride")
    if (
        kratio is None
        or exceeds_vendor_int32_span(key, value)
        or _unsupported_fp8_direct_decode(kwargs)
    ):
        # A subpage padding gap cannot be represented by integer PA page IDs,
        # and virtual pages double the addressable span for fused K/V storage.
        # Unsupported native FP8 decode also uses this qualified consumer.
        # The oversized cases must stay off vendor signed-32-bit indexing. The
        # stride-aware consumer keeps the *original* strided pages, so it takes
        # the un-remapped cache and block table.
        if kwargs.get("return_softmax_lse", False):
            return _run_gathered_fallback(vendor, kwargs)
        return run_stride_aware_paged_attention(kwargs)
    arguments.update(k=key, v=value)
    table = arguments["block_table"]
    if kratio is not None and kratio != 1:
        table = table * kratio
    # Core's gather also assumes dense table columns on the padding fallback.
    arguments["block_table"] = table.contiguous()
    for name in ("q", "seqused_k", "cu_seqlens_q", "alibi_slopes",
                 "q_descale", "k_descale", "v_descale"):
        tensor = arguments.get(name)
        if tensor is not None:
            arguments[name] = tensor.contiguous()
    output = arguments.get("out")
    if output is not None and not output.is_contiguous():
        arguments["out"] = torch.empty_like(output, memory_format=torch.contiguous_format)
    result = vendor(**arguments)
    if output is not None and arguments["out"] is not output:
        output.copy_(arguments["out"])
        return output
    return result


def _run_gathered_fallback(vendor: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    """Gather only the active contexts through the bounded native composition."""
    from hcu_vllm_das.attention.e4m3_attention import _prefill

    # _prefill owns output allocation/copy-back and preserves the LSE tuple.
    return _prefill(vendor, arguments)
