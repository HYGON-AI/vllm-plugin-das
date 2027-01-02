"""Bounded BF16/FP16 prefill composition using existing official C++ gather.

No custom gather kernel. Single-token paged decode and FP8 stay on their
existing paths. Device lengths determine cumulative offsets. Mixed prefill
can tighten the static allocation using Core's per-row host bounds.
"""
from dataclasses import dataclass
from typing import Any, Callable

import torch

from hcu_vllm_das.attention.dense_varlen import run_dense_varlen

_MAX_CAPACITY = 262144
_PACKED_WIDTH_512 = 512
_PADDED_STRIDE_544 = 544


def _alloc_gather_buffer(
    capacity: int, kv_heads: int, head_dim: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Pad 512-element BF16/FP16 rows (e.g. 2x256) to stride 544 to avoid bank conflicts."""
    from hcu_vllm_das.environment import optional_custom_ops_allowed

    if (
        optional_custom_ops_allowed()
        and kv_heads * head_dim == _PACKED_WIDTH_512
        and dtype in (torch.bfloat16, torch.float16)
    ):
        raw = torch.zeros((capacity, _PADDED_STRIDE_544), device=device, dtype=dtype)
        return raw[:, :_PACKED_WIDTH_512].view(capacity, kv_heads, head_dim)
    return torch.zeros((capacity, kv_heads, head_dim), device=device, dtype=dtype)


def prepare() -> None:
    from vllm._custom_ops import cp_gather_cache

    if not callable(cp_gather_cache) or not callable(
        torch.ops._C_cache_ops.cp_gather_cache
    ):
        raise RuntimeError("official cp_gather_cache ABI is unavailable")


def within_capacity(batch: int, max_k: int) -> bool:
    return 0 < batch * max_k <= _MAX_CAPACITY


def can_run(kwargs: dict[str, Any], layout: str) -> bool:
    q, k, v = (kwargs.get(name) for name in ("q", "k", "v"))
    cuq = kwargs.get("cu_seqlens_q")
    max_q, max_k = kwargs.get("max_seqlen_q"), kwargs.get("max_seqlen_k")
    return (
        layout in ("LBHNC", "LBNHC")
        and type(max_q) is int and max_q > 1
        and type(max_k) is int and max_k > 0
        and isinstance(cuq, torch.Tensor) and cuq.ndim == 1
        and within_capacity(cuq.shape[0] - 1, max_k)
        and isinstance(q, torch.Tensor) and q.ndim == 3
        and isinstance(kwargs.get("out"), torch.Tensor)
        and q.dtype in (torch.float16, torch.bfloat16)
        and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)
        and k.ndim == v.ndim == 4 and k.dtype == v.dtype == q.dtype
        and k.shape == v.shape and k.shape[-1] == q.shape[-1]
        and isinstance(kwargs.get("block_table"), torch.Tensor)
        and isinstance(kwargs.get("seqused_k"), torch.Tensor)
        and all(kwargs.get(name) is None for name in ("q_descale", "k_descale", "v_descale"))
    )


@dataclass(slots=True)
class GatherOffsets:
    """One batch and one row range, populated only if a layer runs Gather."""

    value: torch.Tensor | None = None


def _kv_offsets(
    cuq: torch.Tensor, seq_lens: torch.Tensor, cache: GatherOffsets | None
) -> torch.Tensor:
    # Replay needs live lengths. Never read or populate a cache during capture.
    if cache is not None and cuq.is_cuda and torch.cuda.is_current_stream_capturing():
        cache = None
    if cache is not None and cache.value is not None:
        return cache.value
    cuk = torch.zeros_like(cuq)
    torch.cumsum(seq_lens, dim=0, out=cuk[1:])
    if cache is not None:
        cache.value = cuk
    return cuk


def run(
    vendor: Callable[..., Any], kwargs: dict[str, Any], layout: str,
    total_k_bound: int | None = None,
    offsets: GatherOffsets | None = None,
) -> Any:
    from vllm._custom_ops import cp_gather_cache

    cuq = kwargs["cu_seqlens_q"]
    batch = cuq.shape[0] - 1
    k, v = kwargs["k"], kwargs["v"]
    if layout == "LBHNC":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    max_k = kwargs["max_seqlen_k"]
    # Vendor varlen may read masked V lanes in its final 256-token tile.
    capacity = (batch - 1) * max_k + ((max_k + 255) // 256) * 256
    if total_k_bound is not None:
        # Tiles start at each row's packed offset, not a multiple of 256.
        # Any row's final tile ends at most 255 tokens past the total.
        capacity = min(capacity, total_k_bound + 255)
    gathered_k = _alloc_gather_buffer(capacity, k.shape[2], k.shape[3], device=k.device, dtype=k.dtype)
    gathered_v = _alloc_gather_buffer(capacity, k.shape[2], k.shape[3], device=k.device, dtype=k.dtype)
    cuk = _kv_offsets(cuq, kwargs["seqused_k"], offsets)
    # Each head slice has a contiguous page/content plane. The official C++
    # helper retains actual page and destination token strides.
    for head in range(k.shape[2]):
        cp_gather_cache(k[:, :, head, :], gathered_k[:, head, :], kwargs["block_table"], cuk, batch)
        cp_gather_cache(v[:, :, head, :], gathered_v[:, head, :], kwargs["block_table"], cuk, batch)
    arguments = dict(kwargs, k=gathered_k, v=gathered_v, cu_seqlens_k=cuk, fa_version=2)
    for name in ("block_table", "seqused_k", "layout"):
        arguments.pop(name, None)
    result = run_dense_varlen(vendor, arguments)
    # The installed public non-paged wrapper may allocate its own output.
    out = kwargs["out"]
    if result.data_ptr() != out.data_ptr():
        out.copy_(result)
    return out
