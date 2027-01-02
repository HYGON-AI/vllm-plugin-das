# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Whole-prefill CK GDN execution with bounded grouping and cu_seqlens reuse.

Curated from v0.28.1-dev (#679, #891) for vLLM 0.36 Core:
- Invokes ``aiter.ops.ck_gdn.ck_gdn_prefill`` directly across HCU architectures
  (gfx936, gfx938, etc.) when the prefill backend resolves to ``hcu-aiter``.
- Captures canonical CPU sequence bounds on ``GDNAttentionMetadataBuilder`` to
  avoid per-layer D2H syncs while invalidating graph-writable storages.
- Reuses INT64 device ``cu_seqlens`` across layers within the same validated
  builder snapshot and CUDA stream.
- Splits long batches (>32768 tokens) into bounded packed groups while carrying
  per-sequence recurrent state across chunk boundaries.
"""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Callable

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.hcu_vllm_das.gdn_ck_prefill")

_HOST_BOUNDS = "_hcu_ck_prefill_host_bounds"
_GRAPH_WRITABLE = "_hcu_ck_prefill_graph_writable"
_PACKED_CU = "_hcu_ck_packed_cu"
_DEFAULT_GROUP_BLOCK = 32768
_HEAD_DIM = 128

_UNRESOLVED = object()
_ck_kernels: object = _UNRESOLVED


def _reset_kernel_cache() -> None:
    global _ck_kernels
    _ck_kernels = _UNRESOLVED


def _load_ck_kernels():
    """Lazily resolve ``aiter.ops.ck_gdn`` once per process."""
    global _ck_kernels
    if _ck_kernels is not _UNRESOLVED:
        return _ck_kernels
    name = "aiter.ops.ck_gdn"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name is None or not (name == exc.name or name.startswith(exc.name + ".")):
            raise
        _ck_kernels = None
        return None
    except Exception:
        _ck_kernels = None
        return None
    fn = getattr(module, "ck_gdn_prefill", None)
    _ck_kernels = fn if callable(fn) else None
    return _ck_kernels


def _host_bounds(cu: torch.Tensor):
    """Accept only the latest builder snapshot for this tensor and storage."""
    bounds = getattr(cu, _HOST_BOUNDS, None)
    if bounds is not None:
        storage = cu.untyped_storage()
        if (
            not getattr(storage, _GRAPH_WRITABLE, False)
            and getattr(storage, _HOST_BOUNDS, None) is bounds
        ):
            return bounds
    return None


def _invalidate_bounds(cu: torch.Tensor, *, mark_graph_writable: bool = False) -> None:
    storage = cu.untyped_storage()
    if mark_graph_writable:
        setattr(storage, _GRAPH_WRITABLE, True)
    setattr(storage, _HOST_BOUNDS, None)
    if hasattr(cu, _HOST_BOUNDS):
        delattr(cu, _HOST_BOUNDS)
    if hasattr(cu, _PACKED_CU):
        delattr(cu, _PACKED_CU)


def _valid_bounds(bounds, count: int, tokens: int) -> bool:
    """CK cannot consume empty or padded rows; fall back cleanly when invalid."""
    return (
        count >= 2
        and isinstance(bounds, (tuple, list))
        and len(bounds) == count
        and all(type(value) is int for value in bounds)
        and bounds[0] == 0
        and bounds[-1] == tokens
        and all(0 <= lo < hi <= tokens for lo, hi in zip(bounds, bounds[1:]))
    )


def _packed_cu(cu: torch.Tensor, snapshot) -> torch.Tensor:
    """Reuse INT64 cu_seqlens within one validated builder snapshot and stream."""
    if cu.dtype == torch.int64:
        return cu
    stream = torch.cuda.current_stream(cu.device).cuda_stream if cu.is_cuda else 0
    if snapshot is not None:
        cached = getattr(cu, _PACKED_CU, None)
        if cached is not None and cached[0] is snapshot and cached[1] == stream:
            return cached[2]
    packed = cu.to(dtype=torch.int64)
    if snapshot is not None:
        setattr(cu, _PACKED_CU, (snapshot, stream, packed))
    return packed


def plan_groups(
    boundaries: tuple[int, ...] | list[int],
    block: int = _DEFAULT_GROUP_BLOCK,
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Partition sequences into bounded groups of at most ``block`` tokens."""
    assert block > 0 and block % 64 == 0
    assert len(boundaries) >= 2 and boundaries[0] == 0
    assert all(b > a for a, b in zip(boundaries, boundaries[1:]))
    groups: list[tuple[tuple[int, int, int], ...]] = []
    current: list[tuple[int, int, int]] = []
    tokens = 0
    for sequence, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        for start in range(lo, hi, block):
            end = min(start + block, hi)
            if current and tokens + (end - start) > block:
                groups.append(tuple(current))
                current, tokens = [], 0
            assert not current or current[-1][0] != sequence
            current.append((sequence, start, end))
            tokens += end - start
    if current:
        groups.append(tuple(current))
    return tuple(groups)


def grouped_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    boundaries: tuple[int, ...] | list[int],
    kernel: Callable,
    flags: dict[str, object],
    block: int = _DEFAULT_GROUP_BLOCK,
    *,
    packed_cu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute bounded CK GDN prefill groups while carrying long-sequence state."""
    tokens = q.shape[1]
    h_v = v.shape[2]
    scale = _HEAD_DIM ** -0.5
    if tokens <= block:
        cu = packed_cu
        if cu is None and len(boundaries) > 2:
            cu = torch.tensor(boundaries, dtype=torch.int64, device=q.device)
        return kernel(
            q[0],
            k[0],
            v[0],
            g[0],
            beta[0],
            None,
            initial_state=initial_state,
            cu_seqlens=cu,
            scale=scale,
            **flags,
        )

    output = torch.empty_like(v[0])
    final = torch.empty(
        (len(boundaries) - 1, h_v, _HEAD_DIM, _HEAD_DIM),
        dtype=torch.float32,
        device=q.device,
    )
    carry: torch.Tensor | None = None
    carry_sequence: int | None = None
    for group in plan_groups(boundaries, block):
        first, start, _ = group[0]
        last, _, end = group[-1]
        assert len(group) == last - first + 1
        state = initial_state[first : last + 1] if initial_state is not None else None
        if carry is not None:
            assert carry_sequence == first
            if len(group) == 1:
                state = carry
            elif state is None:
                state = carry.new_empty((len(group), *carry.shape[1:]))
                state[:1].copy_(carry)
                state[1:].zero_()
            else:
                state = torch.cat((carry, state[1:]), dim=0)
            del carry
        cu = (
            torch.tensor(
                [0] + [hi - start for _, _, hi in group],
                dtype=torch.int64,
                device=q.device,
            )
            if len(group) > 1
            else None
        )
        part, states = kernel(
            q[0, start:end],
            k[0, start:end],
            v[0, start:end],
            g[0, start:end],
            beta[0, start:end],
            None,
            initial_state=state,
            cu_seqlens=cu,
            scale=scale,
            **flags,
        )
        output[start:end].copy_(part)
        final[first : last + 1].copy_(states)
        carry = states[-1:] if end < boundaries[last + 1] else None
        carry_sequence = last if carry is not None else None
        del part, states, state
    return output, final


def build_cpu_metadata_wrapper(
    builder_cls: type,
    enabled_fn: Callable[[], bool],
):
    """Build an idempotent wrapper capturing CPU prefill bounds on GDN builder."""
    original = getattr(builder_cls, "_build_chunk_metadata", None)
    if not inspect.isfunction(original):
        return None
    if getattr(original, "_hcu_ck_cpu_metadata", False):
        return original
    try:
        params = tuple(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        return None
    if params != (
        "self",
        "prefill_query_start_loc",
        "prefill_query_start_loc_cpu",
        "device",
    ):
        return None

    @functools.wraps(original)
    def build(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
        storage = prefill_query_start_loc.untyped_storage()
        setattr(storage, _HOST_BOUNDS, None)
        bounds = (
            tuple(prefill_query_start_loc_cpu.tolist())
            if enabled_fn()
            and not getattr(storage, _GRAPH_WRITABLE, False)
            and isinstance(prefill_query_start_loc_cpu, torch.Tensor)
            and prefill_query_start_loc_cpu.device.type == "cpu"
            and prefill_query_start_loc_cpu.dtype in (torch.int32, torch.int64)
            else None
        )
        result = original(
            self, prefill_query_start_loc, prefill_query_start_loc_cpu, device
        )
        if bounds is not None:
            setattr(storage, _HOST_BOUNDS, bounds)
            setattr(prefill_query_start_loc, _HOST_BOUNDS, bounds)
        else:
            if hasattr(prefill_query_start_loc, _HOST_BOUNDS):
                delattr(prefill_query_start_loc, _HOST_BOUNDS)
            if hasattr(prefill_query_start_loc, _PACKED_CU):
                delattr(prefill_query_start_loc, _PACKED_CU)
        return result

    build._hcu_ck_cpu_metadata = True  # type: ignore[attr-defined]
    return build


def _supported_tensors(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    core_attn_out,
) -> bool:
    if core_attn_out is not None:
        return False
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and isinstance(g, torch.Tensor)
        and isinstance(beta, torch.Tensor)
        and isinstance(cu_seqlens, torch.Tensor)
    ):
        return False
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[1] <= 0:
        return False
    tokens = q.shape[1]
    h_qk = q.shape[2]
    h_v = v.shape[2]
    if (
        q.shape[3] != _HEAD_DIM
        or k.shape != q.shape
        or v.shape != (1, tokens, h_v, _HEAD_DIM)
        or h_qk <= 0
        or h_v <= 0
        or h_v % h_qk != 0
        or not (1 <= (h_v // h_qk) <= 4)
    ):
        return False
    if g.shape != (1, tokens, h_v) or beta.shape != (1, tokens, h_v):
        return False
    if any(
        not t.is_cuda or t.device != q.device or not t.is_contiguous()
        for t in (q, k, v, g, beta)
    ):
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if g.dtype != torch.float32 or beta.dtype != torch.float32:
        return False
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 2
        or not cu_seqlens.is_contiguous()
        or cu_seqlens.device != q.device
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if initial_state is not None and not (
        isinstance(initial_state, torch.Tensor)
        and initial_state.shape == (cu_seqlens.numel() - 1, h_v, _HEAD_DIM, _HEAD_DIM)
        and initial_state.device == q.device
        and initial_state.dtype == torch.float32
        and initial_state.is_contiguous()
    ):
        return False
    if q.device.index != torch.cuda.current_device():
        return False
    return True


def try_ck_prefill(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    output_final_state: bool,
    cu_seqlens=None,
    *,
    use_qk_l2norm_in_kernel: bool = True,
    core_attn_out=None,
    block: int = _DEFAULT_GROUP_BLOCK,
    kernel_loader: Callable | None = None,
):
    """Run whole-prefill CK GDN when eligible, or return ``None`` to fall back."""
    if torch.compiler.is_compiling():
        return None
    if isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.is_cuda:
        if torch.cuda.is_current_stream_capturing():
            _invalidate_bounds(cu_seqlens, mark_graph_writable=True)
            return None
    if not _supported_tensors(q, k, v, g, beta, initial_state, cu_seqlens, core_attn_out):
        if isinstance(cu_seqlens, torch.Tensor) and hasattr(cu_seqlens, _HOST_BOUNDS):
            _invalidate_bounds(cu_seqlens)
        return None

    host_bounds = _host_bounds(cu_seqlens)
    boundaries = host_bounds if host_bounds is not None else cu_seqlens.cpu().tolist()
    if not _valid_bounds(boundaries, cu_seqlens.numel(), q.shape[1]):
        return None

    kernel = kernel_loader() if kernel_loader is not None else _load_ck_kernels()
    if kernel is None:
        return None

    flags = dict(
        use_g=True,
        use_exp2=False,
        transpose_state=True,
        qk_l2norm=bool(use_qk_l2norm_in_kernel),
        output_final_state=True,
    )
    packed = (
        _packed_cu(cu_seqlens, host_bounds)
        if q.shape[1] <= block and len(boundaries) > 2
        else None
    )
    out, final = grouped_prefill(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        boundaries,
        kernel,
        flags,
        block=block,
        packed_cu=packed,
    )
    if not output_final_state:
        final = None
    logger.info_once(
        "HCU CK GDN whole-prefill active (grouped block=%d, reused cu_seqlens=%s)",
        block,
        packed is not None and host_bounds is not None,
    )
    return out.unsqueeze(0), final


__all__ = [
    "build_cpu_metadata_wrapper",
    "grouped_prefill",
    "plan_groups",
    "try_ck_prefill",
]
