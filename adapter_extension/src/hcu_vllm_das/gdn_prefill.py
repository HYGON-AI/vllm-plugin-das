# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU GDN prefill FLA backend routing (hcu-aiter -> hcu-boltops -> triton).

Rebinds the three prefill FLA entry points consumed by
``vllm.third_party.flash_linear_attention.ops.chunk.chunk_gated_delta_rule_fwd``:
- ``chunk_gated_delta_rule_fwd_h``
- ``chunk_fwd_o``
- ``recompute_w_u_fwd``

Core retains the official ``ChunkGatedDeltaRule`` pipeline, varlen metadata,
and Triton fallback. All Core and optional vendor ABIs are preflighted before
any alias is published; foreign owners, reentry, and post-fork incomplete state
fail closed.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import importlib
import os
import threading
from types import ModuleType

import torch

from .environment import gdn_prefill_backend
from .gdn_backend import (
    AITER,
    BOLTOPS,
    GdnAbiError,
    TRITON,
    aiter_input_fallback,
    make_aiter_gdn_resolver,
    make_boltops_gdn_resolver,
    make_provider_selector,
    preflight_vendor_abis,
    require_exact_signature,
)

_TARGET_MODULE = "vllm.third_party.flash_linear_attention.ops.chunk"
_CANONICAL_LEAVES = (
    (
        "chunk_gated_delta_rule_fwd_h",
        "vllm.third_party.flash_linear_attention.ops.chunk_delta_h",
    ),
    (
        "chunk_fwd_o",
        "vllm.third_party.flash_linear_attention.ops.chunk_o",
    ),
    (
        "recompute_w_u_fwd",
        "vllm.third_party.flash_linear_attention.ops.wy_fast",
    ),
)
_PREFILL_OPS = tuple(name for name, _ in _CANONICAL_LEAVES)

_lock = threading.Lock()
_installing = False
_failure: str | None = None
_installed: tuple[ModuleType, dict[str, Callable], dict[str, Callable]] | None = None


def _after_fork_child() -> None:
    global _lock, _failure
    _lock = threading.Lock()
    if _installing and _failure is None:
        _failure = (
            "fork inherited unfinished HCU GDN prefill activation; "
            "use a fresh spawned process"
        )


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _use_boltops_fwd_h(k: torch.Tensor, u: torch.Tensor) -> bool:
    """Keep BoltOPs except for the audited official-faster Triton shape."""
    return not (
        k.ndim == 4
        and u.ndim == 4
        and k.dtype == u.dtype == torch.bfloat16
        and k.shape[-2:] == (4, 128)
        and u.shape[-2:] == (12, 128)
    )


def _aiter_fwd_h_unsupported(
    k: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    chunk_size: int,
) -> str | None:
    """Return why aiter's HIP chunk_gated_delta_rule_fwd_h rejects these inputs."""
    if not k.is_cuda or not u.is_cuda:
        return "non-CUDA activations"
    if k.shape[-1] != 128 or u.shape[-1] != 128:
        return "head dims other than K=V=128"
    if chunk_size != 64:
        return "chunk_size other than 64"
    if k.dtype not in (torch.float16, torch.bfloat16):
        return f"{k.dtype} activations"
    if any(x is not None and x.dtype != torch.float32 for x in (g, gk)):
        return "non-fp32 gates"
    if initial_state is not None and initial_state.dtype != torch.float32:
        return f"{initial_state.dtype} initial_state"
    return None


def _aiter_chunk_o_unsupported(
    q: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None,
    chunk_size: int,
) -> str | None:
    """Return why aiter's HIP chunk_fwd_o rejects these inputs."""
    if not q.is_cuda or not v.is_cuda or not h.is_cuda:
        return "non-CUDA activations or state"
    if q.shape[-1] != 128 or v.shape[-1] != 128:
        return "head dims other than K=V=128"
    if chunk_size != 64:
        return "chunk_size other than 64"
    if q.dtype not in (torch.float16, torch.bfloat16) or h.dtype != q.dtype:
        return f"{q.dtype} activations with {h.dtype} state"
    if g is not None and g.dtype != torch.float32:
        return "non-fp32 gates"
    return None


def _output_buffer(v: torch.Tensor, core_attn_out: torch.Tensor | None) -> torch.Tensor:
    if core_attn_out is None:
        return torch.empty_like(v)
    if core_attn_out.numel() < v.numel():
        raise ValueError("core_attn_out is too small for HCU FLA chunk_o")
    return core_attn_out[: v.numel()].view(*v.shape)


def _validate_core_targets(
    chunk: ModuleType,
    importer: Callable[[str], object],
) -> dict[str, Callable]:
    fla_chunk_size = getattr(chunk, "FLA_CHUNK_SIZE", None)
    if not isinstance(fla_chunk_size, int) or fla_chunk_size <= 0:
        raise GdnAbiError(f"{_TARGET_MODULE}.FLA_CHUNK_SIZE is unavailable")

    originals: dict[str, Callable] = {}
    for name, leaf_module_name in _CANONICAL_LEAVES:
        current = getattr(chunk, name, None)
        if not callable(current):
            raise GdnAbiError(f"{_TARGET_MODULE}.{name} is unavailable")
        leaf_module = importer(leaf_module_name)
        canonical = getattr(leaf_module, name, None)
        if current is not canonical:
            raise GdnAbiError(
                f"{_TARGET_MODULE}.{name} already has a foreign owner; "
                "refusing to wrap non-canonical Core leaf"
            )
        originals[name] = current

    require_exact_signature(
        originals["chunk_gated_delta_rule_fwd_h"],
        f"{_TARGET_MODULE}.chunk_gated_delta_rule_fwd_h",
        positional=(
            "k", "w", "u", "g", "gk", "initial_state", "output_final_state",
            "chunk_size", "save_new_value", "cu_seqlens", "chunk_indices",
            "chunk_offsets", "use_exp2",
        ),
        defaults={
            "g": None,
            "gk": None,
            "initial_state": None,
            "output_final_state": False,
            "chunk_size": fla_chunk_size,
            "save_new_value": True,
            "cu_seqlens": None,
            "chunk_indices": None,
            "chunk_offsets": None,
            "use_exp2": False,
        },
    )
    require_exact_signature(
        originals["chunk_fwd_o"],
        f"{_TARGET_MODULE}.chunk_fwd_o",
        positional=(
            "q", "k", "v", "h", "g", "scale", "cu_seqlens",
            "chunk_indices", "chunk_size", "core_attn_out",
        ),
        defaults={
            "g": None,
            "scale": None,
            "cu_seqlens": None,
            "chunk_indices": None,
            "chunk_size": fla_chunk_size,
            "core_attn_out": None,
        },
    )
    require_exact_signature(
        originals["recompute_w_u_fwd"],
        f"{_TARGET_MODULE}.recompute_w_u_fwd",
        positional=(
            "k", "v", "beta", "g_cumsum", "A", "cu_seqlens", "chunk_indices",
        ),
        defaults={"chunk_indices": None},
    )
    return originals


def _build_wrappers(
    chunk: ModuleType,
    originals: dict[str, Callable],
    *,
    aiter_importer: Callable[[str], object],
    boltops_importer: Callable[[str], object],
) -> dict[str, Callable]:
    fla_chunk_size = chunk.FLA_CHUNK_SIZE

    orig_fwd_h = originals["chunk_gated_delta_rule_fwd_h"]
    resolve_boltops_fwd_h = make_boltops_gdn_resolver(
        "chunk_gated_delta_rule_fwd_h", importer=boltops_importer
    )
    select_fwd_h = make_provider_selector(
        "prefill",
        "chunk_gated_delta_rule_fwd_h",
        {
            BOLTOPS: resolve_boltops_fwd_h,
            AITER: make_aiter_gdn_resolver(
                "chunk_gated_delta_rule_fwd_h", importer=aiter_importer
            ),
        },
    )

    @functools.wraps(orig_fwd_h)
    def hcu_chunk_delta_h(
        k,
        w,
        u,
        g=None,
        gk=None,
        initial_state=None,
        output_final_state=False,
        chunk_size=fla_chunk_size,
        save_new_value=True,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        use_exp2=False,
    ):
        provider, kernel = select_fwd_h()
        if provider == AITER:
            reason = _aiter_fwd_h_unsupported(
                k, u, g, gk, initial_state, chunk_size
            )
            if reason is not None:
                provider, kernel = aiter_input_fallback(
                    "prefill",
                    "chunk_gated_delta_rule_fwd_h",
                    reason,
                    resolve_boltops_fwd_h,
                )
        if provider == AITER:
            if chunk_offsets is not None and chunk_offsets.dtype != torch.int64:
                chunk_offsets = chunk_offsets.to(torch.int64)
            return kernel(
                k, w, u, g, gk, initial_state, None, output_final_state,
                chunk_size, save_new_value, cu_seqlens, chunk_indices,
                chunk_offsets, use_exp2, True,
            )
        if provider != BOLTOPS or not k.is_cuda or not _use_boltops_fwd_h(k, u):
            return orig_fwd_h(
                k, w, u, g, gk, initial_state, output_final_state,
                chunk_size, save_new_value, cu_seqlens, chunk_indices,
                chunk_offsets, use_exp2,
            )
        return kernel(
            k,
            w,
            u,
            g=g,
            gk=gk,
            initial_state=initial_state,
            initial_state_indices=None,
            output_final_state=output_final_state,
            inplace_final_state=False,
            chunk_size=chunk_size,
            save_new_value=save_new_value,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_exp2=use_exp2,
            transpose_state_layout=True,
            # Prefill passes already-gathered dense per-sequence states with no
            # cache-pool index tensor; row 0 is a valid sequence state.
            null_state_index=-1,
            kernel_cfg=None,
        )

    orig_chunk_o = originals["chunk_fwd_o"]
    resolve_boltops_chunk_o = make_boltops_gdn_resolver(
        "chunk_fwd_o", importer=boltops_importer
    )
    select_chunk_o = make_provider_selector(
        "prefill",
        "chunk_fwd_o",
        {
            BOLTOPS: resolve_boltops_chunk_o,
            AITER: make_aiter_gdn_resolver("chunk_fwd_o", importer=aiter_importer),
        },
    )

    @functools.wraps(orig_chunk_o)
    def hcu_chunk_o(
        q,
        k,
        v,
        h,
        g=None,
        scale=None,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=fla_chunk_size,
        core_attn_out=None,
    ):
        provider, kernel = select_chunk_o()
        if provider == AITER:
            reason = _aiter_chunk_o_unsupported(q, v, h, g, chunk_size)
            if reason is not None:
                provider, kernel = aiter_input_fallback(
                    "prefill", "chunk_fwd_o", reason, resolve_boltops_chunk_o
                )
        if provider not in (AITER, BOLTOPS) or not q.is_cuda:
            return orig_chunk_o(
                q, k, v, h, g, scale, cu_seqlens, chunk_indices,
                chunk_size, core_attn_out,
            )
        output = kernel(
            q=q,
            k=k,
            v=v,
            h=h,
            g=g,
            g_gamma=None,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            use_exp2=False,
            transpose_state_layout=True,
            kernel_cfg=None,
        )
        if core_attn_out is None:
            return output
        out = _output_buffer(v, core_attn_out)
        out.copy_(output)
        return out

    orig_recompute = originals["recompute_w_u_fwd"]
    select_recompute = make_provider_selector(
        "prefill",
        "recompute_w_u_fwd",
        {
            BOLTOPS: make_boltops_gdn_resolver(
                "recompute_w_u_fwd", importer=boltops_importer
            ),
        },
        unavailable_reasons={
            AITER: (
                "it has no standalone vLLM-compatible entry point; its "
                "recompute kernel is internal to ck_gdn_prefill"
            ),
        },
    )

    @functools.wraps(orig_recompute)
    def hcu_recompute_w_u(
        k,
        v,
        beta,
        g_cumsum,
        A,
        cu_seqlens,
        chunk_indices=None,
    ):
        provider, boltops_kernel = select_recompute()
        if provider != BOLTOPS or not k.is_cuda:
            return orig_recompute(
                k, v, beta, g_cumsum, A, cu_seqlens, chunk_indices
            )
        return boltops_kernel(
            k,
            v,
            beta,
            g_cumsum,
            A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    return {
        "chunk_gated_delta_rule_fwd_h": hcu_chunk_delta_h,
        "chunk_fwd_o": hcu_chunk_o,
        "recompute_w_u_fwd": hcu_recompute_w_u,
    }


def install(
    *,
    importer: Callable[[str], object] = importlib.import_module,
    aiter_importer: Callable[[str], object] | None = None,
    boltops_importer: Callable[[str], object] | None = None,
) -> bool:
    """Preflight ABIs and rebind the three Core prefill FLA symbols once."""
    global _installed, _installing, _failure

    with _lock:
        if _failure is not None:
            raise RuntimeError(_failure)
        if _installing:
            _failure = "recursive HCU GDN prefill activation"
            raise RuntimeError(_failure)
        if _installed is not None:
            check_health()
            return True
        if gdn_prefill_backend() == TRITON:
            return False

        _installing = True
        try:
            vendor_aiter = importer if aiter_importer is None else aiter_importer
            vendor_boltops = importer if boltops_importer is None else boltops_importer
            chunk = importer(_TARGET_MODULE)
            originals = _validate_core_targets(chunk, importer)
            preflight_vendor_abis(
                _PREFILL_OPS,
                aiter_importer=vendor_aiter,
                boltops_importer=vendor_boltops,
            )
            wrappers = _build_wrappers(
                chunk,
                originals,
                aiter_importer=vendor_aiter,
                boltops_importer=vendor_boltops,
            )
            try:
                for name, wrapper in wrappers.items():
                    setattr(chunk, name, wrapper)
            except BaseException as exc:
                _failure = (
                    "partial HCU GDN prefill publication failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise RuntimeError(_failure) from exc
            _installed = (chunk, originals, wrappers)
            return True
        finally:
            _installing = False


def check_owned() -> bool:
    """Report whether all installed prefill rebindings are still owned."""
    if _installed is None:
        return False
    chunk, _, wrappers = _installed
    return all(
        getattr(chunk, name, None) is wrapper
        for name, wrapper in wrappers.items()
    )


def check_health() -> None:
    """Verify prior activation and ownership without repairing."""
    if _failure is not None:
        raise RuntimeError(_failure)
    if _installed is not None and not check_owned():
        raise RuntimeError(
            f"{_TARGET_MODULE} GDN prefill bindings are no longer owned by hcu_vllm_das"
        )


__all__ = ["check_health", "check_owned", "install"]
