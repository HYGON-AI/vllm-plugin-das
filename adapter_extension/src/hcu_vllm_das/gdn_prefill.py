# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU GDN prefill FLA backend routing (hcu-aiter -> hcu-boltops -> triton).

Rebinds the three prefill FLA entry points consumed by
``vllm.third_party.flash_linear_attention.ops.chunk.chunk_gated_delta_rule_fwd``:
- ``chunk_gated_delta_rule_fwd_h``
- ``chunk_fwd_o``
- ``recompute_w_u_fwd``

Core retains the official ``ChunkGatedDeltaRule`` pipeline, varlen metadata,
and Triton fallback. Core bindings are checked before publication. Vendor
admission waits for the effective model selection when Core config is not
available at activation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import functools
import importlib
import os
import sys
import threading
from types import ModuleType

import torch

from .environment import gdn_master_enabled, gdn_prefill_backend
from .gdn_backend import (
    AITER,
    BOLTOPS,
    GdnAbiError,
    TRITON,
    aiter_input_fallback,
    make_provider_selector,
    make_stage_resolvers,
    prefill_triton_override,
    record_prefill_config,
    requested_backend,
    require_exact_signature,
    resolve_stage_compile_identity,
    upstream_prefill_requests_triton,
)
from .gdn_installation import installation

_TARGET_MODULE = "vllm.third_party.flash_linear_attention.ops.chunk"
_CHUNK_OP_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_CUSTOM_OP_MODULE = "vllm.model_executor.custom_op"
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

_lock = threading.RLock()
_installing = False
_failure: str | None = None
_installed: tuple[
    ModuleType | None,
    dict[str, Callable],
    dict[str, Callable],
    tuple[ModuleType, type, type] | None,
    tuple[ModuleType, Callable],
] | None = None
_plan_state: tuple[dict[str, dict[str, Callable]], dict[str, str]] | None = None


def _after_fork_child() -> None:
    global _lock, _failure
    _lock = threading.RLock()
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
            "chunk_offsets", "use_exp2", "checkpoint_state", "checkpoint_offsets",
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
            "checkpoint_state": None,
            "checkpoint_offsets": None,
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
    resolvers_by_op: dict[str, dict[str, Callable]],
) -> tuple[dict[str, Callable], tuple[Callable, ...]]:
    fla_chunk_size = chunk.FLA_CHUNK_SIZE

    orig_fwd_h = originals["chunk_gated_delta_rule_fwd_h"]
    fwd_h_resolvers = resolvers_by_op["chunk_gated_delta_rule_fwd_h"]
    select_fwd_h = make_provider_selector(
        "prefill",
        "chunk_gated_delta_rule_fwd_h",
        fwd_h_resolvers,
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
        checkpoint_state=None,
        checkpoint_offsets=None,
    ):
        # Core owns checkpoint writes and validation, including incomplete pairs.
        # Never drop either tensor when calling a vendor with an older ABI.
        if checkpoint_state is not None or checkpoint_offsets is not None:
            return orig_fwd_h(
                k, w, u, g, gk, initial_state, output_final_state,
                chunk_size, save_new_value, cu_seqlens, chunk_indices,
                chunk_offsets, use_exp2, checkpoint_state=checkpoint_state,
                checkpoint_offsets=checkpoint_offsets,
            )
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
                    fwd_h_resolvers[BOLTOPS],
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
    chunk_o_resolvers = resolvers_by_op["chunk_fwd_o"]
    select_chunk_o = make_provider_selector(
        "prefill",
        "chunk_fwd_o",
        chunk_o_resolvers,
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
                    "prefill", "chunk_fwd_o", reason, chunk_o_resolvers[BOLTOPS]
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
        resolvers_by_op["recompute_w_u_fwd"],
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

    selectors = (select_fwd_h, select_chunk_o, select_recompute)
    return (
        {
            "chunk_gated_delta_rule_fwd_h": hcu_chunk_delta_h,
            "chunk_fwd_o": hcu_chunk_o,
            "recompute_w_u_fwd": hcu_recompute_w_u,
        },
        selectors,
    )


def _admit_model(vllm_config: object | None) -> bool:
    return record_prefill_config(
        vllm_config, preflight=compile_identity if _plan_state is not None else None
    )


def _prepare_prefill_resolver(
    importer: Callable[[str], object],
) -> tuple[ModuleType, Callable]:
    """Validate and build the Core prefill frontend resolver wrapper."""
    qwen_mod = importer(_CHUNK_OP_MODULE)
    official_resolver = getattr(qwen_mod, "_resolve_gdn_prefill_backend", None)
    if not callable(official_resolver):
        raise GdnAbiError(
            f"{_CHUNK_OP_MODULE}._resolve_gdn_prefill_backend is unavailable"
        )
    if getattr(official_resolver, "_hcu_gdn_prefill_resolver", False):
        return qwen_mod, official_resolver

    @functools.wraps(official_resolver)
    def hcu_resolve_gdn_prefill_backend(vllm_config):
        _admit_model(vllm_config)
        if gdn_master_enabled():
            # Pin Core's prefill frontend to FLA ('triton' in Core's resolver)
            # for both HCU providers and explicit VLLM_HCU_GDN_PREFILL_BACKEND=triton,
            # so Core's alternate ROCm AITER FlyDSL frontend cannot bypass either.
            additional = getattr(vllm_config, "additional_config", None)
            raw = (
                additional.get("gdn_prefill_backend", "auto")
                if isinstance(additional, Mapping)
                else "auto"
            )
            return str(raw).strip().lower(), TRITON
        return official_resolver(vllm_config)

    hcu_resolve_gdn_prefill_backend._hcu_gdn_prefill_resolver = True  # type: ignore[attr-defined]
    return qwen_mod, hcu_resolve_gdn_prefill_backend



_CHUNK_PARAM_NAMES = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "initial_state",
    "output_final_state",
    "cu_seqlens",
    "chunk_indices",
    "chunk_offsets",
    "use_qk_l2norm_in_kernel",
    "core_attn_out",
    "aiter_prefill_metadata",
)


def _maybe_run_ck_prefill(args, kwargs):
    """Dispatch real Core 0.36 ChunkGatedDeltaRule prefill tensors to CK GDN."""
    if len(args) > len(_CHUNK_PARAM_NAMES):
        return None
    bound = dict(zip(_CHUNK_PARAM_NAMES, args))
    for key, value in kwargs.items():
        if key not in _CHUNK_PARAM_NAMES or key in bound:
            return None
        bound[key] = value
    if any(req not in bound for req in ("q", "k", "v", "g", "beta", "initial_state", "output_final_state")):
        return None
    q = bound["q"]
    if not isinstance(q, torch.Tensor) or not q.is_cuda:
        return None
    from .gdn_ck_prefill import try_ck_prefill

    return try_ck_prefill(
        q,
        bound["k"],
        bound["v"],
        bound["g"],
        bound["beta"],
        bound["initial_state"],
        bool(bound["output_final_state"]),
        cu_seqlens=bound.get("cu_seqlens"),
        use_qk_l2norm_in_kernel=bool(bound.get("use_qk_l2norm_in_kernel", True)),
        core_attn_out=bound.get("core_attn_out"),
    )


def _install_ck_cpu_metadata(importer, plan) -> None:
    try:
        gdn_attn_mod = importer("vllm.v1.attention.backends.gdn_attn")
    except Exception:
        return
    builder = getattr(gdn_attn_mod, "GDNAttentionMetadataBuilder", None)
    if not isinstance(builder, type):
        return
    from .gdn_ck_prefill import build_cpu_metadata_wrapper

    wrapper = build_cpu_metadata_wrapper(
        builder,
        lambda: gdn_master_enabled() and requested_backend("prefill") == AITER,
    )
    if wrapper is not None and getattr(builder, "_build_chunk_metadata", None) is not wrapper:
        plan.bind(builder, "_build_chunk_metadata", wrapper)


def _prepare_chunk_op_oot(
    qwen_mod: ModuleType,
    importer: Callable[[str], object],
) -> tuple[ModuleType, type, type | None]:
    """Validate ChunkGatedDeltaRule OOT slot before publishing anything."""
    custom_op_mod = importer(_CUSTOM_OP_MODULE)
    chunk_op_cls = getattr(qwen_mod, "ChunkGatedDeltaRule", None)
    if not isinstance(chunk_op_cls, type) or not callable(
        getattr(chunk_op_cls, "register_oot", None)
    ):
        raise GdnAbiError(
            f"{_CHUNK_OP_MODULE}.ChunkGatedDeltaRule.register_oot is unavailable"
        )
    core_registry = getattr(custom_op_mod, "op_registry", None)
    if (not isinstance(core_registry, dict)
            or core_registry.get("chunk_gated_delta_rule") is not chunk_op_cls):
        raise GdnAbiError("ChunkGatedDeltaRule has a foreign Core owner")
    registry_oot = getattr(custom_op_mod, "op_registry_oot", None)
    if not isinstance(registry_oot, dict):
        raise GdnAbiError(f"{_CUSTOM_OP_MODULE}.op_registry_oot is unavailable")
    existing = registry_oot.get("ChunkGatedDeltaRule")
    if "ChunkGatedDeltaRule" in registry_oot and (
        not isinstance(existing, type) or not issubclass(existing, chunk_op_cls)
        or not getattr(existing, "_hcu_gdn_prefill_owner", False)
    ):
        raise GdnAbiError(
            "ChunkGatedDeltaRule OOT slot is already owned by a foreign class: "
            f"{existing!r}"
        )
    if existing is not None:
        return custom_op_mod, existing, None

    class HcuChunkGatedDeltaRule(chunk_op_cls):  # type: ignore[misc,valid-type]
        _hcu_gdn_prefill_owner = True

        def __init__(self) -> None:
            super().__init__()
            vllm_config = None
            try:
                from vllm.config import get_current_vllm_config_or_none

                vllm_config = get_current_vllm_config_or_none()
            except Exception:
                vllm_config = None
            self._hcu_force_triton = _admit_model(vllm_config)

        def forward_native(self, *args, **kwargs):
            with prefill_triton_override(self._hcu_force_triton):
                if (
                    not self._hcu_force_triton
                    and gdn_master_enabled()
                    and requested_backend("prefill") == AITER
                    and not torch.compiler.is_compiling()
                ):
                    result = _maybe_run_ck_prefill(args, kwargs)
                    if result is not None:
                        return result
                return super().forward_native(*args, **kwargs)

    return custom_op_mod, HcuChunkGatedDeltaRule, chunk_op_cls


def compile_identity() -> str:
    """Return the frozen per-op provider/source compile identity for prefill."""
    requested = requested_backend("prefill")
    if _plan_state is not None:
        resolvers_by_op, frozen = _plan_state
        cached = frozen.get(requested)
        if cached is not None:
            return cached
        identity = resolve_stage_compile_identity(
            "prefill", _PREFILL_OPS, resolvers_by_op
        )
        frozen[requested] = identity
        return identity
    return resolve_stage_compile_identity(
        "prefill", _PREFILL_OPS, make_stage_resolvers(_PREFILL_OPS)
    )


def install(
    *,
    importer: Callable[[str], object] = importlib.import_module,
    aiter_importer: Callable[[str], object] | None = None,
    boltops_importer: Callable[[str], object] | None = None,
    transaction=None,
) -> bool:
    """Prepare Core and vendor bindings for a standalone or joint install."""
    stage = sys.modules[__name__]
    with installation(transaction) as plan:
        if not plan.prepare(stage, "GDN prefill"):
            return True
        if not gdn_master_enabled():
            return False

        backend = gdn_prefill_backend()
        qwen_mod, resolver_wrapper = _prepare_prefill_resolver(importer)
        resolver_state = (qwen_mod, resolver_wrapper)
        plan.bind(qwen_mod, "_resolve_gdn_prefill_backend", resolver_wrapper)
        if backend == TRITON:
            plan.bind(stage, "_installed", (None, {}, {}, None, resolver_state))
            return True

        chunk = importer(_TARGET_MODULE)
        originals = _validate_core_targets(chunk, importer)
        custom_op, oot_cls, register_target = _prepare_chunk_op_oot(qwen_mod, importer)
        resolvers = make_stage_resolvers(
            _PREFILL_OPS,
            aiter_importer=importer if aiter_importer is None else aiter_importer,
            boltops_importer=importer if boltops_importer is None else boltops_importer,
        )
        wrappers, selectors = _build_wrappers(chunk, originals, resolvers)
        frozen = {}
        force_triton = upstream_prefill_requests_triton(transaction=plan)
        if force_triton is not None:
            with prefill_triton_override(force_triton):
                requested = requested_backend("prefill")
                frozen[requested] = resolve_stage_compile_identity(
                    "prefill", _PREFILL_OPS, resolvers
                )
                for selector in selectors:
                    selector()
        _install_ck_cpu_metadata(importer, plan)
        if register_target is not None:
            plan.register(custom_op.op_registry_oot, register_target, oot_cls)
        for name, wrapper in wrappers.items():
            plan.bind(chunk, name, wrapper)
        oot_state = (custom_op, oot_cls, qwen_mod.ChunkGatedDeltaRule)
        plan.bind(stage, "_plan_state", (resolvers, frozen))
        plan.bind(stage, "_installed", (chunk, originals, wrappers, oot_state, resolver_state))
        return True


def check_owned() -> bool:
    """Report whether all installed prefill rebindings are still owned."""
    if _installed is None:
        return False
    chunk, _, wrappers, oot_state, resolver_state = _installed
    qwen_mod, resolver_wrapper = resolver_state
    if getattr(qwen_mod, "_resolve_gdn_prefill_backend", None) is not resolver_wrapper:
        return False
    if chunk is not None and not all(
        getattr(chunk, name, None) is wrapper
        for name, wrapper in wrappers.items()
    ):
        return False
    if oot_state is not None:
        custom_op_mod, oot_cls, target = oot_state
        core_registry = getattr(custom_op_mod, "op_registry", None)
        if (getattr(qwen_mod, "ChunkGatedDeltaRule", None) is not target
                or not isinstance(core_registry, dict)
                or core_registry.get("chunk_gated_delta_rule") is not target):
            return False
        registry_oot = getattr(custom_op_mod, "op_registry_oot", None)
        if not isinstance(registry_oot, dict) or (
            registry_oot.get("ChunkGatedDeltaRule") is not oot_cls
        ):
            return False
    return True


def check_health() -> None:
    """Verify prior activation and ownership without repairing."""
    if _failure is not None:
        raise RuntimeError(_failure)
    if _installed is not None and not check_owned():
        raise RuntimeError(
            f"{_TARGET_MODULE} GDN prefill bindings are no longer owned by hcu_vllm_das"
        )


__all__ = ["check_health", "check_owned", "compile_identity", "install"]
