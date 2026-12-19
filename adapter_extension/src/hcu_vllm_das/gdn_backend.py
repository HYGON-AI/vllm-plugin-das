# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared backend selection, fallback chain, and ABI preflight for HCU GDN.

Supports ``triton`` (vLLM official FLA), ``hcu-boltops``, and ``hcu-aiter``.
The default for both prefill and decode is ``hcu-aiter``, with the explicit
fallback chain ``hcu-aiter -> hcu-boltops -> triton`` (and
``hcu-boltops -> triton``) whenever an optional provider package or kernel
attribute is absent or does not support a specific call's input contract.

An installed provider whose callable signature drifts from the audited
contract raises ``GdnAbiError`` instead of silently falling back.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import logging
import os
import sys
from typing import Literal

logger = logging.getLogger("vllm.hcu_vllm_das.gdn_backend")

Stage = Literal["prefill", "decode"]
Resolver = Callable[[], Callable | None]

TRITON = "triton"
BOLTOPS = "hcu-boltops"
AITER = "hcu-aiter"
BACKENDS = (TRITON, BOLTOPS, AITER)
DEFAULT_BACKEND = AITER
FALLBACK_CHAINS: Mapping[str, tuple[str, ...]] = {
    TRITON: (TRITON,),
    BOLTOPS: (BOLTOPS, TRITON),
    AITER: (AITER, BOLTOPS, TRITON),
}
_LEGACY_ENV = "VLLM_HCU_USE_CUSTOM_AITER_FLA"
_UPSTREAM_AUTO = "auto"

_AITER_MODULE = "aiter.ops.fla"
_AITER_AUDITED_VERSION = "0.1.8"
_BOLTOPS_MODULE = "boltops.fla.gdn"
_BOLTOPS_AUDITED_VERSION = "0.1.0"

_warned_messages: set[str] = set()
_logged_info_messages: set[str] = set()


class GdnAbiError(RuntimeError):
    """Raised when a Core target or installed vendor GDN ABI drifts."""


def _warn_once(message: str, *args: object) -> None:
    rendered = message % args if args else message
    if rendered not in _warned_messages:
        _warned_messages.add(rendered)
        logger.warning("%s", rendered)


def _info_once(message: str, *args: object) -> None:
    rendered = message % args if args else message
    if rendered not in _logged_info_messages:
        _logged_info_messages.add(rendered)
        logger.info("%s", rendered)


def require_exact_signature(
    function: Callable,
    target: str,
    *,
    positional: tuple[str, ...],
    defaults: Mapping[str, object] | None = None,
    optional_tail: Mapping[str, object] | None = None,
) -> None:
    """Validate the audited positional-or-keyword ABI without invoking code."""
    implementations = (function, getattr(function, "__call__", None))
    if any(check(implementation) for implementation in implementations for check in (
        inspect.iscoroutinefunction, inspect.isasyncgenfunction, inspect.isgeneratorfunction,
    )):
        raise GdnAbiError(f"target {target} must be synchronous")
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as exc:
        raise GdnAbiError(f"cannot inspect required target {target}") from exc

    params = list(signature.parameters.values())
    expected_defaults = dict(defaults or {})
    if optional_tail and len(params) > len(positional):
        positional = (*positional, *optional_tail)
        expected_defaults.update(optional_tail)
    if tuple(param.name for param in params) != positional:
        raise GdnAbiError(
            f"target {target} has incompatible parameters "
            f"{tuple(param.name for param in params)!r}; expected {positional!r}"
        )
    for param in params:
        # GDN wrappers mix positional and keyword calls, so matching names and
        # defaults alone cannot make a positional-only provider compatible.
        if param.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
            raise GdnAbiError(
                f"target {target} parameter {param.name!r} has unsupported kind "
                f"{param.kind}"
            )
        if param.name in expected_defaults:
            expected = expected_defaults[param.name]
            if type(param.default) is not type(expected) or param.default != expected:
                raise GdnAbiError(
                    f"target {target} parameter {param.name!r} default is "
                    f"{param.default!r}; expected {expected_defaults[param.name]!r}"
                )
        elif param.default is not inspect.Parameter.empty:
            raise GdnAbiError(
                f"target {target} parameter {param.name!r} unexpectedly has "
                f"default {param.default!r}"
            )


_AITER_CHECKPOINT_TAIL = {
    "checkpoint_state": None,
    "checkpoint_offsets": None,
    "checkpoint_state_indices": None,
    "null_state_index": -1,
}


# name -> (attribute, positional parameters, defaults)
_AITER_CONTRACTS: dict[str, tuple[str, tuple[str, ...], dict[str, object]]] = {
    "chunk_gated_delta_rule_fwd_h": (
        "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64",
        (
            "k", "w", "u", "g", "gk", "initial_state",
            "initial_state_indices", "output_final_state", "chunk_size",
            "save_new_value", "cu_seqlens", "chunk_indices",
            "chunk_offsets", "use_exp2", "transpose_state_layout",
            "kernel_cfg",
        ),
        {
            "g": None,
            "gk": None,
            "initial_state": None,
            "initial_state_indices": None,
            "output_final_state": True,
            "chunk_size": 64,
            "save_new_value": True,
            "cu_seqlens": None,
            "chunk_indices": None,
            "chunk_offsets": None,
            "use_exp2": False,
            "transpose_state_layout": True,
            "kernel_cfg": None,
        },
    ),
    "chunk_fwd_o": (
        "chunk_fwd_o_vllm_hip_blockdim64",
        (
            "q", "k", "v", "h", "g", "g_gamma", "scale", "cu_seqlens",
            "chunk_size", "chunk_indices", "use_exp2",
            "transpose_state_layout", "kernel_cfg",
        ),
        {
            "g": None,
            "g_gamma": None,
            "scale": None,
            "cu_seqlens": None,
            "chunk_size": 64,
            "chunk_indices": None,
            "use_exp2": False,
            "transpose_state_layout": True,
            "kernel_cfg": None,
        },
    ),
    "fused_sigmoid_gating_delta_rule_update": (
        "vllm_fused_sigmoid_gating_delta_rule_update",
        (
            "A_log", "a", "b", "dt_bias", "q", "k", "v", "beta",
            "threshold", "scale", "initial_state", "inplace_final_state",
            "cu_seqlens", "ssm_state_indices", "num_accepted_tokens",
            "use_qk_l2norm_in_kernel", "is_kda",
        ),
        {
            "beta": 1.0,
            "threshold": 20.0,
            "scale": None,
            "initial_state": None,
            "inplace_final_state": True,
            "cu_seqlens": None,
            "ssm_state_indices": None,
            "num_accepted_tokens": None,
            "use_qk_l2norm_in_kernel": False,
            "is_kda": False,
        },
    ),
    "fused_recurrent_gated_delta_rule_packed_decode": (
        "aiter_fused_recurrent_gated_delta_rule_packed_decode",
        (
            "mixed_qkv", "a", "b", "A_log", "dt_bias", "scale",
            "initial_state", "out", "ssm_state_indices",
            "use_qk_l2norm_in_kernel", "kernel_cfg",
        ),
        {"use_qk_l2norm_in_kernel": False, "kernel_cfg": None},
    ),
}

_BOLTOPS_CONTRACTS: dict[str, tuple[tuple[str, ...], dict[str, object]]] = {
    "chunk_gated_delta_rule_fwd_h": (
        (
            "k", "w", "u", "g", "gk", "initial_state",
            "initial_state_indices", "output_final_state",
            "inplace_final_state", "chunk_size", "save_new_value",
            "cu_seqlens", "chunk_indices", "use_exp2",
            "transpose_state_layout", "null_state_index", "kernel_cfg",
        ),
        {
            "g": None,
            "gk": None,
            "initial_state": None,
            "initial_state_indices": None,
            "output_final_state": True,
            "inplace_final_state": False,
            "chunk_size": 64,
            "save_new_value": True,
            "cu_seqlens": None,
            "chunk_indices": None,
            "use_exp2": False,
            "transpose_state_layout": True,
            "null_state_index": -1,
            "kernel_cfg": None,
        },
    ),
    "chunk_fwd_o": (
        (
            "q", "k", "v", "h", "g", "g_gamma", "scale",
            "cu_seqlens", "chunk_size", "chunk_indices", "use_exp2",
            "transpose_state_layout", "kernel_cfg",
        ),
        {
            "g": None,
            "g_gamma": None,
            "scale": None,
            "cu_seqlens": None,
            "chunk_size": 64,
            "chunk_indices": None,
            "use_exp2": False,
            "transpose_state_layout": False,
            "kernel_cfg": None,
        },
    ),
    "recompute_w_u_fwd": (
        (
            "k", "v", "beta", "g_cumsum", "A", "cu_seqlens",
            "chunk_indices",
        ),
        {"cu_seqlens": None, "chunk_indices": None},
    ),
    "fused_sigmoid_gating_delta_rule_update": (
        (
            "A_log", "a", "b", "dt_bias", "q", "k", "v", "beta",
            "threshold", "scale", "initial_state", "inplace_final_state",
            "cu_seqlens", "ssm_state_indices", "num_accepted_tokens",
            "use_qk_l2norm_in_kernel", "is_kda", "null_state_index",
            "kernel_cfg",
        ),
        {
            "beta": 1.0,
            "threshold": 20.0,
            "scale": None,
            "initial_state": None,
            "inplace_final_state": True,
            "cu_seqlens": None,
            "ssm_state_indices": None,
            "num_accepted_tokens": None,
            "use_qk_l2norm_in_kernel": False,
            "is_kda": False,
            "null_state_index": 0,
            "kernel_cfg": None,
        },
    ),
    "fused_recurrent_gated_delta_rule_packed_decode": (
        (
            "mixed_qkv", "a", "b", "A_log", "dt_bias", "scale",
            "initial_state", "out", "ssm_state_indices",
            "use_qk_l2norm_in_kernel", "null_state_index", "kernel_cfg",
        ),
        {
            "use_qk_l2norm_in_kernel": False,
            "null_state_index": -1,
            "kernel_cfg": None,
        },
    ),
}


def matches_aiter_checkpoint_signature(kernel: object) -> bool:
    """Checkpoint export uses named arguments and requires the full PR #41 ABI."""
    if not callable(kernel):
        return False
    attribute, positional, defaults = _AITER_CONTRACTS["chunk_gated_delta_rule_fwd_h"]
    try:
        require_exact_signature(
            kernel,
            attribute,
            positional=(*positional, *_AITER_CHECKPOINT_TAIL),
            defaults={**defaults, **_AITER_CHECKPOINT_TAIL},
        )
    except GdnAbiError:
        return False
    return True


def make_aiter_gdn_resolver(
    name: str,
    importer: Callable[[str], object] = importlib.import_module,
) -> Resolver:
    """Build a lazy resolver for an audited optional aiter HIP GDN kernel."""
    attribute, positional, defaults = _AITER_CONTRACTS[name]
    resolved = False
    kernel: Callable | None = None

    def resolve() -> Callable | None:
        nonlocal kernel, resolved
        if resolved:
            return kernel
        try:
            module = importer(_AITER_MODULE)
        except ModuleNotFoundError as exc:
            if exc.name not in {"aiter", "aiter.ops", _AITER_MODULE}:
                raise
            resolved = True
            return None

        candidate = getattr(module, attribute, None)
        if candidate is None:
            resolved = True
            return None
        if not callable(candidate):
            raise GdnAbiError(
                f"optional {_AITER_MODULE}.{attribute} exists but is not callable"
            )
        require_exact_signature(
            candidate,
            f"{_AITER_MODULE}.{attribute} (audited aiter {_AITER_AUDITED_VERSION})",
            positional=positional,
            defaults=defaults,
            optional_tail=(
                _AITER_CHECKPOINT_TAIL if name == "chunk_gated_delta_rule_fwd_h" else None
            ),
        )
        kernel = candidate
        resolved = True
        return kernel

    return resolve


def _bolt_import_scope(importer: Callable[[str], object]):
    # GDN preflight is the first BoltOps consumer on gfx936, before INT8
    # registration. Do not let unverified modules enter the import cache.
    if importer is not importlib.import_module:
        return nullcontext()

    from .environment import gdn_master_enabled

    if not gdn_master_enabled():
        return nullcontext()

    from hcu_adapter.bridges.vllm import detect_hcu

    device = detect_hcu()
    if not device.detected or device.architecture != "gfx936":
        return nullcontext()

    from .moe.minimax_int8_boltops import verified_imports

    return verified_imports()


def make_boltops_gdn_resolver(
    name: str,
    importer: Callable[[str], object] = importlib.import_module,
) -> Resolver:
    """Build a lazy resolver for an audited optional BoltOPs GDN kernel."""
    positional, defaults = _BOLTOPS_CONTRACTS[name]
    resolved = False
    kernel: Callable | None = None

    def resolve() -> Callable | None:
        nonlocal kernel, resolved
        if resolved:
            return kernel
        with _bolt_import_scope(importer):
            try:
                module = importer(_BOLTOPS_MODULE)
            except ModuleNotFoundError as exc:
                if exc.name not in {"boltops", "boltops.fla", _BOLTOPS_MODULE}:
                    raise
                resolved = True
                return None

            # BoltOps resolves Triton helpers lazily via module.__getattr__.
            candidate = getattr(module, name, None)
        if candidate is None:
            resolved = True
            return None
        if not callable(candidate):
            raise GdnAbiError(
                f"optional {_BOLTOPS_MODULE}.{name} exists but is not callable"
            )
        target = f"{_BOLTOPS_MODULE}.{name} (audited BoltOPs {_BOLTOPS_AUDITED_VERSION})"
        try:
            require_exact_signature(
                candidate, target, positional=positional, defaults=defaults
            )
        except GdnAbiError:
            if name != "chunk_fwd_o":
                raise
            # Audited newer BoltOPs ABI adds an optional trailing full_chunks
            # argument. Keep masked varlen semantics by binding full_chunks=False.
            require_exact_signature(
                candidate,
                target,
                positional=(*positional, "full_chunks"),
                defaults={**defaults, "full_chunks": None},
            )
            candidate = partial(candidate, full_chunks=False)
        kernel = candidate
        resolved = True
        return kernel

    return resolve


def make_stage_resolvers(
    op_names: Iterable[str],
    *,
    aiter_importer: Callable[[str], object] = importlib.import_module,
    boltops_importer: Callable[[str], object] = importlib.import_module,
) -> dict[str, dict[str, Resolver]]:
    """Share each resolved export between dispatch, fallback and cache identity."""
    resolvers = {}
    for name in op_names:
        providers = {}
        if name in _AITER_CONTRACTS:
            providers[AITER] = make_aiter_gdn_resolver(name, importer=aiter_importer)
        if name in _BOLTOPS_CONTRACTS:
            providers[BOLTOPS] = make_boltops_gdn_resolver(name, importer=boltops_importer)
        resolvers[name] = providers
    return resolvers


def preflight_vendor_abis(
    op_names: Iterable[str],
    *,
    backend: str,
    aiter_importer: Callable[[str], object] = importlib.import_module,
    boltops_importer: Callable[[str], object] = importlib.import_module,
) -> dict[str, dict[str, Resolver]]:
    """Validate only providers reachable from this stage's configured backend."""
    resolvers = make_stage_resolvers(
        op_names, aiter_importer=aiter_importer, boltops_importer=boltops_importer
    )
    for providers in resolvers.values():
        for provider in FALLBACK_CHAINS[backend]:
            if provider in providers:
                providers[provider]()
    return resolvers


_scoped_triton_prefill: ContextVar[bool | None] = ContextVar(
    "hcu_gdn_prefill_triton_override", default=None
)
_captured_config_triton_prefill: bool | None = None
_DIST_BY_PROVIDER = {AITER: "aiter", BOLTOPS: "boltops"}
_file_hash_cache: dict[tuple[str, int, int], str] = {}


def _extract_triton_prefill_from_config(vllm_config: object) -> bool:
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, Mapping):
        return False
    raw = additional.get("gdn_prefill_backend")
    if raw is None:
        return False
    normalized = str(raw).strip().lower()
    if normalized == TRITON:
        return True
    if normalized not in (_UPSTREAM_AUTO, AITER, BOLTOPS):
        _warn_once(
            "GDN prefill backend %r is not available on HCU; using %s.",
            normalized,
            DEFAULT_BACKEND,
        )
    return False


def record_prefill_config(
    vllm_config: object | None, *, preflight: Callable[[], object] | None = None
) -> bool:
    """Publish the model's selection only after its reachable providers pass."""
    global _captured_config_triton_prefill
    if vllm_config is None:
        return bool(_captured_config_triton_prefill)
    requests_triton = _extract_triton_prefill_from_config(vllm_config)
    if preflight is not None:
        with prefill_triton_override(requests_triton):
            preflight()
    _captured_config_triton_prefill = requests_triton
    return requests_triton


def reset_captured_prefill_config() -> None:
    """Reset process-captured prefill config (for isolated unit tests)."""
    global _captured_config_triton_prefill
    _captured_config_triton_prefill = None


@contextmanager
def prefill_triton_override(force_triton: bool):
    """Scope a layer-captured Triton prefill decision around FLA execution."""
    token = _scoped_triton_prefill.set(bool(force_triton))
    try:
        yield
    finally:
        _scoped_triton_prefill.reset(token)


def upstream_prefill_requests_triton(*, transaction=None) -> bool | None:
    """Read the live selection; only installation may stage its publication."""
    scoped = _scoped_triton_prefill.get()
    if scoped is not None:
        return scoped
    try:
        from vllm.config import get_current_vllm_config_or_none
    except Exception:
        get_current_vllm_config_or_none = None
    if get_current_vllm_config_or_none is not None:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            force_triton = _extract_triton_prefill_from_config(vllm_config)
            if transaction is not None:
                transaction.bind(
                    sys.modules[__name__], "_captured_config_triton_prefill", force_triton
                )
            return force_triton
    return _captured_config_triton_prefill


def _hash_file_cached(path_str: str) -> str:
    try:
        st = os.stat(path_str)
    except OSError:
        return ""
    key = (path_str, st.st_mtime_ns, st.st_size)
    cached = _file_hash_cache.get(key)
    if cached is not None:
        return cached
    try:
        with open(path_str, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()[:16]
    except OSError:
        return ""
    _file_hash_cache[key] = digest
    return digest


def _dist_version_for_provider(provider: str) -> str:
    dist_name = _DIST_BY_PROVIDER.get(provider)
    if dist_name is None:
        return ""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "uninstalled"
    except Exception:
        return "unknown"


def provider_source_fingerprint(provider: str, kernel: Callable | None) -> str:
    """Return a deterministic cross-process fingerprint for a resolved kernel."""
    if provider == TRITON or kernel is None:
        return TRITON
    bound_args: list[str] = []
    bound_kwargs: dict[str, str] = {}
    target: object = kernel
    while isinstance(target, partial):
        bound_args = [repr(arg) for arg in target.args] + bound_args
        if target.keywords:
            for key, value in target.keywords.items():
                bound_kwargs.setdefault(str(key), repr(value))
        target = target.func
    try:
        unwrapped = inspect.unwrap(target)
    except Exception:
        unwrapped = target
    mod_name = getattr(unwrapped, "__module__", "") or ""
    qualname = (
        getattr(unwrapped, "__qualname__", None)
        or getattr(unwrapped, "__name__", None)
        or type(unwrapped).__qualname__
    )
    src_file = None
    try:
        src_file = inspect.getsourcefile(unwrapped)
    except (TypeError, OSError):
        src_file = None
    if not src_file and mod_name:
        mod = sys.modules.get(mod_name)
        src_file = getattr(mod, "__file__", None) if mod is not None else None
    file_hash = _hash_file_cached(src_file) if isinstance(src_file, str) else ""

    code_hash = ""
    code = getattr(unwrapped, "__code__", None)
    if code is not None:
        hasher = hashlib.sha256()
        hasher.update(code.co_code)
        for item in (code.co_varnames, code.co_names, code.co_freevars):
            hasher.update(repr(item).encode("utf-8", errors="replace"))
        for const in code.co_consts:
            if isinstance(const, type(code)):
                hasher.update(const.co_code)
            else:
                hasher.update(repr(const).encode("utf-8", errors="replace"))
        code_hash = hasher.hexdigest()[:16]

    payload = {
        "provider": provider,
        "dist_version": _dist_version_for_provider(provider),
        "module": mod_name,
        "qualname": qualname,
        "file_hash": file_hash,
        "code_hash": code_hash,
        "bound_args": bound_args,
        "bound_kwargs": bound_kwargs,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return f"{provider}:{digest}"


def resolve_stage_compile_identity(
    stage: Stage,
    ops: tuple[str, ...],
    resolvers_by_op: Mapping[str, Mapping[str, Resolver]],
) -> str:
    """Build a deterministic compile-cache key from resolved per-op providers."""
    requested = requested_backend(stage)
    if requested == TRITON:
        entries = [f"{op}={TRITON}" for op in ops]
        return f"{stage}|" + ",".join(entries)

    entries: list[str] = []
    for op in ops:
        op_resolvers = resolvers_by_op.get(op, {})
        provider, kernel = TRITON, None
        for candidate in FALLBACK_CHAINS[requested]:
            if candidate == TRITON:
                break
            resolve = op_resolvers.get(candidate)
            if resolve is None:
                continue
            resolved_kernel = resolve()
            if resolved_kernel is not None:
                provider, kernel = candidate, resolved_kernel
                break
        primary_fp = provider_source_fingerprint(provider, kernel)
        if provider == AITER:
            boltops_resolve = op_resolvers.get(BOLTOPS)
            boltops_kernel = boltops_resolve() if boltops_resolve is not None else None
            if boltops_kernel is not None:
                fallback_fp = provider_source_fingerprint(BOLTOPS, boltops_kernel)
                entries.append(f"{op}={primary_fp}+{fallback_fp}")
                continue
        entries.append(f"{op}={primary_fp}")
    return f"{stage}|" + ",".join(entries)


def requested_backend(stage: Stage) -> str:
    """Resolve the requested backend for ``stage`` under master/stage switches."""
    from . import environment

    if _LEGACY_ENV in os.environ:
        _warn_once(
            "%s is deprecated and ignored; use VLLM_HCU_GDN_PREFILL_BACKEND "
            "and VLLM_HCU_GDN_DECODE_BACKEND instead.",
            _LEGACY_ENV,
        )
    if stage == "prefill":
        backend = environment.gdn_prefill_backend()
        if backend != TRITON and upstream_prefill_requests_triton():
            return TRITON
        return backend
    decode_getter = getattr(environment, "gdn_decode_backend", None)
    if callable(decode_getter):
        return decode_getter()
    return TRITON


def make_provider_selector(
    stage: Stage,
    op: str,
    resolvers: Mapping[str, Resolver],
    unavailable_reasons: Mapping[str, str] | None = None,
) -> Callable[[], tuple[str, Callable | None]]:
    """Return a selector yielding ``(provider, kernel)`` following the fallback chain."""
    selected: dict[str, tuple[str, Callable | None]] = {}

    def select() -> tuple[str, Callable | None]:
        requested = requested_backend(stage)
        cached = selected.get(requested)
        if cached is not None:
            return cached
        provider, kernel = TRITON, None
        for candidate in FALLBACK_CHAINS[requested]:
            if candidate == TRITON:
                break
            resolve = resolvers.get(candidate)
            if resolve is None:
                reason = (unavailable_reasons or {}).get(
                    candidate, "it has no kernel for this operator"
                )
            else:
                kernel = resolve()
                reason = "the package or kernel is not installed"
            if kernel is not None:
                provider = candidate
                break
            _warn_once(
                "GDN %s %s: %s cannot be used (requested %s) because %s; "
                "falling back.",
                stage,
                op,
                candidate,
                requested,
                reason,
            )
        _info_once(
            "GDN %s %s uses %s (requested %s).", stage, op, provider, requested
        )
        selected[requested] = (provider, kernel)
        return provider, kernel

    return select


def aiter_input_fallback(
    stage: Stage,
    op: str,
    reason: str,
    resolve_boltops: Resolver,
) -> tuple[str, Callable | None]:
    """Fall back one call when aiter rejects its inputs: hcu-boltops -> triton."""
    kernel = resolve_boltops()
    provider = BOLTOPS if kernel is not None else TRITON
    _warn_once(
        "GDN %s %s: hcu-aiter does not support %s; using %s for these inputs.",
        stage,
        op,
        reason,
        provider,
    )
    return provider, kernel


__all__ = [
    "AITER",
    "BACKENDS",
    "BOLTOPS",
    "DEFAULT_BACKEND",
    "FALLBACK_CHAINS",
    "GdnAbiError",
    "TRITON",
    "aiter_input_fallback",
    "make_aiter_gdn_resolver",
    "make_boltops_gdn_resolver",
    "make_provider_selector",
    "make_stage_resolvers",
    "matches_aiter_checkpoint_signature",
    "prefill_triton_override",
    "preflight_vendor_abis",
    "provider_source_fingerprint",
    "record_prefill_config",
    "requested_backend",
    "require_exact_signature",
    "reset_captured_prefill_config",
    "resolve_stage_compile_identity",
    "upstream_prefill_requests_triton",
]
