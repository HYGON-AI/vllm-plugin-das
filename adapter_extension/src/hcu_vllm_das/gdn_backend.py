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
from functools import partial
import importlib
import inspect
import logging
import os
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
) -> None:
    """Validate parameter names, kinds, and defaults without invoking code."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as exc:
        raise GdnAbiError(f"cannot inspect required target {target}") from exc

    params = list(signature.parameters.values())
    if tuple(param.name for param in params) != positional:
        raise GdnAbiError(
            f"target {target} has incompatible parameters "
            f"{tuple(param.name for param in params)!r}; expected {positional!r}"
        )
    expected_defaults = dict(defaults or {})
    for param in params:
        if param.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise GdnAbiError(
                f"target {target} parameter {param.name!r} has unsupported kind "
                f"{param.kind}"
            )
        if param.name in expected_defaults:
            if param.default != expected_defaults[param.name]:
                raise GdnAbiError(
                    f"target {target} parameter {param.name!r} default is "
                    f"{param.default!r}; expected {expected_defaults[param.name]!r}"
                )
        elif param.default is not inspect.Parameter.empty:
            raise GdnAbiError(
                f"target {target} parameter {param.name!r} unexpectedly has "
                f"default {param.default!r}"
            )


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
            if exc.name is None or not _AITER_MODULE.startswith(exc.name):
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
        )
        kernel = candidate
        resolved = True
        return kernel

    return resolve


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
        try:
            module = importer(_BOLTOPS_MODULE)
        except ModuleNotFoundError as exc:
            if exc.name not in {"boltops", "boltops.fla", _BOLTOPS_MODULE}:
                raise
            resolved = True
            return None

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


def preflight_vendor_abis(
    op_names: Iterable[str],
    *,
    aiter_importer: Callable[[str], object] = importlib.import_module,
    boltops_importer: Callable[[str], object] = importlib.import_module,
) -> None:
    """Preflight all installed optional vendor GDN ABIs before publication."""
    for name in op_names:
        if name in _AITER_CONTRACTS:
            make_aiter_gdn_resolver(name, importer=aiter_importer)()
        if name in _BOLTOPS_CONTRACTS:
            make_boltops_gdn_resolver(name, importer=boltops_importer)()


def _upstream_prefill_requests_triton() -> bool:
    try:
        from vllm.config import get_current_vllm_config_or_none
    except Exception:
        return False
    vllm_config = get_current_vllm_config_or_none()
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
        if backend != TRITON and _upstream_prefill_requests_triton():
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
    "preflight_vendor_abis",
    "requested_backend",
    "require_exact_signature",
]
