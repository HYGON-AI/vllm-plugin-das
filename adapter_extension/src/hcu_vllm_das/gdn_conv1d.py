# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""HCU causal conv1d provider for the Qwen3.5 GDN prefill path.

Qwen3.5 keeps most layers on linear attention, so the short-conv prefill is on
the critical path. Core keeps the model, the varlen contract and the scheduling;
this module only supplies an optional HCU kernel for the same call.

The v0.28 branch reached this kernel by rewriting the model source string. v0.33
does not build that namespace, so the seam is a runtime rebinding of the single
symbol ``qwen_gdn_linear_attn`` imported. Core's official implementation stays
the fallback for every call this provider does not claim.
"""

from __future__ import annotations

import threading

import torch

from .environment import causal_conv1d_enabled

_OWNER = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_UNSUPPORTED_ACTIVATION = object()

_install_lock = threading.Lock()
_installed = None


def _hcu_conv1d_fn():
    """Import the vendor kernel lazily so discovery stays framework-free."""

    from causal_conv1d import causal_conv1d_fn_hcu

    return causal_conv1d_fn_hcu


def _normalize_activation(activation: object) -> str | None | object:
    """Normalize Core activation spellings to the vendor's ``str | None`` ABI."""

    if isinstance(activation, bool):
        return "silu" if activation else None
    if activation in (None, "silu", "swish"):
        return activation
    return _UNSUPPORTED_ACTIVATION


def _claims(
    x: object,
    weight: object,
    bias: object,
    conv_states: object,
    query_start_loc: object,
    cache_indices: object,
    has_initial_state: object,
    activation: object,
    pad_slot_id: object,
    null_block_id: object,
) -> bool:
    """Claim only the layouts and dtypes the vendor kernel accepts."""

    if not causal_conv1d_enabled():
        return False
    if _normalize_activation(activation) is _UNSUPPORTED_ACTIVATION:
        return False
    if not isinstance(pad_slot_id, int) or isinstance(pad_slot_id, bool):
        return False
    if null_block_id is not None and (
        not isinstance(null_block_id, int) or isinstance(null_block_id, bool)
    ):
        return False
    if (
        not isinstance(x, torch.Tensor)
        or x.dim() != 2
        or not x.is_cuda
        or x.dtype not in _SUPPORTED_DTYPES
    ):
        return False
    device = x.device
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.device != device
        or weight.dtype != x.dtype
    ):
        return False
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or not bias.is_cuda
        or bias.device != device
        or bias.dtype != x.dtype
    ):
        return False
    if conv_states is not None and (
        not isinstance(conv_states, torch.Tensor)
        or not conv_states.is_cuda
        or conv_states.device != device
        or conv_states.dtype != x.dtype
    ):
        return False
    if (
        not isinstance(query_start_loc, torch.Tensor)
        or not query_start_loc.is_cuda
        or query_start_loc.device != device
        or query_start_loc.dim() != 1
        or query_start_loc.numel() < 2
    ):
        return False
    if has_initial_state is not None and (
        not isinstance(has_initial_state, torch.Tensor)
        or not has_initial_state.is_cuda
        or has_initial_state.device != device
    ):
        return False
    if cache_indices is not None:
        if (
            not isinstance(cache_indices, torch.Tensor)
            or not cache_indices.is_cuda
            or cache_indices.device != device
        ):
            return False
    elif null_block_id is not None and null_block_id != pad_slot_id:
        return False
    return True


def _seq_lens_cpu(query_start_loc: torch.Tensor) -> torch.Tensor:
    """Per-sequence lengths, matching Core's own metadata-free derivation."""

    return query_start_loc.diff().to("cpu")


def _resolve_install_targets():
    """Validate and resolve GDN install targets without mutating global state."""

    from importlib import import_module

    module = import_module(_OWNER)
    official = getattr(module, "causal_conv1d_fn", None)
    if not callable(official):
        raise RuntimeError(f"{_OWNER}.causal_conv1d_fn is unavailable")

    try:
        vendor = _hcu_conv1d_fn()
    except Exception as error:
        raise RuntimeError(
            "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D is enabled but the HCU kernel "
            "causal_conv1d.causal_conv1d_fn_hcu is unavailable"
        ) from error
    if not callable(vendor):
        raise RuntimeError(
            "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D is enabled but "
            "causal_conv1d.causal_conv1d_fn_hcu is not callable"
        )

    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    if (
        not isinstance(PAD_SLOT_ID, int)
        or isinstance(PAD_SLOT_ID, bool)
        or not isinstance(NULL_BLOCK_ID, int)
        or isinstance(NULL_BLOCK_ID, bool)
    ):
        raise RuntimeError(
            "vllm.v1.attention.backends.utils slot constants must be integers"
        )

    return module, official, PAD_SLOT_ID, NULL_BLOCK_ID


def preflight() -> bool:
    """Validate GDN conv1d dependencies without mutating Core symbols.

    Returns True when the HCU path is enabled and ready to install, or False
    when disabled. Raises if enabled and any required symbol is unavailable.
    """

    with _install_lock:
        if _installed is not None:
            return True
        if not causal_conv1d_enabled():
            return False
        _resolve_install_targets()
        return True


def install() -> bool:
    """Rebind the GDN module's conv1d symbol once. Returns True when owned.

    Rebinding rather than editing the checkout keeps Core's source untouched
    and makes the official function the fallback for every unclaimed call.
    """

    global _installed

    with _install_lock:
        if _installed is not None:
            return True
        if not causal_conv1d_enabled():
            return False

        module, official, PAD_SLOT_ID, NULL_BLOCK_ID = _resolve_install_targets()

        def hcu_causal_conv1d_fn(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices=None,
            has_initial_state=None,
            activation="silu",
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=NULL_BLOCK_ID,
            metadata=None,
            validate_data=False,
        ):
            if causal_conv1d_enabled() and torch.compiler.is_compiling():
                # The vendor path reads CPU sequence lengths and is not traceable.
                # Never silently choose the known-incorrect HCU Triton fallback.
                raise RuntimeError(
                    "HCU GDN causal conv1d does not support torch.compile; "
                    "use --enforce-eager for Qwen3.5 serving"
                )
            if not _claims(
                x,
                weight,
                bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                activation,
                pad_slot_id,
                null_block_id,
            ):
                return official(
                    x,
                    weight,
                    bias,
                    conv_states,
                    query_start_loc,
                    cache_indices=cache_indices,
                    has_initial_state=has_initial_state,
                    activation=activation,
                    pad_slot_id=pad_slot_id,
                    null_block_id=null_block_id,
                    metadata=metadata,
                    validate_data=validate_data,
                )
            vendor_cache_indices = cache_indices
            if (
                cache_indices is not None
                and null_block_id is not None
                and null_block_id != pad_slot_id
            ):
                # Core vLLM 0.33 reserves NULL_BLOCK_ID (0) in cache_indices while
                # the vendor kernel only skips pad_slot_id. Remap out-of-place on
                # device so reserved null rows are never read or overwritten.
                vendor_cache_indices = cache_indices.masked_fill(
                    cache_indices == null_block_id, pad_slot_id
                )
            return _hcu_conv1d_fn()(
                x,
                weight,
                bias,
                initial_states=conv_states,
                query_start_loc=query_start_loc,
                cache_indices=vendor_cache_indices,
                has_initial_state=has_initial_state,
                seq_lens_cpu=_seq_lens_cpu(query_start_loc),
                activation=_normalize_activation(activation),
                pad_slot_id=pad_slot_id,
            )

        hcu_causal_conv1d_fn.__doc__ = official.__doc__
        hcu_causal_conv1d_fn.__wrapped__ = official

        module.causal_conv1d_fn = hcu_causal_conv1d_fn
        _installed = (module, official, hcu_causal_conv1d_fn)
        return True


def check_owned() -> bool:
    """Report whether the rebinding is still in place (no repair)."""

    with _install_lock:
        installed = _installed
    if installed is None:
        return False
    module, _, wrapper = installed
    return getattr(module, "causal_conv1d_fn", None) is wrapper


def check_health() -> None:
    """Confirm an installed rebinding is still owned without repairing it."""

    with _install_lock:
        installed = _installed
    if installed is not None:
        module, _, wrapper = installed
        if getattr(module, "causal_conv1d_fn", None) is not wrapper:
            raise RuntimeError(
                f"{_OWNER}.causal_conv1d_fn is no longer owned by hcu_vllm_das"
            )


__all__ = ["preflight", "install", "check_owned", "check_health"]
