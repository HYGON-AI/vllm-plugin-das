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

import torch

from .environment import causal_conv1d_enabled

_OWNER = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_installed = None


def _hcu_conv1d_fn():
    """Import the vendor kernel lazily so discovery stays framework-free."""

    from causal_conv1d import causal_conv1d_fn_hcu

    return causal_conv1d_fn_hcu


def _claims(x: torch.Tensor, activation: str | None) -> bool:
    """Claim only the layouts the vendor kernel is documented to accept."""

    return (
        causal_conv1d_enabled()
        and x.dim() == 2
        and x.dtype in _SUPPORTED_DTYPES
        and activation in (None, "silu", "swish", True)
    )


def _seq_lens_cpu(query_start_loc: torch.Tensor) -> torch.Tensor:
    """Per-sequence lengths, matching Core's own metadata-free derivation."""

    return query_start_loc.diff().to("cpu")


def install() -> bool:
    """Rebind the GDN module's conv1d symbol once. Returns True when owned.

    Rebinding rather than editing the checkout keeps Core's source untouched
    and makes the official function the fallback for every unclaimed call.
    """

    global _installed

    if _installed is not None:
        return True
    if not causal_conv1d_enabled():
        return False

    from importlib import import_module

    module = import_module(_OWNER)
    official = getattr(module, "causal_conv1d_fn", None)
    if official is None:
        raise RuntimeError(f"{_OWNER}.causal_conv1d_fn is unavailable")

    try:
        _hcu_conv1d_fn()
    except Exception as error:
        raise RuntimeError(
            "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D is enabled but the HCU kernel "
            "causal_conv1d.causal_conv1d_fn_hcu is unavailable"
        ) from error

    def hcu_causal_conv1d_fn(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices=None,
        has_initial_state=None,
        activation="silu",
        pad_slot_id=-1,
        null_block_id=None,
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
        if (not _claims(x, activation)
                or (null_block_id is not None and null_block_id != pad_slot_id)):
            # The vendor ABI has one sentinel. Core owns distinct null rows.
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
        return _hcu_conv1d_fn()(
            x,
            weight,
            bias,
            initial_states=conv_states,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            seq_lens_cpu=_seq_lens_cpu(query_start_loc),
            activation=activation,
            pad_slot_id=pad_slot_id,
        )

    hcu_causal_conv1d_fn.__doc__ = official.__doc__
    hcu_causal_conv1d_fn.__wrapped__ = official

    module.causal_conv1d_fn = hcu_causal_conv1d_fn
    _installed = (module, official, hcu_causal_conv1d_fn)
    return True


def check_owned() -> bool:
    """Report whether the rebinding is still in place (no repair)."""

    if _installed is None:
        return False
    module, _, wrapper = _installed
    return getattr(module, "causal_conv1d_fn", None) is wrapper


__all__ = ["install", "check_owned"]
