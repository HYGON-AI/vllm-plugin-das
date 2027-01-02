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

import importlib
from functools import wraps
import os
import sys
import threading

import torch

from .environment import causal_conv1d_enabled
from .gdn_backend import require_exact_signature
from . import gdn_conv1d_prefill
from .gdn_installation import installation

_OWNER = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_CANONICAL = "vllm.model_executor.layers.mamba.ops.causal_conv1d"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_STATE_OFFSET = (1 << 32) - 1
_UNSUPPORTED_ACTIVATION = object()
_installed = None
_installing = False
_failure = None
_kernel = None
_resolving = False
_lock = threading.RLock()


def _after_fork_child():
    global _lock, _failure
    _lock = threading.RLock()
    if (_installing or _resolving) and _failure is None:
        _failure = "inherited incomplete HCU causal conv1d activation; spawn a fresh process"


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _hcu_conv1d_fn():
    from causal_conv1d import causal_conv1d_fn_hcu
    return causal_conv1d_fn_hcu


def _normalize_activation(activation: object) -> str | None | object:
    """Normalize Core activation spellings to the vendor's ``str | None`` ABI."""

    if isinstance(activation, bool):
        return "silu" if activation else None
    if activation in (None, "silu", "swish"):
        return activation
    return _UNSUPPORTED_ACTIVATION


def _matches(value, x, ndim, dtype):
    return (
        isinstance(value, torch.Tensor) and value.ndim == ndim
        and value.is_cuda and value.device == x.device and value.dtype == dtype
    )


def _claims(x, weight, bias, conv_states, query_start_loc, cache_indices,
            has_initial_state, activation, pad_slot_id, null_block_id,
            validate_data=False) -> bool:
    """Admit only the audited tensor, metadata and layout contract."""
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
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.is_cuda:
        return False
    if x.dtype not in _SUPPORTED_DTYPES or min(x.shape) <= 0:
        return False
    if x.stride(0) != 1 and x.stride(1) != 1:
        return False
    if validate_data and not (x.stride(0) == 1 and x.stride(1) > 1):
        # Preserve Core's explicit channel-last validation rather than silently
        # accepting a layout it would reject under validate_data=True.
        return False
    if not _matches(weight, x, 2, x.dtype) or weight.shape[0] != x.shape[0]:
        return False
    if weight.shape[1] not in (2, 3, 4) or weight.stride(1) != 1:
        return False
    if bias is not None and (
        not _matches(bias, x, 1, x.dtype) or bias.shape[0] != x.shape[0]
        or not bias.is_contiguous()
    ):
        return False
    if not _matches(query_start_loc, x, 1, torch.int32):
        return False
    batch = query_start_loc.numel() - 1
    if batch <= 0 or not query_start_loc.is_contiguous():
        return False
    if conv_states is not None and (
        not _matches(conv_states, x, 3, x.dtype)
        or conv_states.shape[1] != x.shape[0]
        or conv_states.shape[2] < weight.shape[1] - 1
        or (conv_states.stride(1) != 1 and conv_states.stride(2) != 1)
    ):
        return False
    if conv_states is not None:
        # The HCU kernel wraps state offsets at 2**32 elements. BLNHC
        # interleaves layers, so numel() can be small even when the stride
        # between blocks is very large. Bound the entire view without
        # synchronizing on the device's cache indices during graph capture.
        last = sum((size - 1) * stride for size, stride in zip(
            conv_states.shape, conv_states.stride()
        ))
        if last > _MAX_STATE_OFFSET:
            return False
    if has_initial_state is not None and (
        conv_states is None or not _matches(has_initial_state, x, 1, torch.bool)
        or has_initial_state.numel() != batch or not has_initial_state.is_contiguous()
    ):
        return False
    if cache_indices is not None:
        if (not _matches(cache_indices, x, 1, torch.int32)
                or cache_indices.numel() != batch):
            return False
    elif ((null_block_id is not None and null_block_id != pad_slot_id)
          or (conv_states is not None and conv_states.shape[0] < batch)):
        return False
    return True


def _seq_lens_cpu(query_start_loc: torch.Tensor) -> torch.Tensor:
    return query_start_loc.diff().to("cpu")


def _validate_core_abi(official, pad_slot_id, null_block_id):
    require_exact_signature(
        official, f"{_OWNER}.causal_conv1d_fn",
        positional=("x", "weight", "bias", "conv_states", "query_start_loc",
                    "cache_indices", "has_initial_state", "activation", "pad_slot_id",
                    "null_block_id", "metadata", "validate_data"),
        defaults={"cache_indices": None, "has_initial_state": None, "activation": "silu",
                  "pad_slot_id": pad_slot_id, "null_block_id": null_block_id,
                  "metadata": None, "validate_data": False},
    )


def _validate_vendor_abi(kernel):
    require_exact_signature(
        kernel, "causal_conv1d.causal_conv1d_fn_hcu",
        positional=("x", "weight", "bias", "initial_states", "query_start_loc",
                    "cache_indices", "has_initial_state", "seq_lens_cpu", "activation",
                    "pad_slot_id"),
        defaults={"bias": None, "initial_states": None, "query_start_loc": None,
                  "cache_indices": None, "has_initial_state": None, "seq_lens_cpu": None,
                  "activation": None, "pad_slot_id": -1},
    )


def _get_kernel():
    """Admit the optional vendor once, only for a claimed call; latch failure."""
    global _kernel, _resolving, _failure
    with _lock:
        check_health()
        if _resolving:
            _failure = "recursive HCU causal conv1d provider admission"
            raise RuntimeError(_failure)
        if _kernel is None:
            _resolving = True
            try:
                candidate = _hcu_conv1d_fn()
                _validate_vendor_abi(candidate)
                if _failure is not None:
                    raise RuntimeError(_failure)
                _kernel = candidate
            except BaseException as error:
                if _failure is None:
                    _failure = "HCU causal conv1d provider admission failed"
                    # Publish refusal before formatting an arbitrary exception.
                    try:
                        _failure += f": {type(error).__name__}: {error}"
                    except BaseException:
                        pass
                raise RuntimeError(_failure) from error
            finally:
                _resolving = False
        return _kernel


def _build_wrapper(official, PAD_SLOT_ID, NULL_BLOCK_ID):
    @wraps(official)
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
        if metadata is not None:
            prefill_hit, prefill_out = gdn_conv1d_prefill.try_run(
                x,
                weight,
                bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                activation,
                metadata,
                validate_data,
                pad_slot_id=pad_slot_id,
                expected_pad_slot_id=PAD_SLOT_ID,
            )
            if prefill_hit:
                return prefill_out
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
            validate_data,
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
        kernel = _get_kernel()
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
        if vendor_cache_indices is not None:
            vendor_cache_indices = vendor_cache_indices.contiguous()
        return kernel(
            x,
            weight,
            bias,
            initial_states=conv_states,
            query_start_loc=query_start_loc,
            cache_indices=vendor_cache_indices,
            has_initial_state=has_initial_state,
            # During Graph capture, total tokens is a safe static upper bound
            # for every sequence; avoid a forbidden device-to-host copy.
            seq_lens_cpu=([x.shape[-1]] if torch.cuda.is_current_stream_capturing()
                          else _seq_lens_cpu(query_start_loc)),
            activation=_normalize_activation(activation),
            pad_slot_id=pad_slot_id,
        )

    return hcu_causal_conv1d_fn


def install(*, importer=importlib.import_module, transaction=None) -> bool:
    """Validate and publish the Core wrapper without importing the optional vendor."""
    stage = sys.modules[__name__]
    with installation(transaction) as plan:
        if not plan.prepare(stage, "causal conv1d"):
            return True
        if not causal_conv1d_enabled():
            return False
        module = importer(_OWNER)
        official = getattr(module, "causal_conv1d_fn", None)
        if official is not getattr(importer(_CANONICAL), "causal_conv1d_fn", None):
            raise RuntimeError(f"{_OWNER}.causal_conv1d_fn has a foreign owner")
        constants = importer("vllm.v1.attention.backends.utils")
        _validate_core_abi(official, constants.PAD_SLOT_ID, constants.NULL_BLOCK_ID)
        wrapper = _build_wrapper(official, constants.PAD_SLOT_ID, constants.NULL_BLOCK_ID)
        try:
            gdn_attn = importer("vllm.v1.attention.backends.gdn_attn")
        except (ImportError, KeyError):
            gdn_attn = None
        if gdn_attn is not None:
            builder = getattr(gdn_attn, "GDNAttentionMetadataBuilder", None)
            orig_build = getattr(builder, "build", None)
            if builder is not None and callable(orig_build):
                wrapped_build = gdn_conv1d_prefill.wrap_metadata_builder(orig_build)
                if wrapped_build is not orig_build:
                    plan.bind(builder, "build", wrapped_build)
        plan.bind(module, "causal_conv1d_fn", wrapper)
        plan.bind(stage, "_installed", (module, official, wrapper, None))
        return True


def install_checkpoint_wrapper(module, original, checkpoint) -> None:
    """Publish the checkpoint extension's wrapper around the current owner."""
    global _installed
    with _lock:
        if module.causal_conv1d_fn is not original or checkpoint.__wrapped__ is not original:
            raise RuntimeError("causal_conv1d_fn changed during checkpoint installation")
        if _installed is not None and _installed[0] is module:
            _, official, wrapper, outer = _installed
            if original is not wrapper or outer is not None:
                raise RuntimeError(f"{_OWNER}.causal_conv1d_fn has a foreign owner")
            module.causal_conv1d_fn = checkpoint
            _installed = (module, official, wrapper, checkpoint)
        else:
            module.causal_conv1d_fn = checkpoint


def check_owned() -> bool:
    """Report whether the rebinding is still in place (no repair)."""

    if _installed is None:
        return False
    module, _, wrapper, checkpoint = _installed
    current = getattr(module, "causal_conv1d_fn", None)
    if checkpoint is None:
        return current is wrapper
    return current is checkpoint and getattr(checkpoint, "__wrapped__", None) is wrapper


def check_health() -> None:
    """Confirm an installed rebinding is still owned without repairing it."""

    if _failure is not None:
        raise RuntimeError(_failure)
    if _installed is not None and not check_owned():
        raise RuntimeError(
            f"{_OWNER}.causal_conv1d_fn is no longer owned by hcu_vllm_das"
        )


__all__ = ["install", "check_owned", "check_health"]
