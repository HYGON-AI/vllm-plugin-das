# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""gfx936 AITER mixed-output GDN prefill causal_conv1d fast path."""

from __future__ import annotations

from functools import wraps
import logging
import threading
from typing import Any

import torch

from .environment import causal_conv1d_enabled

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_CONV_DIM = 8192
_CONV_WIDTH = 4
_MIN_PREFILL_TOKENS = 512
_MAX_PREFILL_TOKENS = 10240
_MAX_PREFILL_BATCH = 8
_MIN_SEQ_LEN = 3

_kernel_lock = threading.Lock()
_kernel_checked = False
_kernel_fn = None
_arch_cache: dict[int, str] = {}
_HIT_LOGGED = False


def _arch_for(device: torch.device) -> str:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _arch_cache.get(idx)
    if cached is not None:
        return cached
    arch = getattr(
        torch.cuda.get_device_properties(device), "gcnArchName", ""
    ).split(":")[0]
    _arch_cache[idx] = arch
    return arch


def _load_kernel():
    global _kernel_checked, _kernel_fn
    if _kernel_checked:
        return _kernel_fn
    with _kernel_lock:
        if not _kernel_checked:
            try:
                from aiter.ops.fla import gdn_conv1d_prefill_mixed

                _kernel_fn = (
                    gdn_conv1d_prefill_mixed if callable(gdn_conv1d_prefill_mixed) else None
                )
            except (ImportError, OSError, AttributeError):
                _kernel_fn = None
            _kernel_checked = True
    return _kernel_fn


def max_length(metadata: Any, common: Any) -> int | None:
    """Extract max sequence length on host for pure-prefill batches."""
    batch = getattr(metadata, "num_prefills", 0)
    if not (
        1 <= batch <= _MAX_PREFILL_BATCH
        and getattr(metadata, "num_decodes", 1) == 0
        and getattr(metadata, "num_spec_decodes", 1) == 0
        and _MIN_PREFILL_TOKENS
        <= getattr(metadata, "num_prefill_tokens", 0)
        <= _MAX_PREFILL_TOKENS
        and getattr(metadata, "num_actual_tokens", -1)
        == getattr(metadata, "num_prefill_tokens", 0)
        and getattr(metadata, "spec_sequence_masks", None) is None
        and getattr(metadata, "checkpoint", None) is None
    ):
        return None
    offsets = getattr(common, "query_start_loc_cpu", None)
    if not isinstance(offsets, torch.Tensor) or offsets.device.type != "cpu":
        return None
    if offsets.shape != (batch + 1,):
        return None
    starts = offsets.tolist()
    if starts[0] != 0 or starts[-1] != metadata.num_prefill_tokens:
        return None
    lengths = [end - start for start, end in zip(starts, starts[1:])]
    return max(lengths) if lengths and min(lengths) >= _MIN_SEQ_LEN else None


def wrap_metadata_builder(build: Any) -> Any:
    """Wrap ``GDNAttentionMetadataBuilder.build`` to cache host max_length."""
    if getattr(build, "_hcu_gdn_conv_prefill_meta", False):
        return build

    @wraps(build)
    def with_lengths(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        result = build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        if result is not None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                result._hcu_conv_max_length = None
            else:
                result._hcu_conv_max_length = max_length(result, common_attn_metadata)
        return result

    with_lengths._hcu_gdn_conv_prefill_meta = True
    return with_lengths


def _eligible(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    activation: object,
    metadata: Any,
    validate_data: bool,
    *,
    pad_slot_id: object = None,
    expected_pad_slot_id: object = None,
) -> bool:
    if not causal_conv1d_enabled():
        return False
    if metadata is None or not getattr(metadata, "_hcu_conv_max_length", None):
        return False
    if getattr(metadata, "checkpoint", None) is not None:
        return False
    if expected_pad_slot_id is not None and pad_slot_id != expected_pad_slot_id:
        return False
    if activation not in ("silu", "swish", True):
        return False
    if not (isinstance(x, torch.Tensor) and x.is_cuda):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    batch = getattr(metadata, "num_prefills", 0)
    num_tokens = getattr(metadata, "num_prefill_tokens", 0)
    if not (
        x.dtype == torch.bfloat16
        and x.shape == (_CONV_DIM, num_tokens)
        and x.stride(0) == 1
        and x.stride(1) >= _CONV_DIM
        and x.stride(1) % 4 == 0
        and x.data_ptr() % 8 == 0
        and isinstance(conv_states, torch.Tensor)
        and conv_states.device == x.device
        and conv_states.dtype == x.dtype
        and conv_states.ndim == 3
        and conv_states.size(0) > 1
        and conv_states.size(1) == _CONV_DIM
        and conv_states.size(2) >= _MIN_SEQ_LEN
        and conv_states.stride(0) >= _CONV_DIM * conv_states.size(2)
        and conv_states.stride()[1:] in ((1, _CONV_DIM), (conv_states.size(2), 1))
    ):
        return False
    if validate_data and not (x.stride(0) == 1 and x.stride(1) > 1):
        return False

    def _dense(tensor: object, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
        return (
            isinstance(tensor, torch.Tensor)
            and tensor.device == x.device
            and tensor.shape == shape
            and tensor.dtype == dtype
            and tensor.is_contiguous()
        )

    return (
        _dense(weight, (_CONV_DIM, _CONV_WIDTH), x.dtype)
        and (bias is None or _dense(bias, (_CONV_DIM,), x.dtype))
        and _dense(query_start_loc, (batch + 1,), torch.int32)
        and isinstance(cache_indices, torch.Tensor)
        and cache_indices.device == x.device
        and cache_indices.shape == (batch,)
        and cache_indices.dtype == torch.int32
        and cache_indices.is_contiguous()
        and _dense(has_initial_state, (batch,), torch.bool)
        and _arch_for(x.device) == "gfx936"
    )


def try_run(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    activation: object,
    metadata: Any,
    validate_data: bool = False,
    *,
    pad_slot_id: object = None,
    expected_pad_slot_id: object = None,
) -> tuple[bool, torch.Tensor | None]:
    """Dispatch gfx936 AITER mixed-output GDN prefill conv1d when eligible."""
    if not _eligible(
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
        expected_pad_slot_id=expected_pad_slot_id,
    ):
        return False, None
    kernel = _load_kernel()
    if kernel is None:
        return False, None
    # Never retry after launch because the kernel mutates live conv_states slots.
    max_len = int(metadata._hcu_conv_max_length)
    out = kernel(
        x.T,
        weight,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        bias,
        max_len,
    ).T
    global _HIT_LOGGED
    if not _HIT_LOGGED:
        _HIT_LOGGED = True
        logger.info(
            "HCU GDN prefill conv1d active (aiter.ops.fla.gdn_conv1d_prefill_mixed, "
            "gfx936, tokens=%d, max_len=%d)",
            x.size(1),
            max_len,
        )
    return True, out
