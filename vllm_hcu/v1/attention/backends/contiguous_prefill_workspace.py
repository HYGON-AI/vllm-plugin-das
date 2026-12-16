# SPDX-License-Identifier: Apache-2.0
"""Opt-in preparation for the existing gfx936 paged-to-contiguous prefill ABI."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import logging
import threading
from typing import Any, Callable

import torch

# Retain the vendor's minimum capacity. Do not remove its historical safety floor.
_MIN_TOKENS = 256 * 1024
_TAIL_TOKENS = 256
_MAX_CACHE_SPAN = 20_000 * 2 * 64 * 2 * 256
_LOCK = threading.Lock()
_LOGGER = logging.getLogger("vllm.hcu.prefill_workspace")


@dataclass
class _Workspace:
    key: torch.Tensor
    value: torch.Tensor
    tail_offsets: torch.Tensor
    calls: int = 0


_WORKSPACES: dict[tuple, _Workspace] = {}


@functools.cache
def _gfx936_device(device_index):
    try:
        name = torch.cuda.get_device_properties(device_index).gcnArchName
    except (AssertionError, RuntimeError, AttributeError):
        return False
    return name.split(":")[0] == "gfx936"


def _supported(arguments: dict[str, Any], device_is_supported: Callable) -> bool:
    q, k, v = (arguments.get(name) for name in ("q", "k", "v"))
    if not all(isinstance(t, torch.Tensor) and t.is_cuda for t in (q, k, v)):
        return False
    max_q, max_k = arguments.get("max_seqlen_q"), arguments.get("max_seqlen_k")
    if type(max_q) is not int or type(max_k) is not int or max_q < 16 or max_k < max_q:
        return False
    if (
        q.ndim != 3
        or q.shape[0] < 1
        or q.shape[1:] != (16, 256)
        or k.ndim != 4
        or v.shape != k.shape
    ):
        return False
    if (
        k.shape[0] < 1
        or k.shape[1:] != (64, 2, 256)
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        return False
    if k.device != q.device or v.device != q.device or not q.is_contiguous():
        return False
    if any(t.requires_grad for t in (q, k, v)):
        return False
    if k.stride()[1:] != (512, 256, 1) or v.stride()[1:] != (512, 256, 1):
        return False
    if k.stride(0) < 64 * 512 or k.stride(0) != v.stride(0):
        return False
    if k.shape[0] * k.stride(0) > _MAX_CACHE_SPAN:
        return False
    cu, table, lengths = (
        arguments.get(name) for name in ("cu_seqlens_q", "block_table", "seqused_k")
    )
    if not all(
        isinstance(t, torch.Tensor)
        and t.device == q.device
        and t.dtype == torch.int32
        and t.is_contiguous()
        for t in (cu, table, lengths)
    ):
        return False
    if (
        cu.ndim != 1
        or lengths.ndim != 1
        or table.ndim != 2
        or not 1 <= table.shape[0] <= 64
    ):
        return False
    batch = table.shape[0]
    if (
        cu.shape[0] != batch + 1
        or lengths.shape[0] != batch
        or batch * max_k > _MIN_TOKENS
    ):
        return False
    if arguments.get("layout", "bshd") != "bshd" or arguments.get("causal") is not True:
        return False
    if any(
        type(arguments.get(name, 0)) not in (int, float) or arguments.get(name, 0) != 0
        for name in ("dropout_p", "softcap")
    ):
        return False
    window = arguments.get("window_size", (-1, -1))
    if window is not None and (
        not isinstance(window, (tuple, list))
        or len(window) != 2
        or any(type(side) is not int or side != -1 for side in window)
    ):
        return False
    if (
        type(arguments.get("cp_world_size", 1)) is not int
        or arguments.get("cp_world_size", 1) != 1
    ):
        return False
    softmax_scale = arguments.get("softmax_scale")
    if softmax_scale is not None and type(softmax_scale) not in (int, float):
        return False
    if any(
        arguments.get(name) is not None
        for name in (
            "q_v",
            "s_aux",
            "alibi_slopes",
            "scheduler_metadata",
            "cp_tot_seqused_k",
        )
    ):
        return False
    for name in ("q_descale", "k_descale", "v_descale"):
        scale = arguments.get(name)
        if scale is not None and (
            not isinstance(scale, torch.Tensor)
            or scale.device != q.device
            or scale.dtype != torch.float32
            or scale.numel() != 1
            or not scale.is_contiguous()
        ):
            return False
    if arguments.get("return_attn_probs", False) or arguments.get(
        "return_softmax_lse", False
    ):
        return False
    out = arguments.get("out")
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or out.shape != q.shape
        or out.dtype != q.dtype
        or out.device != q.device
        or not out.is_contiguous()
        or out.requires_grad
    ):
        return False
    return device_is_supported(q.device.index)


def try_contiguous_prefill(
    arguments: dict[str, Any], device_is_supported: Callable | None = None
):
    """Return NotImplemented for calls outside the qualified opt-in geometry.

    The public max_seqlen_k contract bounds each sequence. Admission requires
    batch*max_k <= the existing vendor capacity, so no GPU scalar is copied to
    the host to size the buffers. The existing vendor gather writes valid K/V
    and cumulative lengths. Native varlen then receives these contiguous views.
    """
    if device_is_supported is None:
        device_is_supported = _gfx936_device
    if (
        not _supported(arguments, device_is_supported)
        or torch.cuda.is_current_stream_capturing()
    ):
        return NotImplemented
    q = arguments["q"]
    stream = torch.cuda.current_stream(q.device)
    identity = (q.device, q.dtype, stream.cuda_stream)
    # Enqueue gather, tail initialization and consumption atomically with respect
    # to other Python callers. Per-stream storage also isolates concurrent streams.
    with _LOCK:
        workspace = _WORKSPACES.get(identity)
        if workspace is None:
            device_entries = [key for key in _WORKSPACES if key[0] == q.device]
            if len(device_entries) >= 2:
                # No graph or autograd owns these scratch tensors. Their Torch
                # allocator records the allocating stream, so pending use stays
                # ordered even when an inactive stream's cache entry is dropped.
                del _WORKSPACES[device_entries[0]]
            shape = (_MIN_TOKENS + _TAIL_TOKENS, 2, 256)
            workspace = _Workspace(
                torch.zeros(shape, device=q.device, dtype=q.dtype),
                torch.zeros(shape, device=q.device, dtype=q.dtype),
                torch.arange(_TAIL_TOKENS, device=q.device, dtype=torch.int64),
            )
            _WORKSPACES[identity] = workspace
        else:
            # Maintain insertion order as an LRU without an extra cache object.
            _WORKSPACES.pop(identity)
            _WORKSPACES[identity] = workspace
        cu_k = torch.empty_like(arguments["cu_seqlens_q"])
        import flash_attn_2_cuda

        flash_attn_2_cuda.pagedkv_to_contiguouskv(
            workspace.key,
            workspace.value,
            arguments["k"],
            arguments["v"],
            arguments["block_table"],
            arguments["seqused_k"],
            cu_k,
            arguments["max_seqlen_k"],
            2,
        )
        # Masked V tiles may still read beyond the last valid key. On changed-
        # length reuse that tail may contain old NaNs: explicitly reset it, rather
        # than assuming an initially zero allocation remains zero forever.
        tail = workspace.tail_offsets + cu_k[-1]
        workspace.key.index_fill_(0, tail, 0)
        workspace.value.index_fill_(0, tail, 0)
        scale = arguments.get("softmax_scale")
        if scale is None:
            scale = q.shape[-1] ** -0.5
        # Match the qualified vendor wrapper's contiguous varlen_fwd call.
        # Its public non-paged wrapper ignores out=, so use the same existing
        # native entry point to preserve the caller's output storage directly.
        produced = flash_attn_2_cuda.varlen_fwd(
            q,
            workspace.key,
            workspace.value,
            arguments.get("out"),
            arguments["cu_seqlens_q"],
            cu_k,
            None,
            None,
            None,
            None,
            arguments["max_seqlen_q"],
            arguments["max_seqlen_k"],
            0.0,
            scale,
            False,
            True,
            -1,
            -1,
            0.0,
            False,
            arguments.get("q_descale"),
            arguments.get("k_descale"),
            arguments.get("v_descale"),
            None,
            None,
        )
        workspace.calls += 1
        if workspace.calls == 1:
            _LOGGER.info(
                "HCU contiguous prefill workspace active: stream=%s, capacity=%s, query_tokens=%s",
                stream.cuda_stream,
                _MIN_TOKENS,
                q.shape[0],
            )
        return produced[0]
