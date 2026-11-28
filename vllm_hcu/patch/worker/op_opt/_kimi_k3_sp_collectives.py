# SPDX-License-Identifier: Apache-2.0
"""Optional captured SP collectives using the already-owned AITER IPC buffers."""
from __future__ import annotations

import os
import torch


def try_sp_collective(x: torch.Tensor, tp_size: int, kind: str):
    # Eager calls retain phase-separated RCCL routing. Never construct a new
    # communicator or allocate shared IPC buffers from a graph capture.
    if (os.environ.get("VLLM_HCU_K3_SP_MOE_AITER_COLLECTIVES", "1") != "1"
            or tp_size != 4 or not x.is_cuda
            or not torch.cuda.is_current_stream_capturing()):
        return None
    from vllm.distributed import get_tp_group
    from vllm_hcu.platforms.hcu import on_gfx938
    if not on_gfx938():
        return None
    wrapper = getattr(get_tp_group().device_communicator, "aiter_ar_comm", None)
    ca = getattr(wrapper, "aiter_ca", None)
    if (ca is None or ca.disabled or ca.world_size != tp_size
            or not ca.fully_connected or not hasattr(ca, "_pool")):
        return None
    # Bound against the actual copy-in pool as well as the native legacy
    # admission limit. This keeps both shape and IPC-buffer policy unchanged.
    staging = ca._pool["input"]
    if staging is None or not x.is_contiguous() or x.ndim < 1:
        return None
    if kind == "reduce_scatter":
        if (x.dtype not in (torch.float16, torch.bfloat16)
                or x.shape[0] % tp_size
                or not callable(getattr(ca, "reduce_scatter", None))
                or not ca._should_custom_ar(x, min(8 * 1024 * 1024, staging.max_size))):
            return None
        out = x.new_empty((x.shape[0] // tp_size, *x.shape[1:]))
        # Native reduce_scatter returns None even after writing out. Do not
        # interpret that return value as a request to run a second collective.
        ca.reduce_scatter(x, out, registered=False)
        _record_capture(ca, kind, x.dtype)
        return out
    if kind == "all_gather":
        if (x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int8)
                or not callable(getattr(ca, "all_gather_unreg", None))
                or not callable(getattr(ca, "should_custom_ag", None))
                or not ca.should_custom_ag(x)
                or x.numel() * x.element_size() * tp_size > staging.max_size):
            return None
        # AITER exposes only float types here. Treat an aligned INT8 packet
        # as FP32 words for copying, preserving its payload and scale bits.
        # No floating-point arithmetic or numeric cast is performed by AG.
        if x.dtype == torch.int8 and x.shape[-1] % 4:
            return None
        out = x.new_empty((x.shape[0] * tp_size, *x.shape[1:]))
        native_x = x.view(torch.float32) if x.dtype == torch.int8 else x
        native_out = out.view(torch.float32) if x.dtype == torch.int8 else out
        ca.all_gather_unreg(native_x, native_out, dim=0)
        _record_capture(ca, kind, x.dtype)
        return out
    raise ValueError(kind)


def _record_capture(ca, kind, dtype):
    counts = getattr(ca, "_hcu_sp_collective_captures", None)
    if counts is None:
        counts = {}
        ca._hcu_sp_collective_captures = counts
    key = f"{kind}:{dtype}"
    counts[key] = counts.get(key, 0) + 1
