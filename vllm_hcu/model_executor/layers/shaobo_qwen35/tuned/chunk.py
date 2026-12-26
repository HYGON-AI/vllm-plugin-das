# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Narrow overrides for the AITER provider inside the tuned GDN core."""

import importlib
import inspect
import logging
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _optional_kernel(module, name, keywords):
    """Check the optional Triton ABI once, before replacing the selected HIP path."""
    try:
        provider = importlib.import_module(f"aiter.ops.triton.fla.vllm.{module}")
        kernel = getattr(provider, name)
        inspect.signature(kernel).bind(**dict.fromkeys(keywords.split()))
    except (
        ImportError,
        OSError,
        AttributeError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning("Skipping optional AITER %s, keeping HIP: %s", name, exc)
        return None
    # Launch errors must propagate: retrying after a device failure is unsafe.
    return kernel


def try_chunk_h(
    k,
    w,
    u,
    g,
    gk,
    initial_state,
    output_final_state,
    chunk_size,
    save_new_value,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    use_exp2,
):
    if (
        k.ndim == 4
        and k.shape[0] == 1
        and (k.size(1) == 4096 or 8192 <= k.size(1) <= 16384)
        and k.shape[2:] == (16, 128)
        and u.shape == (1, k.size(1), 48, 128)
        and w.shape == u.shape
        and k.dtype == w.dtype == u.dtype == torch.bfloat16
        and g is not None
        and g.dtype == torch.float32
        and gk is None
        and initial_state is not None
        and initial_state.dtype == torch.float32
        and initial_state.shape[1:] == (48, 128, 128)
        and cu_seqlens is not None
        and chunk_offsets is not None
        and initial_state.shape[0] == cu_seqlens.numel() - 1
        and chunk_indices is not None
        and output_final_state
        and save_new_value
        and not use_exp2
        and chunk_size == 64
        and all(
            t.device == k.device and t.is_contiguous()
            for t in (k, w, u, g, initial_state, cu_seqlens, chunk_offsets)
        )
    ):
        launch = _optional_kernel(
            "chunk_delta_h",
            "launch_chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
            "k u w v_new g gk h initial_state initial_state_indices final_state "
            "cu_seqlens chunk_offsets N T H Hg K V BT use_exp2 transpose_state_layout kernel_cfg",
        )
        if launch is None:
            return None
        h = k.new_empty((1, chunk_indices.size(0), 48, 128, 128))
        vo = torch.empty_like(u)
        fo = torch.empty_like(initial_state)
        launch(
            k=k,
            u=u,
            w=w,
            v_new=vo,
            g=g,
            gk=None,
            h=h,
            initial_state=initial_state,
            initial_state_indices=None,
            final_state=fo,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            N=initial_state.shape[0],
            T=k.size(1),
            H=48,
            Hg=16,
            K=128,
            V=128,
            BT=64,
            use_exp2=False,
            transpose_state_layout=True,
            kernel_cfg=(
                {"BV": 32, "num_warps": 8, "num_stages": 2}
                if k.size(1) == 4096
                else {"BV": 64, "num_warps": 4, "num_stages": 1}
            ),
        )
        return h, vo, fo
    return None


def select_chunk_o(kernel, q, k, v, h, g, cu_seqlens, chunk_indices, chunk_size):
    cfg = None
    if (
        q.shape == k.shape == (1, 4096, 16, 128)
        and v.shape == (1, 4096, 48, 128)
        and chunk_size == 64
        and q.dtype == k.dtype == v.dtype == h.dtype == torch.bfloat16
        and g is not None
        and g.dtype == torch.float32
        and cu_seqlens is not None
        and chunk_indices is not None
        and all(
            t.device == q.device and t.is_contiguous()
            for t in (q, k, v, g, h, cu_seqlens, chunk_indices)
        )
    ):
        candidate = _optional_kernel(
            "chunk_o",
            "chunk_fwd_o",
            "q k v h g g_gamma scale cu_seqlens chunk_size chunk_indices "
            "use_exp2 transpose_state_layout kernel_cfg",
        )
        if candidate is None:
            return kernel, None
        kernel = candidate
        cfg = {"BK": 64, "BV": 64, "num_warps": 4, "num_stages": 1}
    return kernel, cfg
