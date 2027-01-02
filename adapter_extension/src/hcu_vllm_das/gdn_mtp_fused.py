# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""AITER fused conv1d + SiLU + L2Norm + SSM + RMSNormGated for GDN MTP decode."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_MAX_QUERY_LEN = 8
_HEAD_DIM = 128
_CONV_WIDTH = 4
_SUPPORTED_HEAD_RATIOS = frozenset({1, 2, 3, 4, 8})
_SUPPORTED_SSM_DTYPES = (torch.float32, torch.bfloat16)

# HIP graphs embed data_ptr values of the Q/K L2-norm scratch buffers.
# Never evict or free a buffer once allocated; retain older buffers when
# growing to a larger geometric bucket.
_WS_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_RETAINED_WS: list[tuple[torch.Tensor, torch.Tensor]] = []
_HIT_LOGGED = False


def resolve_kernel(
    aiter_importer: Callable[[str], object],
) -> Callable[..., torch.Tensor] | None:
    """Resolve optional ``aiter.ops.fla.fused_gdn_conv_ssm_mtp_decode``."""
    try:
        fla = aiter_importer("aiter.ops.fla")
    except (ImportError, OSError, KeyError, AttributeError):
        return None
    kernel = getattr(fla, "fused_gdn_conv_ssm_mtp_decode", None)
    return kernel if callable(kernel) else None


def _get_workspace(
    device: torch.device,
    num_tokens: int,
    num_k_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (device, num_k_heads)
    cached = _WS_CACHE.get(key)
    if cached is not None and cached[0].size(0) >= num_tokens:
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        # Never publish graph-capture-pool allocations into global caches.
        return (
            torch.empty((num_tokens, num_k_heads, _HEAD_DIM), dtype=torch.float32, device=device),
            torch.empty((num_tokens, num_k_heads, _HEAD_DIM), dtype=torch.float32, device=device),
        )
    cap = 1 << (max(512, num_tokens) - 1).bit_length()
    ws_q = torch.empty((cap, num_k_heads, _HEAD_DIM), dtype=torch.float32, device=device)
    ws_k = torch.empty((cap, num_k_heads, _HEAD_DIM), dtype=torch.float32, device=device)
    if cached is not None:
        _RETAINED_WS.append(cached)
    _WS_CACHE[key] = (ws_q, ws_k)
    return ws_q, ws_k


def _is_conv_state_dim_first() -> bool:
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            is_conv_state_dim_first,
        )

        return bool(is_conv_state_dim_first())
    except Exception:
        return False


def try_forward(
    kernel: Callable[..., torch.Tensor] | None,
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    output_gate: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any,
) -> bool:
    """Run AITER fused GDN conv+SSM+norm MTP decode if every ABI guard passes."""
    if kernel is None:
        return False
    if (
        getattr(layer, "beta_scale", 1.0) != 1.0
        or getattr(layer, "use_replayssm", False)
        or getattr(layer, "_hcu_gdn_replay", None) is not None
        or getattr(layer, "head_k_dim", 0) != _HEAD_DIM
        or getattr(layer, "head_v_dim", 0) != _HEAD_DIM
        or getattr(layer, "conv_kernel_size", 0) != _CONV_WIDTH
        or getattr(layer, "activation", "silu") not in ("silu", "swish")
        or _is_conv_state_dim_first()
    ):
        return False

    norm = getattr(layer, "norm", None)
    norm_act = getattr(norm, "activation", None)
    if (
        norm is None
        or not getattr(norm, "norm_before_gate", True)
        or norm_act not in ("silu", "swish", "sigmoid")
    ):
        return False

    if (
        getattr(attn_metadata, "num_prefills", 1) != 0
        or getattr(attn_metadata, "num_decodes", 1) != 0
        or getattr(attn_metadata, "num_spec_decodes", 0) <= 0
        or getattr(attn_metadata, "spec_sequence_masks", None) is None
    ):
        return False

    num_requests = int(attn_metadata.num_spec_decodes)
    num_actual = int(getattr(attn_metadata, "num_actual_tokens", 0))
    state_indices = getattr(attn_metadata, "spec_state_indices_tensor", None)
    cu_seqlens = getattr(attn_metadata, "spec_query_start_loc", None)
    num_accepted = getattr(attn_metadata, "num_accepted_tokens", None)
    if (
        num_actual <= 0
        or not isinstance(state_indices, torch.Tensor)
        or not isinstance(cu_seqlens, torch.Tensor)
        or state_indices.ndim != 2
        or state_indices.size(0) < num_requests
        or not (1 <= state_indices.size(1) <= _MAX_QUERY_LEN)
        or cu_seqlens.ndim != 1
        or cu_seqlens.size(0) < num_requests + 1
    ):
        return False

    max_query_len = int(state_indices.size(1))
    tp_size = int(getattr(layer, "tp_size", 1))
    if tp_size <= 0:
        return False
    num_k_heads = int(getattr(layer, "num_k_heads", 0)) // tp_size
    num_v_heads = int(getattr(layer, "num_v_heads", 0)) // tp_size
    if (
        num_k_heads <= 0
        or num_v_heads <= 0
        or num_v_heads % num_k_heads != 0
        or (num_v_heads // num_k_heads) not in _SUPPORTED_HEAD_RATIOS
    ):
        return False

    conv_dim = (2 * num_k_heads + num_v_heads) * _HEAD_DIM
    kv_cache = getattr(layer, "kv_cache", None)
    if kv_cache is None or len(kv_cache) < 2:
        return False
    conv_state, ssm_state = kv_cache[0], kv_cache[1]
    conv_weight_raw = getattr(getattr(layer, "conv1d", None), "weight", None)
    conv_bias = getattr(getattr(layer, "conv1d", None), "bias", None)
    a_log = getattr(layer, "A_log", None)
    dt_bias = getattr(layer, "dt_bias", None)
    norm_weight = getattr(norm, "weight", None)
    if (
        not isinstance(conv_weight_raw, torch.Tensor)
        or conv_weight_raw.ndim != 3
        or conv_weight_raw.size(0) != conv_dim
        or conv_weight_raw.size(1) != 1
        or conv_weight_raw.size(2) != _CONV_WIDTH
        or not conv_weight_raw.is_contiguous()
    ):
        return False
    conv_weight = conv_weight_raw.view(conv_dim, _CONV_WIDTH)

    qkv_in = mixed_qkv[:num_actual]
    a_in = a[:num_actual]
    b_in = b[:num_actual]
    z_in = output_gate[:num_actual]
    out_in = core_attn_out[:num_actual]
    idx_in = state_indices[:num_requests]
    qsl_in = cu_seqlens[: num_requests + 1]
    acc_in = None if num_accepted is None else num_accepted[:num_requests]

    device = qkv_in.device
    if not (
        qkv_in.is_cuda
        and qkv_in.dtype == torch.bfloat16
        and qkv_in.shape == (num_actual, conv_dim)
        and qkv_in.stride(-1) == 1
        and a_in.is_cuda
        and a_in.device == device
        and a_in.dtype == torch.bfloat16
        and a_in.shape == (num_actual, num_v_heads)
        and a_in.stride(-1) == 1
        and b_in.is_cuda
        and b_in.device == device
        and b_in.dtype == torch.bfloat16
        and b_in.shape == (num_actual, num_v_heads)
        and b_in.stride(-1) == 1
        and z_in.is_cuda
        and z_in.device == device
        and z_in.dtype == torch.bfloat16
        and z_in.shape == (num_actual, num_v_heads, _HEAD_DIM)
        and z_in.stride(1) == _HEAD_DIM
        and z_in.stride(-1) == 1
        and out_in.is_cuda
        and out_in.device == device
        and out_in.dtype == torch.bfloat16
        and out_in.shape == (num_actual, num_v_heads, _HEAD_DIM)
        and out_in.is_contiguous()
        and isinstance(conv_state, torch.Tensor)
        and conv_state.is_cuda
        and conv_state.device == device
        and conv_state.dtype == torch.bfloat16
        and conv_state.ndim == 3
        and conv_state.size(1) >= (_CONV_WIDTH - 1) + max_query_len - 1
        and conv_state.size(2) == conv_dim
        and conv_state.stride()[1:] == (conv_dim, 1)
        and conv_state.stride(0) >= conv_state.size(1) * conv_dim
        and isinstance(ssm_state, torch.Tensor)
        and ssm_state.is_cuda
        and ssm_state.device == device
        and ssm_state.dtype in _SUPPORTED_SSM_DTYPES
        and ssm_state.ndim == 4
        and ssm_state.shape[1:] == (num_v_heads, _HEAD_DIM, _HEAD_DIM)
        and ssm_state.stride()[1:] == (_HEAD_DIM * _HEAD_DIM, _HEAD_DIM, 1)
        and ssm_state.stride(0) >= num_v_heads * _HEAD_DIM * _HEAD_DIM
        and conv_weight.is_cuda
        and conv_weight.device == device
        and conv_weight.dtype == torch.bfloat16
        and conv_weight.is_contiguous()
        and (
            conv_bias is None
            or (
                isinstance(conv_bias, torch.Tensor)
                and conv_bias.is_cuda
                and conv_bias.device == device
                and conv_bias.dtype == torch.bfloat16
                and conv_bias.shape == (conv_dim,)
                and conv_bias.is_contiguous()
            )
        )
        and isinstance(a_log, torch.Tensor)
        and a_log.is_cuda
        and a_log.device == device
        and a_log.dtype == torch.float32
        and a_log.shape == (num_v_heads,)
        and a_log.is_contiguous()
        and (
            dt_bias is None
            or (
                isinstance(dt_bias, torch.Tensor)
                and dt_bias.is_cuda
                and dt_bias.device == device
                and dt_bias.dtype in (torch.bfloat16, torch.float32)
                and dt_bias.shape == (num_v_heads,)
                and dt_bias.is_contiguous()
            )
        )
        and isinstance(norm_weight, torch.Tensor)
        and norm_weight.is_cuda
        and norm_weight.device == device
        and norm_weight.dtype in (torch.float32, torch.bfloat16)
        and norm_weight.shape == (_HEAD_DIM,)
        and norm_weight.is_contiguous()
        and idx_in.is_cuda
        and idx_in.device == device
        and idx_in.dtype == torch.int32
        and idx_in.is_contiguous()
        and qsl_in.is_cuda
        and qsl_in.device == device
        and qsl_in.dtype == torch.int32
        and qsl_in.is_contiguous()
        and (
            acc_in is None
            or (
                acc_in.is_cuda
                and acc_in.device == device
                and acc_in.dtype == torch.int32
                and acc_in.shape == (num_requests,)
                and acc_in.is_contiguous()
            )
        )
    ):
        return False

    ws_q, ws_k = _get_workspace(device, num_actual, num_k_heads)
    kernel(
        raw_qkv=qkv_in,
        conv_state=conv_state,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        a=a_in,
        b=b_in,
        a_log=a_log,
        dt_bias=dt_bias,
        state_indices=idx_in,
        cu_seqlens=qsl_in,
        num_accepted_tokens=acc_in,
        ssm_state=ssm_state,
        output_gate=z_in,
        norm_weight=norm_weight,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        max_query_len=max_query_len,
        apply_silu=True,
        use_sigmoid_gate=(norm_act == "sigmoid"),
        scale=float(_HEAD_DIM**-0.5),
        norm_eps=float(getattr(layer, "layer_norm_epsilon", 1e-6)),
        out=out_in,
        ws_q_norm=ws_q[:num_actual],
        ws_k_norm=ws_k[:num_actual],
    )
    global _HIT_LOGGED
    if not _HIT_LOGGED:
        _HIT_LOGGED = True
        logger.info(
            "HCU GDN MTP fused decode active (aiter.ops.fla.fused_gdn_conv_ssm_mtp_decode, "
            "hk=%d, hv=%d, max_q=%d, ssm_dtype=%s)",
            num_k_heads,
            num_v_heads,
            max_query_len,
            ssm_state.dtype,
        )
    return True
