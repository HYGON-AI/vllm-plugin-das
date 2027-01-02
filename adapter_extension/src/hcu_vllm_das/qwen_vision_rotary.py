# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Zero-copy strided vision Q/K rotary using installed FlashAttention Triton kernel.

Curated from v0.28.1-dev (#678) and generalized for vLLM 0.36 Core:
Core's ``Qwen2_5_VisionAttention.forward`` (shared by Qwen2.5-VL, Qwen3-VL,
Qwen3.5, and Qwen3.6) calls ``qk_reshaped = qk_reshaped.contiguous()`` before
``ApplyRotaryEmb`` because FlashAttention's ``apply_rotary`` uses
``empty_like(x)`` and would preserve non-contiguous strides. Calling the
installed ``rotary_kernel`` directly on the strided Q/K view into a contiguous
output removes the full Q+K materialization copy while staying bit-exact.
"""

from __future__ import annotations

import functools
import inspect
from types import ModuleType

import torch
from vllm.logger import init_logger

from .environment import optional_custom_ops_allowed

logger = init_logger("vllm.hcu_vllm_das.qwen_vision_rotary")
_MARKER = "_hcu_vision_strided_rotary_wrapper"
_EXPECTED_PARAMS = (
    "self",
    "x",
    "cu_seqlens",
    "rotary_pos_emb_cos",
    "rotary_pos_emb_sin",
    "max_seqlen",
    "sequence_lengths",
)


def _rotary_block_m(seqlen: int, rotary_dim: int) -> int:
    return 8 if (rotary_dim <= 64 or seqlen >= 1024) else 4


def _rotary_block_k(rotary_dim: int) -> int:
    if rotary_dim <= 32:
        return 32
    if rotary_dim <= 64:
        return 64
    if rotary_dim <= 128:
        return 128
    return 256


def _load_rotary_kernel():
    try:
        from flash_attn.ops.triton.rotary import rotary_kernel
    except Exception:
        return None
    return rotary_kernel


def rotary_strided_qk(
    qk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    kernel=None,
) -> torch.Tensor | None:
    """Apply NeoX rotary directly to strided ``(B, S, H, D)`` into contiguous output."""
    if not (
        qk.ndim == 4
        and qk.is_cuda
        and qk.dtype in (torch.bfloat16, torch.float16)
        and qk.stride(-1) == 1
        and cos.ndim == 2
        and sin.ndim == 2
        and cos.shape == sin.shape
        and cos.device == qk.device
        and sin.device == qk.device
        and cos.dtype == qk.dtype
        and sin.dtype == qk.dtype
    ):
        return None
    batch, seqlen, nheads, headdim = qk.shape
    seqlen_ro, half_rot = cos.shape
    rotary_dim = half_rot * 2
    if (
        batch <= 0
        or seqlen <= 0
        or nheads <= 0
        or headdim <= 0
        or headdim > 256
        or rotary_dim <= 0
        or rotary_dim > headdim
        or seqlen_ro < seqlen
    ):
        return None

    rotary_kernel = kernel if kernel is not None else _load_rotary_kernel()
    if rotary_kernel is None:
        return None

    import triton

    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    output = torch.empty(qk.shape, device=qk.device, dtype=qk.dtype)
    if rotary_dim < headdim:
        output[..., rotary_dim:].copy_(qk[..., rotary_dim:])

    block_k = _rotary_block_k(rotary_dim)
    block_m = _rotary_block_m(seqlen, rotary_dim)
    grid = (triton.cdiv(seqlen, block_m), batch, nheads)
    with torch.cuda.device(qk.device.index):
        rotary_kernel[grid](
            output,
            qk,
            cos_c,
            sin_c,
            None,
            0,
            seqlen,
            rotary_dim,
            seqlen_ro,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            output.stride(3),
            qk.stride(0),
            qk.stride(1),
            qk.stride(2),
            qk.stride(3),
            block_k,
            False,
            False,
            False,
            False,
            block_m,
            num_warps=4,
        )
    return output


def _can_use_strided_rotary(attn_module, cos, sin) -> bool:
    if (
        not optional_custom_ops_allowed()
        or torch.compiler.is_compiling()
        or getattr(attn_module, "training", False)
        or torch.is_grad_enabled()
        or cos is None
        or sin is None
    ):
        return False
    rotary = getattr(attn_module, "apply_rotary_emb", None)
    if rotary is None:
        return False
    if (
        type(rotary).__name__ != "ApplyRotaryEmb"
        or getattr(rotary, "apply_rotary_emb_flash_attn", None) is None
        or getattr(rotary, "is_neox_style", True) is not True
        or getattr(rotary, "enable_fp32_compute", False) is not False
    ):
        return False
    if (
        getattr(rotary, "_forward_hooks", None)
        or getattr(rotary, "_forward_pre_hooks", None)
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return False
    return True


def install(module: ModuleType) -> bool:
    """Wrap ``Qwen2_5_VisionAttention.forward`` when exposed by the loaded module."""
    cls = getattr(module, "Qwen2_5_VisionAttention", None)
    if not isinstance(cls, type):
        return False
    original = vars(cls).get("forward")
    if not inspect.isfunction(original) or getattr(original, _MARKER, False):
        return False
    try:
        params = tuple(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        return False
    if params != _EXPECTED_PARAMS:
        return False

    @functools.wraps(original)
    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        if not _can_use_strided_rotary(self, rotary_pos_emb_cos, rotary_pos_emb_sin):
            return original(
                self,
                x,
                cu_seqlens,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                max_seqlen,
                sequence_lengths,
            )

        qkv_out, _ = self.qkv(x)
        seq_len, batch_size, hidden3 = qkv_out.shape
        num_heads = self.num_attention_heads_per_partition
        head_dim = self.hidden_size_per_attention_head
        if hidden3 != 3 * num_heads * head_dim:
            return original(
                self,
                x,
                cu_seqlens,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                max_seqlen,
                sequence_lengths,
            )

        # (s, b, 3*h*d) -> (b, s, 3, h, d) without copying.
        qkv = qkv_out.view(seq_len, batch_size, 3, num_heads, head_dim).permute(1, 0, 2, 3, 4)
        qk = qkv[:, :, :2]  # (b, s, 2, h, d)
        v = qkv[:, :, 2]    # (b, s, h, d)
        # (2, b, s, h, d) -> merge leading (2, b) without copying when b == 1;
        # for b > 1 fall back to contiguous reshape so strides remain 4D-exact.
        if batch_size == 1:
            qk_strided = qk.permute(2, 0, 1, 3, 4).squeeze(1)
            qk_rotated = rotary_strided_qk(qk_strided, rotary_pos_emb_cos, rotary_pos_emb_sin)
        else:
            qk_rotated = None

        if qk_rotated is None:
            qk_contig = qk.permute(2, 0, 1, 3, 4).reshape(2 * batch_size, seq_len, num_heads, head_dim).contiguous()
            qk_rotated = self.apply_rotary_emb(qk_contig, rotary_pos_emb_cos, rotary_pos_emb_sin)
        else:
            logger.info_once(
                "HCU zero-copy strided vision rotary active (heads=%d, head_dim=%d)",
                num_heads,
                head_dim,
            )

        qk_rotated = qk_rotated.view(2, batch_size, seq_len, num_heads, head_dim)
        q, k = qk_rotated.unbind(dim=0)

        context_layer = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        # (b, s, h, d) -> (s, b, h*d)
        context_layer = (
            context_layer.permute(1, 0, 2, 3)
            .contiguous()
            .view(seq_len, batch_size, num_heads * head_dim)
        )
        output, _ = self.proj(context_layer)
        return output

    setattr(forward, _MARKER, True)
    cls.forward = forward
    return True


__all__ = ["install", "rotary_strided_qk"]
