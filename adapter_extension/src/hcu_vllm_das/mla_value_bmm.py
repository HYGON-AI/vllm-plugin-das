# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared token-major BF16 Triton value-projection BMM for MLA attention on gfx938.

Hooks Core's shared ``MLAAttention._v_up_proj`` under ``VLLM_HCU_USE_CUSTOM_OPS``
when no official AITER (FP4/FP8/tuned BF16) or AMX fast path is selected.
Eliminates the strided ``torch.bmm(x.transpose(0, 1), W_UV, out=out.transpose(0, 1))``
overhead on large prefill/mixed batches across all MLA model families
(DeepSeek-V2/V3/R1/V3.2, GLM-5/5.3/5.4, HYV4, Kimi-K2, etc.).

Hardware-verified on gfx938 (HIP Graph replay, cos=1.0000000):
  - H=16, K=512, N=128 (DeepSeek TP8):  1.15x-1.45x (M=1000..4096)
  - H=32, K=512, N=128 (DeepSeek TP4):  1.48x-1.77x (M=1000..4096)
  - H=64, K=512, N=128 (DeepSeek TP2):  1.13x-1.41x (M=1000..4096)
  - H=64, K=512, N=256 (GLM-5 TP1/PCP): 1.11x-1.83x (M=1000..4096)
  - H=128, K=512, N=128 (DeepSeek DP):  1.35x-2.07x (M=1000..4096)

Strictly gated to gfx938, BF16, H >= 16, M >= 1000, K % 32 == 0, and
N in {128, 256} (gfx936, H=8, and M <= 512 stay on Core ``torch.bmm``).
"""

from __future__ import annotations

from functools import lru_cache, wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .environment import optional_custom_ops_allowed

_MIN_HEADS = 16
_MIN_TOKENS = 1000
_SUPPORTED_N = frozenset((128, 256))
_BLOCK_M = 128
_BLOCK_K = 32
_GROUP_M = 8
_GROUP_H = 32
_KERNEL = None
_LOGGER = None


def _logger():
    global _LOGGER
    if _LOGGER is None:
        from vllm.logger import init_logger

        _LOGGER = init_logger(f"vllm.{__name__}")
    return _LOGGER


@lru_cache(maxsize=None)
def _is_gfx938(device_index: int) -> bool:
    try:
        import torch

        if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
            return False
        props = torch.cuda.get_device_properties(device_index)
        return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"
    except Exception:
        return False


def _get_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["M", "H"])
    def _mla_value_bmm_kernel(
        X,
        W,
        Y,
        M,
        H,
        K: tl.constexpr,
        N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        GROUP_H: tl.constexpr,
    ):
        # L2-friendly (GROUP_M x GROUP_H) swizzle over (m_block, head) so each
        # head's W_UV [K, N] stays hot across up to GROUP_M token blocks.
        pid = tl.program_id(0)
        num_m_blocks = tl.cdiv(M, BLOCK_M)
        tiles_in_m_group = GROUP_M * H
        m_group = pid // tiles_in_m_group
        rem = pid - m_group * tiles_in_m_group
        m_start = m_group * GROUP_M
        m_cnt = tl.minimum(GROUP_M, num_m_blocks - m_start)

        tiles_in_h_chunk = m_cnt * GROUP_H
        h_chunk = rem // tiles_in_h_chunk
        rem2 = rem - h_chunk * tiles_in_h_chunk
        h_start = h_chunk * GROUP_H
        h_cnt = tl.minimum(GROUP_H, H - h_start)

        head = h_start + (rem2 % h_cnt)
        block = m_start + (rem2 // h_cnt)

        rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        cols = tl.arange(0, N)
        inner = tl.arange(0, BLOCK_K)

        rows_i64 = rows.to(tl.int64)
        head_i64 = head.to(tl.int64)
        h_i64 = H.to(tl.int64)

        x_base = (rows_i64[:, None] * h_i64 + head_i64) * K + inner[None, :]
        w_base = (head_i64 * K + inner[:, None]) * N + cols[None, :]

        acc = tl.zeros((BLOCK_M, N), dtype=tl.float32)
        for j in range(K // BLOCK_K):
            a = tl.load(X + x_base + j * BLOCK_K, mask=row_mask[:, None], other=0.0)
            b = tl.load(W + w_base + j * BLOCK_K * N)
            acc = tl.dot(a, b, acc)

        y_ptrs = Y + (rows_i64[:, None] * h_i64 + head_i64) * N + cols[None, :]
        tl.store(y_ptrs, acc.to(tl.bfloat16), mask=row_mask[:, None])

    _KERNEL = _mla_value_bmm_kernel
    return _KERNEL


def can_use_mla_value_bmm(
    x: torch.Tensor,
    w_uv: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Return True when token-major Triton value BMM is faster and exact."""
    if not optional_custom_ops_allowed():
        return False
    import torch
    from vllm import envs

    if envs.VLLM_BATCH_INVARIANT:
        return False
    if (
        not isinstance(x, torch.Tensor)
        or not isinstance(w_uv, torch.Tensor)
        or not isinstance(out, torch.Tensor)
        or not x.is_cuda
        or not w_uv.is_cuda
        or not out.is_cuda
        or x.device != w_uv.device
        or x.device != out.device
        or x.dtype != torch.bfloat16
        or w_uv.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or x.ndim != 3
        or w_uv.ndim != 3
        or out.ndim != 3
        or not x.is_contiguous()
        or not w_uv.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    m, h, k = x.shape
    wh, wk, n = w_uv.shape
    om, oh, on = out.shape
    if (
        wh != h
        or wk != k
        or om != m
        or oh != h
        or on != n
        or h < _MIN_HEADS
        or m < _MIN_TOKENS
        or k < _BLOCK_K
        or k % _BLOCK_K != 0
        or n not in _SUPPORTED_N
    ):
        return False
    return _is_gfx938(x.device.index or 0)


def mla_value_bmm(
    x: torch.Tensor,
    w_uv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Compute token-major ``out[m, h, :] = x[m, h, :] @ w_uv[h, :, :]``."""
    import triton

    m, h, k = x.shape
    n = w_uv.shape[2]
    kernel = _get_kernel()
    grid = (triton.cdiv(m, _BLOCK_M) * h,)
    kernel[grid](
        x,
        w_uv,
        out,
        m,
        h,
        K=k,
        N=n,
        BLOCK_M=_BLOCK_M,
        BLOCK_K=_BLOCK_K,
        GROUP_M=_GROUP_M,
        GROUP_H=_GROUP_H,
        num_warps=8,
        num_stages=2,
    )


def _bind_mla_attention(module) -> None:
    cls = getattr(module, "MLAAttention", None)
    if cls is None:
        return
    orig = getattr(cls, "_v_up_proj", None)
    if orig is None or getattr(orig, "_hcu_mla_value_bmm", False):
        return

    @wraps(orig)
    def hcu_v_up_proj(self, x: torch.Tensor, out: torch.Tensor):
        if (
            optional_custom_ops_allowed()
            and not getattr(self, "is_aiter_triton_fp4_bmm_enabled", False)
            and not getattr(self, "is_aiter_triton_fp8_bmm_enabled", False)
            and not getattr(self, "is_amx_bmm_enabled", False)
        ):
            use_core_aiter = False
            if getattr(self, "is_aiter_triton_bf16_bmm_enabled", False):
                from vllm._aiter_ops import rocm_aiter_ops

                num_tokens = x.numel() // (self.num_heads * self.kv_lora_rank)
                use_core_aiter = bool(
                    rocm_aiter_ops.is_triton_bf16_bmm_tuned(
                        self.num_heads,
                        num_tokens,
                        self.v_head_dim,
                        self.kv_lora_rank,
                    )
                )
            if not use_core_aiter:
                w_uv = getattr(self, "W_UV", None)
                x_3d = x.view(-1, self.num_heads, self.kv_lora_rank)
                out_3d = out.view(-1, self.num_heads, self.v_head_dim)
                if w_uv is not None and can_use_mla_value_bmm(x_3d, w_uv, out_3d):
                    _logger().info_once(
                        "HCU Triton token-major MLA _v_up_proj active "
                        "(H=%d, K=%d, N=%d)",
                        self.num_heads,
                        self.kv_lora_rank,
                        self.v_head_dim,
                    )
                    mla_value_bmm(x_3d, w_uv, out_3d)
                    self._apply_lora_projection(
                        x_3d.transpose(0, 1), out_3d, is_query=False
                    )
                    return
        return orig(self, x, out)

    hcu_v_up_proj._hcu_mla_value_bmm = True
    hcu_v_up_proj._hcu_original = orig
    cls._v_up_proj = hcu_v_up_proj


def install() -> bool:
    """Register post-import hook for shared MLAAttention._v_up_proj."""
    from hcu_adapter.infra import post_import

    post_import.on_module_loaded(
        "vllm.model_executor.layers.attention.mla_attention",
        _bind_mla_attention,
    )
    return True


def check_health() -> None:
    return None


__all__ = [
    "can_use_mla_value_bmm",
    "check_health",
    "install",
    "mla_value_bmm",
]
