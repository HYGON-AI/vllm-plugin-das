# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Enable Core 0.36 fused QK-RMSNorm + (M)RoPE + output-gate kernel on HCU.

vLLM Core 0.36's ``Qwen3NextAttention`` (used by Qwen3-Next, Qwen3.5, and
Qwen3.6 models) already ships the Triton ``fused_qk_rmsnorm_rope_gate`` kernel,
but ``Qwen3NextAttention.__init__`` gates ``use_fused_qk_norm_rope_gate`` to
``current_platform.is_cuda() or current_platform.is_xpu()``. On HCU devices,
enabling that official kernel when Core's own ``supports_fused_qk_norm_rope_gate``
check passes delivers 4.3x-15.7x speedup inside HIP Graphs across M=1..2048
with exact BF16 parity and zero custom binaries.
"""

from __future__ import annotations

from functools import wraps
import logging

import torch

from .environment import optional_custom_ops_allowed

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_HIT_LOGGED = False


def _is_eligible(layer: object, *, envs_mod: object, platform: object) -> bool:
    if not optional_custom_ops_allowed():
        return False
    if getattr(envs_mod, "VLLM_BATCH_INVARIANT", False):
        return False
    if not (
        getattr(platform, "is_rocm", lambda: False)()
        and getattr(platform, "device_name", None) == "hcu"
    ):
        return False
    if getattr(layer, "use_fused_qk_norm_rope_gate", False):
        return False
    if not getattr(layer, "supports_fused_qk_norm_rope_gate", False):
        return False
    q_norm = getattr(layer, "q_norm", None)
    k_norm = getattr(layer, "k_norm", None)
    head_dim = getattr(layer, "head_dim", None)
    if q_norm is None or k_norm is None or not isinstance(head_dim, int):
        return False
    q_eps = getattr(q_norm, "variance_epsilon", None)
    k_eps = getattr(k_norm, "variance_epsilon", None)
    if q_eps is None or q_eps != k_eps:
        return False
    q_w = getattr(q_norm, "weight", None)
    k_w = getattr(k_norm, "weight", None)
    if not (isinstance(q_w, torch.Tensor) and isinstance(k_w, torch.Tensor)):
        return False
    if q_w.dtype not in (torch.bfloat16, torch.float16) or q_w.dtype != k_w.dtype:
        return False
    if tuple(q_w.shape) != (head_dim,) or tuple(k_w.shape) != (head_dim,):
        return False
    return True


def install() -> bool:
    """Wrap ``Qwen3NextAttention.__init__`` once to enable Core's fused QK kernel on HCU."""
    try:
        from vllm import envs
        from vllm.model_executor.models import qwen3_next
        from vllm.platforms import current_platform
    except Exception:
        return False

    attn_cls = getattr(qwen3_next, "Qwen3NextAttention", None)
    fused_fn = getattr(qwen3_next, "fused_qk_rmsnorm_rope_gate", None)
    if attn_cls is None or not callable(fused_fn):
        return False

    orig_init = attn_cls.__init__
    if getattr(orig_init, "_hcu_fused_qk_rope_installed", False):
        return True

    @wraps(orig_init)
    def wrapped_init(self, *args, **kwargs):
        global _HIT_LOGGED
        orig_init(self, *args, **kwargs)
        if _is_eligible(self, envs_mod=envs, platform=current_platform):
            self.use_fused_qk_norm_rope_gate = True
            if not _HIT_LOGGED:
                _HIT_LOGGED = True
                logger.info(
                    "HCU enabled Core fused_qk_rmsnorm_rope_gate on "
                    "Qwen3NextAttention (heads=%s, kv_heads=%s, head_dim=%s, "
                    "rotary_dim=%s)",
                    getattr(self, "num_heads", None),
                    getattr(self, "num_kv_heads", None),
                    getattr(self, "head_dim", None),
                    getattr(getattr(self, "rotary_emb", None), "rotary_dim", None),
                )

    wrapped_init._hcu_fused_qk_rope_installed = True
    attn_cls.__init__ = wrapped_init
    return True


__all__ = ["install", "_is_eligible"]
