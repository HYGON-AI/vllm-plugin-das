# SPDX-License-Identifier: Apache-2.0
"""HCU fused HIP kernel integrations for Qwen4-35B-A3B (gfx936)."""

from __future__ import annotations

import functools
import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

_NEW_KERNEL_ROOT = "/jsyadmin/guanyu/qwen4-35b-a3b/new_kernel"


@functools.lru_cache(maxsize=1)
def _load_moe_shared_expert():
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_SHARED_EXPERT", "1") == "0":
        return None
    kdir = os.environ.get(
        "VLLM_HCU_SHARED_EXPERT_DIR",
        os.path.join(_NEW_KERNEL_ROOT, "moe_shared_expert_gated"),
    )
    if kdir and os.path.isdir(kdir) and kdir not in sys.path:
        sys.path.insert(0, kdir)
    try:
        from moe_shared_expert_gated import (
            fused_expert_gate_scale_add,
            fused_silu_mul_bf16,
        )
    except Exception as exc:
        logger.warning("Failed to load moe_shared_expert_gated: %s", exc)
        return None
    logger.info("Qwen4 enabled fused moe_shared_expert_gated (silu_mul + expert_gate_scale)")
    return fused_silu_mul_bf16, fused_expert_gate_scale_add


def install_moe_shared_expert_gated() -> None:
    """Patch Qwen2MoeMLP.forward to use W8A8-agnostic fused SiLU-mul + expert_gate_scale."""
    if os.environ.get("VLLM_HCU_QWEN4_FUSED_SHARED_EXPERT", "1") == "0":
        return
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

    if getattr(Qwen2MoeMLP.forward, "_hcu_fused_shared_expert", False):
        return

    loaded = _load_moe_shared_expert()
    if loaded is None:
        return
    fused_silu_mul_bf16, fused_expert_gate_scale_add = loaded
    orig_forward = Qwen2MoeMLP.forward

    @functools.wraps(orig_forward)
    def fused_forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.expert_gate is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and getattr(self.expert_gate, "weight", None) is not None
            and self.expert_gate.weight.dtype == torch.bfloat16
            and self.expert_gate.weight.shape[0] == 1
        ):
            gate_up, _ = self.gate_up_proj(x)
            out = fused_silu_mul_bf16(gate_up)
            out, _ = self.down_proj(out)
            out = fused_expert_gate_scale_add(x, self.expert_gate.weight, out)
            return out
        return orig_forward(self, x)

    fused_forward._hcu_fused_shared_expert = True
    Qwen2MoeMLP.forward = fused_forward
