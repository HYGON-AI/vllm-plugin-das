# SPDX-License-Identifier: Apache-2.0
"""HCU fused HIP kernel integrations for Qwen4-35B-A3B (gfx936)."""

from __future__ import annotations

import functools
import logging
import os
import sys

import torch

try:  # route through vLLM's handler so install receipts land in serve.log
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - vLLM always importable in production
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


@functools.lru_cache(maxsize=1)
def _load_boltops_hc_combine_norm():
    """BoltOPs `hc_combine_norm` row-split (v4) kernel, if importable.

    Enabled by default. On bs8/in32768/out64 (the only workload where the HC
    boundary is a measurable share of GPU time) a 2x2 arm experiment put both
    BOLTOPS=1 arms below both BOLTOPS=0 arms on TTFT, TPOT, median ITL,
    throughput and E2E latency: 1.0%-1.5% end to end. On bs32/in1024/out128 it
    is statistically inert (decode always falls back to Core, prefill's HC
    share is under this machine's run-to-run spread).
    """
    if os.environ.get("VLLM_HCU_HC_COMBINE_BOLTOPS", "1") != "1":
        return None
    try:
        from boltops.generic.triton import hc_combine_norm as mod
    except Exception as exc:
        logger.warning("Failed to load boltops hc_combine_norm: %s", exc)
        return None
    if not hasattr(mod, "_hc_combine_norm_row_split"):
        logger.warning("boltops hc_combine_norm has no row-split (v4) kernel")
        return None
    logger.info(
        "Qwen4 enabled boltops hc_combine_norm v4 (row-split) for N >= %s",
        getattr(mod, "_MIN_ROW_TOKENS", 256),
    )
    return mod


def _build_hc_combine_norm_dispatch(mod, orig):
    """Opaque op that picks boltops v4 for large rows and the Core kernel otherwise.

    The N threshold is evaluated inside the op so torch.compile sees a single
    opaque call instead of a SymInt branch in model code.
    """
    min_rows = int(getattr(mod, "_MIN_ROW_TOKENS", 256))
    # Measured on BW gfx936 (real dims, inside CUDA graph): v4 loses 9% at
    # N=256 (0.91x) and only wins from 320 up (1.13x-1.25x), so the vendor
    # 256 floor is raised unless the operator overrides it.
    min_rows = max(
        min_rows,
        int(os.environ.get("VLLM_HCU_HC_COMBINE_BOLTOPS_MIN_ROWS", "320")),
    )
    split_supported = getattr(mod, "_split_supported", None)
    row_split = mod._hc_combine_norm_row_split

    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "hc_combine_norm_v4"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::hc_combine_norm_v4",
            mutates_args=(),
        )
        def _hc_combine_norm_v4(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection_logits: torch.Tensor,
            norm_weight: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rows, dim = residual.shape
            if (
                rows >= min_rows
                and residual.is_contiguous()
                and (
                    split_supported is None
                    or split_supported(dim // hc_count)
                )
            ):
                return row_split(
                    residual,
                    block_output,
                    injection_logits,
                    norm_weight,
                    eps,
                    hc_count,
                )
            return orig(
                residual,
                block_output,
                injection_logits,
                norm_weight,
                eps,
                hc_count,
            )

        @_hc_combine_norm_v4.register_fake
        def _hc_combine_norm_v4_fake(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection_logits: torch.Tensor,
            norm_weight: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                residual.new_empty(residual.shape),
                residual.new_empty(residual.shape),
            )

    return torch.ops.hcu_das_qwen4.hc_combine_norm_v4


def install_hc_combine_norm_boltops() -> None:
    """Dispatch `hc_combine_norm` to BoltOPs v4 for prefill-sized batches.

    Core is never modified on disk: both the defining module (`ops.hc`) and the
    importing module (`hyperconnection`) are rebound here, and the Core kernel
    stays the fallback for every shape v4 does not support (decode included).
    """
    if os.environ.get("VLLM_HCU_HC_COMBINE_BOLTOPS", "1") == "0":
        return
    mod = _load_boltops_hc_combine_norm()
    if mod is None:
        return
    import vllm.models.qwen4_exp.amd.hyperconnection as hc_conn
    import vllm.models.qwen4_exp.amd.ops.hc as hc_mod

    if getattr(hc_mod.hc_combine_norm, "_hcu_boltops_v4", False):
        return

    orig = hc_mod.hc_combine_norm
    dispatch = _build_hc_combine_norm_dispatch(mod, orig)

    @functools.wraps(orig)
    def fused_hc_combine_norm(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return dispatch(
            residual,
            block_output,
            injection_logits,
            norm_weight,
            eps,
            hc_count,
        )

    fused_hc_combine_norm._hcu_boltops_v4 = True
    hc_mod.hc_combine_norm = fused_hc_combine_norm
    hc_conn.hc_combine_norm = fused_hc_combine_norm
    logger.info("Qwen4 patched hc_combine_norm -> boltops v4 dispatch")
