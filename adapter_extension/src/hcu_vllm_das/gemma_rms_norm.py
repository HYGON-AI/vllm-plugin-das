# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Optional eager LightOp GemmaRMSNorm; compiled execution stays with vLLM IR.

Qwen3.5 uses ``GemmaRMSNorm`` as its norm layer, so this OOT registration is
what makes the LightOp norm kernel reachable for that model family. The gate,
provider lifecycle and compile-factor plumbing mirror ``rms_norm.py``; only the
vendor entry points and the ``1 + weight`` convention differ.
"""

from __future__ import annotations

import torch

from vllm import envs
from vllm.model_executor.custom_op import get_cached_compilation_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.utils.torch_utils import direct_register_custom_op

from .environment import gemma_rms_norm_enabled

def _lightop() -> object:
    """Resolve the already-validated LightOp norm provider."""

    from .extension import get_lightop_gemma_norm

    return get_lightop_gemma_norm()


def _gemma_rms_norm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
    training: bool,
) -> torch.Tensor:
    del training  # The vLLM operator is inference-only.
    # The vendor kernel applies the Gemma ``1 + weight`` offset and the FP32
    # multiply internally, so the raw checkpoint weight is passed through.
    # Its default output aliases ``x``; provide one to keep the op functional.
    out = torch.empty_like(x)
    _lightop().gemma_rmsnorm(x, weight, variance_epsilon, out=out)
    return out


def _gemma_rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
    training: bool,
) -> torch.Tensor:
    del weight, variance_epsilon, training
    return torch.empty_like(x)


def _gemma_fused_add_rms_norm_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
) -> None:
    _lightop().gemma_fused_add_rmsnorm(x, residual, weight, variance_epsilon)


def _gemma_fused_add_rms_norm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    variance_epsilon: float,
) -> None:
    del x, residual, weight, variance_epsilon


direct_register_custom_op(
    op_name="hcu_gemma_rmsnorm_forward_lightop",
    op_func=_gemma_rms_norm_impl,
    mutates_args=[],
    fake_impl=_gemma_rms_norm_fake,
)

direct_register_custom_op(
    op_name="hcu_gemma_fused_add_rms_norm_lightop",
    op_func=_gemma_fused_add_rms_norm_impl,
    mutates_args=["x", "residual"],
    fake_impl=_gemma_fused_add_rms_norm_fake,
)


@GemmaRMSNorm.register_oot
class HcuGemmaRMSNorm(GemmaRMSNorm):
    """Select LightOp for compatible Gemma norm calls and otherwise use vLLM."""

    @classmethod
    def enabled(cls) -> bool:
        """Expose the default-enabled provider without hiding official enablement.

        ``CustomOp.dispatch_forward`` returns ``forward_native`` whenever this
        reports False, so the switch must be visible here -- not only inside
        the per-call gate.
        """

        # Preserve Core's directive validation and explicit native rollback.
        core_enabled = super().enabled()
        custom_ops = get_cached_compilation_config().custom_ops
        return core_enabled or (
            gemma_rms_norm_enabled() and f"-{cls.name}" not in custom_ops
        )

    def _can_use_lightop(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> bool:
        if not gemma_rms_norm_enabled() or envs.VLLM_BATCH_INVARIANT:
            return False
        if (
            not x.is_cuda
            or x.ndim < 1
            or self.weight.ndim != 1
            or self.weight.numel() == 0
            or x.dtype not in {torch.bfloat16, torch.float16}
            or x.shape[-1] != self.weight.shape[0]
            or not x.is_contiguous()
        ):
            return False

        weight = self.weight.data
        if (
            not weight.is_cuda
            or weight.device != x.device
            or not weight.is_contiguous()
            or weight.dtype != x.dtype
        ):
            return False
        if residual is not None and (
            not residual.is_cuda
            or residual.device != x.device
            or residual.shape != x.shape
            or residual.dtype != x.dtype
            or not residual.is_contiguous()
        ):
            return False
        return True

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Core owns compiler precision and fusion across residual chains.
        # Opaque eager vendor ops would force intermediate low-precision stores.
        if torch.compiler.is_compiling():
            return super().forward_cuda(x, residual)

        if not self._can_use_lightop(x, residual):
            return super().forward_cuda(x, residual)

        weight = self.weight.data
        if residual is None:
            return torch.ops.vllm.hcu_gemma_rmsnorm_forward_lightop(
                x,
                weight,
                self.variance_epsilon,
                self.training,
            )
        # Core Gemma norm is functional: EAGLE may retain an alias of either
        # input (including the layer-zero embedding). Own both output buffers.
        x, residual = x.clone(), residual.clone()
        torch.ops.vllm.hcu_gemma_fused_add_rms_norm_lightop(
            x,
            residual,
            weight,
            self.variance_epsilon,
        )
        return x, residual


HcuGemmaRMSNorm.name = GemmaRMSNorm.name


__all__ = ["HcuGemmaRMSNorm"]
