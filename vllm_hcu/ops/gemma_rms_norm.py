# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import torch
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
import vllm_hcu.platforms.envs as henvs
from vllm_hcu.platforms.gemma_policy import fusion_requested

if fusion_requested():
    from vllm_hcu.ops import gemma_norm_quant
else:
    gemma_norm_quant = None


def _lightop_norm(x, residual, weight, eps, *, out=None):
    if residual is not None:
        from lightop.norm import gemma_fused_add_rmsnorm

        gemma_fused_add_rmsnorm(x, residual, weight, eps)
        return x
    from lightop.norm import gemma_rmsnorm

    if out is None:
        out = x.clone()
    gemma_rmsnorm(x, weight, eps, out=out)
    return out


@torch.library.custom_op("vllm_hcu::gemma_rms_norm", mutates_args=())
def _compiled_gemma_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> torch.Tensor:
    return _lightop_norm(x, None, weight, eps)


@_compiled_gemma_rms_norm.register_fake
def _compiled_gemma_rms_norm_fake(x, weight, eps):
    return torch.empty_like(x)


@torch.library.custom_op("vllm_hcu::gemma_add_rms_norm_", mutates_args=("x", "residual"))
def _compiled_gemma_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
) -> None:
    _lightop_norm(x, residual, weight, eps)


@_compiled_gemma_add_rms_norm.register_fake
def _compiled_gemma_add_rms_norm_fake(x, residual, weight, eps):
    return None


@GemmaRMSNorm.register_oot
class HcuGemmaRMSNorm(GemmaRMSNorm):
    def forward_hip(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        compiling = torch.compiler.is_compiling()
        if gemma_norm_quant is not None and not compiling and residual is not None:
            # Both operands can be overwritten without a version bump, even
            # when hooks or policy force this particular norm to fall back.
            gemma_norm_quant.discard(x)
            gemma_norm_quant.discard(residual)
        if not henvs.optional_custom_op_enabled(
            henvs.VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM
        ):
            return self.forward_native(x, residual)

        if gemma_norm_quant is not None:
            bound = getattr(self, "_hcu_gemma_bound", False)
            if bound:
                self._hcu_gemma_packed = None
            fuse_operand = (compiling == gemma_norm_quant.COMPILED_ENABLED
                            and (bound or not gemma_norm_quant.BOUND_ONLY)
                            and gemma_norm_quant.fusion_enabled(compiled=compiling)
                            and gemma_norm_quant.hooks_allow(self))
            if (fuse_operand and compiling
                    and gemma_norm_quant.supports_graph(x, residual, self.weight, self.variance_epsilon)):
                if residual is None:
                    output, q, scale = gemma_norm_quant.compiled_norm(x, self.weight, self.variance_epsilon)
                else:
                    q, scale = gemma_norm_quant.compiled_add_norm(x, residual, self.weight, self.variance_epsilon)
                    output = x
                if bound:
                    self._hcu_gemma_packed = (output, q, scale)
                return output if residual is None else (output, residual)
            if fuse_operand and not compiling:
                if (not torch.is_inference_mode_enabled()
                        and gemma_norm_quant.supports(x, residual, self.weight, self.variance_epsilon)):
                    output = gemma_norm_quant.apply(x, residual, self.weight, producer=self)
                    return output if residual is None else (output, residual)
        if compiling:
            if residual is None:
                return _compiled_gemma_rms_norm(x, self.weight, self.variance_epsilon)
            _compiled_gemma_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            return x, residual
        output = _lightop_norm(x, residual, self.weight, self.variance_epsilon)
        return output if residual is None else (output, residual)
