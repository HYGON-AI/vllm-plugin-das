# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import torch
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
import vllm_hcu.platforms.envs as henvs
from vllm_hcu.ops import gemma_norm_quant


@torch.library.custom_op("vllm_hcu::gemma_rms_norm", mutates_args=())
def _compiled_gemma_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float,
) -> torch.Tensor:
    from lightop.norm import gemma_rmsnorm

    out = x.clone()
    gemma_rmsnorm(x, weight, eps, out=out)
    return out


@_compiled_gemma_rms_norm.register_fake
def _compiled_gemma_rms_norm_fake(x, weight, eps):
    return torch.empty_like(x)


@torch.library.custom_op("vllm_hcu::gemma_add_rms_norm_", mutates_args=("x", "residual"))
def _compiled_gemma_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
) -> None:
    from lightop.norm import gemma_fused_add_rmsnorm

    gemma_fused_add_rmsnorm(x, residual, weight, eps)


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
        if henvs.optional_custom_op_enabled(
            henvs.VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM
        ):
            if getattr(self, "_hcu_gemma_bound", False):
                self._hcu_gemma_packed = None
            fuse_operand = ((not gemma_norm_quant.BOUND_ONLY
                             or getattr(self, "_hcu_gemma_bound", False))
                            and gemma_norm_quant.hooks_allow(self))
            if (gemma_norm_quant.fusion_enabled(compiled=True)
                    and torch.compiler.is_compiling()
                    and fuse_operand
                    and gemma_norm_quant.supports_graph(x, residual, self.weight, self.variance_epsilon)):
                if residual is None:
                    output, q, scale = gemma_norm_quant.compiled_norm(x, self.weight, self.variance_epsilon)
                else:
                    q, scale = gemma_norm_quant.compiled_add_norm(x, residual, self.weight, self.variance_epsilon)
                    output = x
                if getattr(self, "_hcu_gemma_bound", False):
                    self._hcu_gemma_packed = (output, q, scale)
                return output if residual is None else (output, residual)
            if (gemma_norm_quant.fusion_enabled() and not gemma_norm_quant.COMPILED_ENABLED
                    and fuse_operand and not torch.compiler.is_compiling()):
                gemma_norm_quant.discard(x)
                if (not torch.is_inference_mode_enabled()
                        and gemma_norm_quant.supports(x, residual, self.weight, self.variance_epsilon)):
                    output = gemma_norm_quant.apply(x, residual, self.weight, producer=self)
                    return output if residual is None else (output, residual)
            if torch.compiler.is_compiling():
                if residual is None:
                    return _compiled_gemma_rms_norm(x, self.weight, self.variance_epsilon)
                _compiled_gemma_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
                return x, residual
            from lightop.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm

            if residual is None:
                out = x.clone()
                gemma_rmsnorm(x, self.weight, self.variance_epsilon, out=out)
                return out
            else:
                gemma_fused_add_rmsnorm(x, residual, self.weight, self.variance_epsilon)
                return x, residual
        else:
            # vLLM 0.28.1 implements the portable fallback through IR ops in
            # ``forward_native``.  The private ``_forward_static_*`` helpers
            # used by older releases no longer exist, so delegating is both
            # the current ABI and the master-switch fallback path.
            return self.forward_native(x, residual)
