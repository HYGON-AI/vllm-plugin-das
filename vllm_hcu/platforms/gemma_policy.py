# SPDX-License-Identifier: Apache-2.0
"""Gemma graph policy shared by config validation and worker initialization."""

import os

from vllm_hcu.platforms import envs


def fusion_requested() -> bool:
    return os.environ.get("VLLM_HCU_GEMMA_NORM_QUANT", "0") == "1"


def requested_flags() -> tuple[bool, bool, bool, bool]:
    enabled = fusion_requested()
    compiled = enabled and os.environ.get("VLLM_HCU_GEMMA_NORM_QUANT_COMPILE", "0") == "1"
    bound = compiled and os.environ.get("VLLM_HCU_GEMMA_NORM_QUANT_BOUND_ONLY", "1") == "1"
    audit = os.environ.get("VLLM_HCU_GEMMA_NORM_QUANT_AUDIT", "0") == "1"
    return enabled, compiled, bound, audit


def custom_norm_enabled() -> bool:
    return envs.optional_custom_op_enabled(envs.VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM)


def fusion_available() -> bool:
    return (custom_norm_enabled() and envs.custom_quantization_gemm_enabled()
            and (envs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT or envs.VLLM_HCU_USE_FUSED_RMS_QUANT))


def graph_policy() -> dict[str, bool]:
    enabled, compiled, bound, audit = requested_flags()
    enabled = enabled and fusion_available()
    return {
        "custom_gemma_rms_norm": custom_norm_enabled(),
        "gemma_norm_quant": enabled,
        "gemma_norm_quant_compile": enabled and compiled,
        "gemma_norm_quant_bound_only": enabled and bound,
        "gemma_norm_quant_audit": enabled and audit,
    }
