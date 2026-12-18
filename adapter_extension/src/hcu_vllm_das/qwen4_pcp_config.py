# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Admission and policy helpers for Qwen4Exp long-context PCP on vLLM 0.33."""

from __future__ import annotations

from .environment import gdn_master_enabled, qwen4_pcp_gdn_prefix_scan_enabled

_QWEN4_PCP_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpMTP",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
    }
)


def qwen4_gdn_mode(config) -> str:
    if not gdn_master_enabled():
        # Inactive policy: neither the environment nor additional_config
        # may select the scan kernel. No head partition is installed either.
        return "head"
    options = getattr(config, "additional_config", None) or {}
    mode = options.get("qwen4_pcp_gdn_mode", "head")
    if mode not in ("replicated", "head", "prefix_scan"):
        raise ValueError(
            "qwen4_pcp_gdn_mode must be 'replicated', 'head' or 'prefix_scan'"
        )
    if qwen4_pcp_gdn_prefix_scan_enabled():
        return "prefix_scan"
    return mode


def is_qwen4_pcp(config) -> bool:
    model = getattr(config, "model_config", None)
    parallel = getattr(config, "parallel_config", None)
    archs = getattr(model, "architectures", None) or ()
    return (
        any(arch in _QWEN4_PCP_ARCHITECTURES for arch in archs)
        and getattr(parallel, "prefill_context_parallel_size", 1) > 1
        and gdn_master_enabled()
    )


def qwen4_gdn_head_size(config) -> int:
    if not is_qwen4_pcp(config):
        return 1
    mode = qwen4_gdn_mode(config)
    return config.parallel_config.prefill_context_parallel_size if mode == "head" else 1


def qwen4_qsa_mode(config) -> str:
    options = getattr(config, "additional_config", None) or {}
    mode = options.get("qwen4_pcp_qsa_mode", "local")
    if mode not in ("local", "replicated"):
        raise ValueError("qwen4_pcp_qsa_mode must be 'local' or 'replicated'")
    return mode


def validate_qwen4_pcp(config) -> None:
    if not gdn_master_enabled():
        raise ValueError("Qwen4 PCP requires VLLM_HCU_USE_CUSTOM_OPS=1")
    parallel = config.parallel_config
    model = config.model_config
    if not getattr(config, "use_v2_model_runner", True):
        raise ValueError("Qwen4 PCP requires Model Runner V2")
    if not model.enforce_eager:
        raise ValueError("Qwen4 PCP requires --enforce-eager")
    if parallel.tensor_parallel_size != 1:
        raise ValueError("Qwen4 PCP currently requires TP1; use PCP for prefill")
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("Qwen4 PCP requires PP1 and DCP1")
    if not parallel.enable_expert_parallel:
        raise ValueError("Qwen4 PCP requires expert parallelism")
    if model.is_multimodal_model and not getattr(
        model.multimodal_config, "language_model_only", False
    ):
        raise ValueError("Qwen4 PCP requires --language-model-only")
    if getattr(model.hf_text_config, "indexer_n_heads", None) is None:
        raise ValueError("Qwen4 PCP requires the QSA indexer")
    head_size = qwen4_gdn_head_size(config)
    qsa_mode = qwen4_qsa_mode(config)
    if any(
        getattr(model.hf_text_config, name) % head_size
        for name in ("linear_num_key_heads", "linear_num_value_heads")
    ):
        raise ValueError("Qwen4 GDN key/value heads must be divisible by PCP")
    spec = config.speculative_config
    if spec is not None:
        if spec.method != "mtp" or spec.draft_sample_method != "greedy":
            raise ValueError("Qwen4 PCP supports MTP with greedy draft sampling")
        if getattr(spec, "enable_adaptive_verification", False):
            raise ValueError("Qwen4 PCP MTP requires fixed verification")
    if config.lora_config is not None or getattr(parallel, "enable_eplb", False):
        raise ValueError("Qwen4 PCP does not support LoRA or EPLB")
    if (
        config.kv_transfer_config is not None
        and config.kv_transfer_config.kv_connector != "MooncakeConnector"
    ):
        raise ValueError("Qwen4 PCP KV transfer requires MooncakeConnector")
    # Serialize the effective policies before hashing/worker transport, including
    # defaults. Do not mutate a sidecar mapping shared with another config.
    options = dict(getattr(config, "additional_config", None) or {})
    options["qwen4_pcp_gdn_mode"] = qwen4_gdn_mode(config)
    options["qwen4_pcp_qsa_mode"] = qsa_mode
    config.additional_config = options
