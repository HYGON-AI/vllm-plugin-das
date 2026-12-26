# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""VllmConfig adapters for HCU sidecar validation and graph buckets."""

from __future__ import annotations

import functools
import inspect
import logging
import os
from types import ModuleType
from typing import Any

from vllm_hcu.deepseek_v4_runtime import (
    is_deepseek_v4, is_dspark_enabled, model_architectures,
)
from vllm_hcu.patch.config import HcuFeatureConfig, get_hcu_config, set_hcu_config

from ._common import PatchCompatibilityError, apply_once, load_exact_module
from .patch_compilation_config import bind_hcu_config

_LOGGER = logging.getLogger(__name__)

TARGET_MODULE = "vllm.config.vllm"
PATCH_ID = "platform.core_fix.hcu_config.vllm"
TARGETS = (
    f"{TARGET_MODULE}.VllmConfig.with_hf_config",
    f"{TARGET_MODULE}.VllmConfig._set_cudagraph_sizes",
    f"{TARGET_MODULE}.VllmConfig._get_v2_model_runner_unsupported_features",
    f"{TARGET_MODULE}.VllmConfig._validate_v2_model_runner",
    "vllm.config.model.ModelConfig.get_model_arch_config",
    "vllm_hcu.platforms.hcu.HCUPlatform.check_and_update_config",
    f"{TARGET_MODULE}.VllmConfig._maybe_enable_breakable_cudagraph",
)
_MARKER = "_vllm_hcu_feature_config_patch_applied"
_QWEN3_VL_MODEL_DEFAULTS = ("vision_rope", "vision_bias", "qwen3_vl_mlp")
_QWEN3_VL_SWITCHES = (*_QWEN3_VL_MODEL_DEFAULTS, "qwen3_vl_phase_gemm")
_HCU_BREAKABLE_CUDAGRAPH_ARCHITECTURES = frozenset(
    {
        "HYV4ForCausalLM",
        "HYV4MTPModel",
        "DeepseekV4ForCausalLM",
        "Glm5NextForCausalLM",
        "Glm5NextForConditionalGeneration",
        "Glm5NextMTPModel",
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MTP",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeMTP",
    }
)
_REQUEST_CAPTURE_SIZES = (
    *range(1, 9),
    *range(10, 33, 2),
    *range(40, 65, 4),
    *range(72, 257, 8),
)


def _normalize_dspark_draft_deepep_topology(
    vllm_config: object,
    feature_config: HcuFeatureConfig,
) -> HcuFeatureConfig:
    """Reuse the target's distributed-MoE topology for DSpark layers.

    Official DSpark constructs a draft ``VllmConfig`` with
    ``SpeculativeConfig.draft_parallel_config`` while retaining the target's
    ``additional_config`` object.  Its generic draft config intentionally drops
    DP and EP, but the DeepSeek-V4 DSpark head contains three real MoE decoder
    layers.  Those layers must use the same DP/EP group for DeepEP or MegaMoE;
    otherwise DeepEP enters unsupported naive dispatch, while MegaMoE fails its
    required EP8 topology validation.

    Object identity distinguishes this internal clone from the target config.
    Reusing the target config is safe only when both tensor-parallel sizes are
    equal, which is also the only topology validated here.
    """

    kernel_config = getattr(vllm_config, "kernel_config", None)
    uses_megamoe = (
        getattr(kernel_config, "moe_backend", None) == "deep_gemm_mega_moe"
    )
    if (
        not (feature_config.deepep_auto or uses_megamoe)
        or not is_deepseek_v4(vllm_config)
    ):
        return feature_config
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if getattr(speculative_config, "method", None) != "dspark":
        return feature_config
    parallel_config = getattr(vllm_config, "parallel_config", None)
    draft_parallel_config = getattr(
        speculative_config, "draft_parallel_config", None
    )
    target_parallel_config = getattr(
        speculative_config, "target_parallel_config", None
    )
    if (
        parallel_config is not draft_parallel_config
        or draft_parallel_config is target_parallel_config
    ):
        return feature_config
    if target_parallel_config is None:
        raise PatchCompatibilityError(
            "DeepSeek-V4 DSpark distributed MoE requires "
            "SpeculativeConfig.target_parallel_config"
        )
    draft_tp = int(getattr(draft_parallel_config, "tensor_parallel_size", 1))
    target_tp = int(getattr(target_parallel_config, "tensor_parallel_size", 1))
    if draft_tp != target_tp:
        raise ValueError(
            "DeepSeek-V4 DSpark distributed MoE requires draft and target tensor "
            f"parallel sizes to match; got draft_tp={draft_tp}, "
            f"target_tp={target_tp}"
        )
    setattr(vllm_config, "parallel_config", target_parallel_config)
    return feature_config


def _normalize_hcu_breakable_cudagraph(vllm_config: object) -> None:
    """Restore upstream's graph-safe recurrent-model opt-ins on HCU."""

    if "VLLM_USE_BREAKABLE_CUDAGRAPH" in os.environ:
        return
    model_config = getattr(vllm_config, "model_config", None)
    architectures = set(getattr(model_config, "architectures", ()) or ())
    if not architectures & _HCU_BREAKABLE_CUDAGRAPH_ARCHITECTURES:
        return
    if bool(getattr(model_config, "enforce_eager", False)):
        return
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"


def _wrap_maybe_enable_breakable_cudagraph(maybe_enable: Any) -> Any:
    """Opt HCU recurrent models into upstream breakable CUDA graphs."""

    @functools.wraps(maybe_enable)
    def hcu_maybe_enable(self) -> Any:
        _normalize_hcu_breakable_cudagraph(self)
        return maybe_enable(self)

    return hcu_maybe_enable


def _require_hcu_pcp_attribute(owner: object, name: str, owner_name: str) -> Any:
    try:
        return getattr(owner, name)
    except AttributeError as exc:
        raise PatchCompatibilityError(
            f"HCU PCP requires {owner_name}.{name} in vLLM 0.25.1"
        ) from exc


def _hy4_pcp_topology(parallel_config: object) -> tuple[int, int, int]:
    """Identify the validated eight-card Hy4 PCP layouts."""
    return (
        int(
            _require_hcu_pcp_attribute(
                parallel_config, "tensor_parallel_size", "ParallelConfig"
            )
        ),
        int(
            _require_hcu_pcp_attribute(
                parallel_config, "prefill_context_parallel_size", "ParallelConfig"
            )
        ),
        int(
            _require_hcu_pcp_attribute(
                parallel_config, "pipeline_parallel_size", "ParallelConfig"
            )
        ),
    )


def _require_hy4_pcp8_contract(vllm_config: object) -> None:
    """Admit only the hardware-gated Hy4 PCP8 MTP3 configuration."""

    speculative_config = _require_hcu_pcp_attribute(
        vllm_config, "speculative_config", "VllmConfig"
    )
    if (
        speculative_config is None
        or _require_hcu_pcp_attribute(
            speculative_config, "method", "SpeculativeConfig"
        )
        != "mtp"
        or int(
            _require_hcu_pcp_attribute(
                speculative_config,
                "num_speculative_tokens",
                "SpeculativeConfig",
            )
        )
        != 3
    ):
        raise ValueError("HY V4 PCP8 requires checkpoint-native MTP3.")

    parallel_config = _require_hcu_pcp_attribute(
        vllm_config, "parallel_config", "VllmConfig"
    )
    kernel_config = _require_hcu_pcp_attribute(
        vllm_config, "kernel_config", "VllmConfig"
    )
    cache_config = _require_hcu_pcp_attribute(
        vllm_config, "cache_config", "VllmConfig"
    )
    if bool(getattr(parallel_config, "enable_eplb", False)):
        raise ValueError("HY V4 PCP8 does not support EPLB.")
    expert_backend = (
        _require_hcu_pcp_attribute(
            parallel_config, "all2all_backend", "ParallelConfig"
        ),
        _require_hcu_pcp_attribute(
            kernel_config, "moe_backend", "KernelConfig"
        ),
    )
    if (
        expert_backend not in {
            ("deepep_high_throughput", "deep_gemm"),
            ("allgather_reducescatter", "aiter"),
        }
        or _require_hcu_pcp_attribute(
            cache_config, "cache_dtype", "CacheConfig"
        )
        not in ("fp8_e4m3", "fp8_ds_mla")
    ):
        raise ValueError(
            "HY V4 PCP8 requires DeepEP HT with DeepGEMM or "
            "allgather_reducescatter with AITER, and FP8 E4M3 KV."
        )
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    attention_config = _require_hcu_pcp_attribute(
        vllm_config, "attention_config", "VllmConfig"
    )
    if (
        _require_hcu_pcp_attribute(
            attention_config, "backend", "AttentionConfig"
        )
        != AttentionBackendEnum.FLASHMLA_SPARSE
    ):
        raise ValueError(
            "HY V4 PCP8 requires the FLASHMLA_SPARSE attention backend."
        )
    from vllm_hcu.platforms import envs as hcu_envs

    gate_shard_enabled = hcu_envs.linear_gate_pcp_shard_enabled(
        tp_size=int(parallel_config.tensor_parallel_size),
        pcp_size=int(parallel_config.prefill_context_parallel_size),
        pp_size=int(parallel_config.pipeline_parallel_size),
    )
    if not gate_shard_enabled:
        if not hcu_envs.custom_ops_enabled():
            raise ValueError(
                "HY V4 PCP8 requires effective linear_gate PCP sharding, "
                "but VLLM_HCU_USE_CUSTOM_OPS=0 disables it."
            )
        raise ValueError(
            "HY V4 PCP8 requires effective linear_gate PCP sharding; set "
            "VLLM_HCU_ENABLE_LINEAR_GATE_PCP_SHARD=1 to avoid replicated "
            "linear_gate weights exhausting KV-cache memory."
        )


def is_glm53_pcp(vllm_config: object) -> bool:
    model = getattr(vllm_config, "model_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    return (
        getattr(model, "architectures", None)
        in (["Glm5NextForConditionalGeneration"], ["Glm5NextForCausalLM"])
        and getattr(parallel, "prefill_context_parallel_size", 1) > 1
    )


def _is_glm53_mtp_pcp(vllm_config: object) -> bool:
    model = getattr(vllm_config, "model_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    return (
        getattr(model, "architectures", None) == ["Glm5NextMTPModel"]
        and getattr(parallel, "prefill_context_parallel_size", 1) > 1
    )


def _require_glm53_pcp_contract(vllm_config: object) -> None:
    from vllm_hcu.v1.glm53_kda_cp_config import validate_glm53_pcp_topology

    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    validate_glm53_pcp_topology(vllm_config)
    mm = getattr(model, "multimodal_config", None)
    if model.is_multimodal_model and not getattr(mm, "language_model_only", False):
        raise ValueError("GLM-5.3 PCP baseline requires --language-model-only.")
    if not model.use_mla or not model.is_hybrid:
        raise ValueError("GLM-5.3 PCP requires the MLA/KDA hybrid model.")
    # Built-in MTP uses the restored global batch in the HCU V2 runner.
    # The shared PCP contract below validates method='mtp' and 1..3 tokens.
    if getattr(parallel, "enable_eplb", False):
        raise ValueError("GLM-5.3 PCP baseline does not support EPLB.")


def _require_glm53_mtp_pcp_contract(vllm_config: object) -> None:
    from vllm_hcu.v1.glm53_kda_cp_config import validate_glm53_pcp_topology

    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    validate_glm53_pcp_topology(vllm_config)
    if not model.use_mla:
        raise ValueError("GLM-5.3 MTP PCP requires the built-in MLA draft layer.")
    if getattr(parallel, "enable_eplb", False):
        raise ValueError("GLM-5.3 MTP PCP does not support EPLB.")


def _require_mrv2_pcp_contract(vllm_config: object) -> None:
    """Reject every Model Runner V2 PCP configuration outside HCU support."""

    if not _require_hcu_pcp_attribute(
        vllm_config, "use_v2_model_runner", "VllmConfig"
    ):
        raise ValueError("HCU PCP requires Model Runner V2.")

    model_config = _require_hcu_pcp_attribute(
        vllm_config, "model_config", "VllmConfig"
    )
    parallel_config = _require_hcu_pcp_attribute(
        vllm_config, "parallel_config", "VllmConfig"
    )
    cache_config = _require_hcu_pcp_attribute(
        vllm_config, "cache_config", "VllmConfig"
    )

    architectures = _require_hcu_pcp_attribute(
        model_config, "architectures", "ModelConfig"
    )
    use_mla = bool(
        _require_hcu_pcp_attribute(model_config, "use_mla", "ModelConfig")
    )
    from vllm_hcu.v1.dsa_cache_layer_split import is_hcu_dsa_mla_model

    is_dsa_mla = is_hcu_dsa_mla_model(model_config)
    is_glm52 = architectures == ["GlmMoeDsaForCausalLM"]
    is_hy4 = architectures == ["HYV4ForCausalLM"]
    is_dsv4 = architectures in (
        ["DeepseekV4ForCausalLM"], ["DeepSeekV4MTPModel"]
    )
    is_glm53 = is_glm53_pcp(vllm_config)
    is_glm53_mtp = _is_glm53_mtp_pcp(vllm_config)
    # Arithmetic admission is relaxed for GLM5Next, not every runtime path.
    # Keep graph capture and combined DP/PCP dispatch behind their own guards.
    relaxed_glm53_topology = is_glm53 or is_glm53_mtp
    if is_glm53:
        _require_glm53_pcp_contract(vllm_config)
    if is_glm53_mtp:
        _require_glm53_mtp_pcp_contract(vllm_config)
    if use_mla and not (
        is_dsa_mla or is_glm52 or is_hy4 or is_glm53 or is_glm53_mtp or is_dsv4
    ):
        raise ValueError(
            "HCU MLA PCP only supports a registered DSA MLA family, "
            "GlmMoeDsaForCausalLM, HYV4ForCausalLM, DeepseekV4ForCausalLM, "
            "DeepSeekV4MTPModel, or the GLM-5.3 PCP contract."
        )
    if is_dsv4:
        if not use_mla:
            raise ValueError("DeepSeek V4 PCP requires sparse MLA.")
        if getattr(parallel_config, "cp_kv_cache_interleave_size", 1) != 1:
            raise ValueError("DeepSeek V4 PCP requires Full KV without interleaving.")
    if is_glm52 and not use_mla:
        raise ValueError("GLM-5.2 PCP requires MLA or sparse MLA.")
    if is_hy4 and not use_mla:
        raise ValueError("HY V4 PCP requires sparse MLA.")
    if not use_mla:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        attention_config = _require_hcu_pcp_attribute(
            vllm_config, "attention_config", "VllmConfig"
        )
        attention_backend = _require_hcu_pcp_attribute(
            attention_config, "backend", "AttentionConfig"
        )
        if attention_backend != AttentionBackendEnum.FLASH_ATTN:
            raise ValueError(
                "FlashAttention GQA PCP only supports FLASH_ATTN attention backend."
            )
    if not use_mla and _require_hcu_pcp_attribute(
        model_config, "is_hybrid", "ModelConfig"
    ):
        raise ValueError(
            "FlashAttention PCP does not support hybrid KV cache groups."
        )
    hy4_topology = _hy4_pcp_topology(parallel_config) if is_hy4 else None
    if is_hy4 and hy4_topology not in {(4, 2, 1), (1, 4, 2), (1, 8, 1)}:
        raise ValueError(f"HY V4 PCP topology is not validated: {hy4_topology}")
    if is_hy4 and hy4_topology == (1, 8, 1):
        _require_hy4_pcp8_contract(vllm_config)
    if _require_hcu_pcp_attribute(
        parallel_config, "pipeline_parallel_size", "ParallelConfig"
    ) != 1 and hy4_topology != (1, 4, 2) and not relaxed_glm53_topology:
        raise ValueError("HCU PCP does not support pipeline parallelism.")
    dcp_size = int(
        _require_hcu_pcp_attribute(
            parallel_config, "decode_context_parallel_size", "ParallelConfig"
        )
    )
    if use_mla and dcp_size != 1 and not relaxed_glm53_topology:
        raise ValueError("GLM-5.2 PCP does not support decode context parallelism.")
    if not use_mla and dcp_size != 1:
        raise ValueError(
            "FlashAttention PCP does not support decode context parallelism."
        )
    if _require_hcu_pcp_attribute(
        parallel_config, "data_parallel_size", "ParallelConfig"
    ) != 1 and not relaxed_glm53_topology:
        raise ValueError("HCU PCP does not support data parallelism.")
    if relaxed_glm53_topology and _require_hcu_pcp_attribute(
        parallel_config, "data_parallel_size", "ParallelConfig"
    ) > 1 and not _require_hcu_pcp_attribute(
        parallel_config, "enable_expert_parallel", "ParallelConfig"
    ):
        # PCP gathers expand token rows before MoE dispatch. Without EP, the
        # native DP split sizes still describe the pre-gather local rows.
        raise ValueError(
            "GLM-5.3 DP+PCP without expert parallelism is not supported; "
            "enable expert parallelism or use DP1."
        )
    if use_mla and not relaxed_glm53_topology and not _require_hcu_pcp_attribute(
        parallel_config, "enable_expert_parallel", "ParallelConfig"
    ):
        raise ValueError("GLM-5.2 PCP requires expert parallelism.")
    if use_mla and not relaxed_glm53_topology and not _require_hcu_pcp_attribute(
        model_config, "enforce_eager", "ModelConfig"
    ):
        raise ValueError("GLM-5.2 PCP requires eager execution without graphs.")
    if relaxed_glm53_topology and not _require_hcu_pcp_attribute(
        model_config, "enforce_eager", "ModelConfig"
    ):
        # Breakable graph capture uses local dummy rows, while real PCP
        # prefill supplies global KDA metadata. CompilationMode.NONE alone
        # does not disable that PIECEWISE capture/replay path.
        raise ValueError(
            "GLM-5.3 PCP requires eager execution without graphs; "
            "use --enforce-eager until PCP graph capture/replay is adapted."
        )
    speculative_config = _require_hcu_pcp_attribute(
        vllm_config, "speculative_config", "VllmConfig"
    )
    if speculative_config is not None:
        if not use_mla:
            raise ValueError(
                "FlashAttention PCP does not support speculative decoding or MTP."
            )
        method = _require_hcu_pcp_attribute(
            speculative_config, "method", "SpeculativeConfig"
        )
        if method != "mtp":
            raise ValueError("GLM-5.2 PCP only supports built-in MTP.")
        num_speculative_tokens = _require_hcu_pcp_attribute(
            speculative_config,
            "num_speculative_tokens",
            "SpeculativeConfig",
        )
        if num_speculative_tokens not in (1, 2, 3):
            raise ValueError(
                "GLM-5.2 PCP+MTP requires one to three speculative tokens."
            )
        if is_hy4 and hy4_topology == (1, 4, 2) and num_speculative_tokens != 2:
            raise ValueError("HY V4 PP2 PCP+MTP requires exactly two draft tokens.")
    if _require_hcu_pcp_attribute(vllm_config, "lora_config", "VllmConfig") is not None:
        raise ValueError("HCU PCP does not support LoRA.")
    if _require_hcu_pcp_attribute(
        model_config, "is_multimodal_model", "ModelConfig"
    ) and not is_glm53:
        raise ValueError("HCU PCP does not support multimodal models.")
    if _require_hcu_pcp_attribute(
        cache_config, "kv_offloading_size", "CacheConfig"
    ) is not None:
        raise ValueError("HCU PCP does not support KV offload.")

    kv_transfer_config = _require_hcu_pcp_attribute(
        vllm_config, "kv_transfer_config", "VllmConfig"
    )
    kv_connector = None
    if kv_transfer_config is not None:
        kv_connector = _require_hcu_pcp_attribute(
            kv_transfer_config, "kv_connector", "KVTransferConfig"
        )
    if kv_transfer_config is not None and (
        is_hy4 or is_dsa_mla or kv_connector is not None
    ):
        if not (
            is_dsa_mla
            and kv_connector == "MooncakeConnector"
            and getattr(kv_transfer_config, "kv_role", None) == "kv_producer"
            and getattr(kv_transfer_config, "kv_connector_module_path", None)
            is None
        ):
            raise ValueError(
                "HCU PCP P/D disaggregation requires a supported DSA MLA "
                "producer with the registered MooncakeConnector, "
                "kv_role='kv_producer', and no custom connector module."
            )

    feature_config = get_hcu_config(vllm_config)
    if feature_config.enable_lightly_cp:
        raise ValueError("HCU PCP does not support lightly-CP.")
    if feature_config.enable_multi_layers_mtp:
        if use_mla:
            raise ValueError("GLM-5.2 PCP does not support HCU multi-layer MTP.")
        raise ValueError("FlashAttention PCP does not support multi-layer MTP.")


def _validate_hcu_pcp_scope(vllm_config: object) -> bool:
    """Return whether this configuration is in the HCU PCP support scope."""

    parallel_config = _require_hcu_pcp_attribute(
        vllm_config, "parallel_config", "VllmConfig"
    )
    pcp_size = _require_hcu_pcp_attribute(
        parallel_config, "prefill_context_parallel_size", "ParallelConfig"
    )
    if pcp_size <= 1:
        return False

    _require_mrv2_pcp_contract(vllm_config)
    return True


def _resolve_qwen4_exp_hc_sp(vllm_config: object, requested: bool) -> bool:
    """Fall back to the replicated HC layout where HC SP is unsupported.

    LoRA's per-token adapter metadata covers the full batch, not the local HC
    SP shard, and the compiler sequence-parallel pass rewrites the same TP
    reduction boundaries. HC SP is on by default, so fall back instead of
    rejecting the configuration.
    """
    if not requested:
        return False
    blockers = []
    if getattr(vllm_config, "lora_config", None) is not None:
        blockers.append("LoRA")
    compilation_config = getattr(vllm_config, "compilation_config", None)
    pass_config = getattr(compilation_config, "pass_config", None)
    if getattr(pass_config, "enable_sp", False):
        blockers.append("compilation pass_config.enable_sp")
    if not blockers:
        return True
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_config, "use_sequence_parallel_moe", False):
        _LOGGER.warning(
            "Qwen4Exp HC sequence parallelism is incompatible with %s; "
            "using the replicated HC layout",
            " and ".join(blockers),
        )
    return False


def _validate_dspark_pd_scope(vllm_config: object) -> None:
    """Allow only the validated DeepSeek-V4 Mooncake DSpark P/D path."""

    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    connector = getattr(kv_transfer_config, "kv_connector", None)
    if not is_dspark_enabled(vllm_config) or connector is None:
        return

    if connector == "MooncakeConnector" and is_deepseek_v4(vllm_config):
        return
    # DecodeBenchConnector is an OFFLINE decode-bench connector: it only fills
    # the local KV cache with synthetic values and never talks to a P/D peer,
    # so it cannot break the validated disaggregation path. Opt-in via env to
    # keep bench workflows reproducible outside the Mooncake setup.
    if (
        connector == "DecodeBenchConnector"
        and os.environ.get("VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH", "0") == "1"
    ):
        return
    architectures = getattr(
        getattr(vllm_config, "model_config", None), "architectures", ()
    )
    raise ValueError(
        "DeepSeek-V4 DSpark P/D disaggregation on HCU supports only "
        f"MooncakeConnector; got connector={connector!r}, "
        f"architectures={architectures!r}."
    )


def normalize_glm53_feature_scope(
    vllm_config: object, feature_config: HcuFeatureConfig,
) -> HcuFeatureConfig:
    """Apply the same effective scope to validation and EngineArgs retention.

    Shared launch configs may explicitly request these GLM-only policies for
    another model or PCP1. They are no-ops there, not lost user requests.
    Keep None unresolved only when the policy can actually be used.
    """
    target_pcp = is_glm53_pcp(vllm_config)
    spec = getattr(vllm_config, "speculative_config", None)
    return feature_config.with_updates(
        glm53_kda_cp_head_shard=(
            feature_config.glm53_kda_cp_head_shard if target_pcp else False
        ),
        glm53_pcp_mtp_sync=(
            feature_config.glm53_pcp_mtp_sync
            if target_pcp and getattr(spec, "method", None) == "mtp" else False
        ),
    )


def _resolve_glm53_pcp_mtp_sync(
    vllm_config: object, feature_config: HcuFeatureConfig,
) -> bool:
    """Resolve collective participation once, then retain the serialized policy."""
    spec = getattr(vllm_config, "speculative_config", None)
    if not is_glm53_pcp(vllm_config) or getattr(spec, "method", None) != "mtp":
        return False
    enabled = feature_config.glm53_pcp_mtp_sync
    if enabled is None:
        value = os.environ.get("VLLM_HCU_GLM53_PCP_MTP_SYNC", "1")
        if value not in ("0", "1"):
            raise ValueError("VLLM_HCU_GLM53_PCP_MTP_SYNC must be 0 or 1")
        enabled = value == "1"
    from vllm_hcu.v1.glm53_kda_cp_config import validate_glm53_mtp_sync_contract

    # Reject unsupported sampling before engine startup allocates model/KV
    # memory. Revalidate frozen True policies as well as initial env requests.
    validate_glm53_mtp_sync_contract(vllm_config, enabled)
    return enabled


class _ResolvedHcuPayload(dict):
    """Keep provenance local to the engine, outside the public hash inputs."""

    # A full pickle/deepcopy preserves shared references. vLLM replace() also
    # carries the compilation config through with_hf_config(). Use its small
    # custom_ops list as the identity token, not the whole compilation config
    # (whose static_forward_context can hold model layers).
    __slots__ = ("owner", "switches")

    def matches(self, vllm_config: object) -> bool:
        # copy.copy() retains the owner even if the caller edits a switch.
        # Plain dataclass reconstruction can also omit both private slots.
        return (
            getattr(self, "owner", None) is _policy_owner(vllm_config)
            and getattr(self, "switches", None)
            == tuple(self.get(name) for name in _QWEN3_VL_SWITCHES)
        )


def _policy_owner(vllm_config: object) -> object:
    compilation = getattr(vllm_config, "compilation_config", None)
    custom_ops = getattr(compilation, "custom_ops", None)
    return custom_ops if custom_ops is not None else compilation


def apply_qwen3_vl_master(feature_config: HcuFeatureConfig) -> HcuFeatureConfig:
    """Gate explicit requests, leaving model defaults for platform validation."""
    from vllm_hcu.platforms.envs import custom_ops_enabled

    if custom_ops_enabled():
        return feature_config
    disabled = {
        name: False
        for name in _QWEN3_VL_SWITCHES
        if getattr(feature_config, name) is True
    }
    return feature_config.with_updates(**disabled) if disabled else feature_config


def validate_and_update_hcu_config(vllm_config: object) -> HcuFeatureConfig:
    """Validate cross-config invariants and bind the compilation adapter."""

    _validate_hcu_pcp_scope(vllm_config)
    from vllm_hcu.v1.dsa_cache_layer_split import validate_dsa_cache_layer_split

    validate_dsa_cache_layer_split(vllm_config)
    from vllm_hcu.models.hy_v4.dcp_config import validate_hy4_dcp_config

    validate_hy4_dcp_config(vllm_config)
    _validate_dspark_pd_scope(vllm_config)
    feature_config = get_hcu_config(vllm_config)
    incoming_feature_config = feature_config
    additional = getattr(vllm_config, "additional_config", None) or {}
    payload = additional.get("hcu")
    frozen = isinstance(payload, _ResolvedHcuPayload) and payload.matches(vllm_config)
    if not frozen:
        feature_config = apply_qwen3_vl_master(feature_config)
    feature_config = _normalize_dspark_draft_deepep_topology(
        vllm_config, feature_config
    )
    feature_config = normalize_glm53_feature_scope(vllm_config, feature_config)
    from vllm_hcu.platforms import envs as hcu_envs
    from vllm_hcu.v1.glm53_kda_cp_config import (
        glm53_kda_cp_head_shard_enabled,
    )

    updates: dict[str, str | bool] = {
        # The Qwen3 forward wrapper closes over this effective policy. Persist
        # the exact same master-and-child result before VllmConfig.compute_hash
        # so feature-off and feature-on AOT graphs cannot share a cache entry.
        "fused_qwen3_rms_rope": hcu_envs.fused_qwen3_rms_rope_enabled(),
        "qwen4_exp_hc_sp": _resolve_qwen4_exp_hc_sp(
            vllm_config, hcu_envs.qwen4_exp_hc_sp_enabled()
        ),
        # Kimi-K3 SP row sharding: persist the same master-and-child result
        # the SP patch enablement honors, so toggling VLLM_HCU_K3_SP_MOE
        # across restarts cannot load the opposite mode's AOT graph (on mode
        # rewires o_proj.reduce_results and registers the hcu_k3_sp_* ops).
        "k3_sp_moe": hcu_envs.k3_sp_moe_enabled(),
        # This changes KDA parameter/state shapes and adds PCP reductions.
        # Freeze the effective mode before hashing, including feature-off.
        # Revalidation of a serialized worker config keeps its frozen value.
        "glm53_kda_cp_head_shard": (
            glm53_kda_cp_head_shard_enabled(vllm_config)
            if is_glm53_pcp(vllm_config) else False
        ),
        # Collective participation must be identical on every PCP worker.
        # Never resolve this policy again from a worker-local environment.
        "glm53_pcp_mtp_sync": _resolve_glm53_pcp_mtp_sync(
            vllm_config, feature_config,
        ),
        "dp_int8_allgather": hcu_envs.dp_int8_allgather_enabled(),
    }
    if not frozen:
        # Resolve defaults only on the original engine. Workers and text-only
        # with_hf_config() clones inherit the policy used for the AOT key.
        model = getattr(vllm_config, "model_config", None)
        hf_config = getattr(model, "hf_config", None)
        default = (
            getattr(hf_config, "model_type", None) == "qwen3_vl"
            and hcu_envs.custom_ops_enabled()
        )
        for name in _QWEN3_VL_MODEL_DEFAULTS:
            if getattr(feature_config, name) is None:
                updates[name] = default
    if feature_config.hcu_flash_attn_mode is None:
        # Persist the resolved sub-mode before vLLM computes compilation cache
        # hashes. Classic, CUTLASS, and CUSTOM do not share a KV-cache ABI.
        updates["hcu_flash_attn_mode"] = hcu_envs.resolve_hcu_flash_attn_mode(None)
    feature_config = feature_config.with_updates(**updates)
    glm53_policy_changed = any(
        getattr(incoming_feature_config, name) is not None
        and getattr(incoming_feature_config, name) != getattr(feature_config, name)
        for name in ("glm53_kda_cp_head_shard", "glm53_pcp_mtp_sync")
    )
    # Direct VllmConfig construction can share the caller's request too.
    # Preserve GLM PCP and DSpark's shared mappings for unrelated configs.
    # Phase dispatch has a concrete False default. Only an opt-in counts
    # as a request, unlike the tri-state switches with model defaults.
    isolate_request = not frozen and (
        incoming_feature_config.qwen3_vl_phase_gemm
        or any(
            getattr(incoming_feature_config, name) is not None
            for name in _QWEN3_VL_MODEL_DEFAULTS
        )
        or not (is_glm53_pcp(vllm_config) or is_dspark_enabled(vllm_config))
    )
    if isolate_request or glm53_policy_changed or getattr(
        getattr(vllm_config, "model_config", None), "architectures", None,
    ) == ["Glm5NextMTPModel"]:
        # Native with_hf_config()/replace() shares the target's additional_config.
        # A PCP1/non-MTP/other-model clone can change effective policy too, not
        # just the built-in draft. Never write a re-scoped frozen policy back
        # into its source config after the source's mode/hash/shapes are frozen.
        # Copy the outer mapping only: set_hcu_config replaces the whole HCU
        # payload, while unrelated values retain their existing identities.
        # Always isolate MTP clones, including unresolved-policy payloads.
        additional_config = getattr(vllm_config, "additional_config", None)
        if additional_config is not None:
            vllm_config.additional_config = dict(additional_config)
    # Persist every resolved graph policy so it enters vLLM's compilation hash.
    set_hcu_config(vllm_config, feature_config)

    feature_config = bind_hcu_config(vllm_config)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    kernel_config = getattr(vllm_config, "kernel_config", None)

    if getattr(kernel_config, "moe_backend", None) == "aiter":
        compilation_config = getattr(vllm_config, "compilation_config", None)
        if compilation_config is None:
            raise PatchCompatibilityError(
                "AITER MoE requires VllmConfig.compilation_config"
            )
        # Match the validated v0.25 HCU graph topology. AITER MoE must remain
        # inside the captured graph. Splitting either the nested AITER op or an
        # official outer MoE op executes AITER eagerly on the graph-builder
        # side stream and faults in MoeSortingMultiPhaseKernel.
        compilation_config.use_inductor_graph_partition = False
        # Official main enables padding-token skipping by default and represents
        # skipped routes with expert id -1. The self-developed HCU AITER sorting
        # kernel does not implement that sentinel contract. Normalize the
        # official switch before EngineCore workers are spawned; this preserves
        # the validated v0.25 routing semantics without a user environment knob.
        os.environ["VLLM_MOE_SKIP_PADDING"] = "0"

    # Upstream AITER ScaledMM kernels still gate their support checks on the
    # ROCm environment switches even when the public linear-backend selector
    # explicitly requests AITER. Normalize that legacy contract in the parent
    # process so spawned workers see it without requiring user-side env vars.
    if getattr(kernel_config, "linear_backend", None) == "aiter":
        os.environ["VLLM_ROCM_USE_AITER"] = "1"
        os.environ["VLLM_ROCM_USE_AITER_LINEAR"] = "1"

    if parallel_config is not None:
        setattr(
            parallel_config,
            "_vllm_hcu_deepep_auto",
            feature_config.deepep_auto,
        )
    if feature_config.deepep_auto:
        if parallel_config is None:
            raise PatchCompatibilityError(
                "deepep_auto requires VllmConfig.parallel_config"
            )
        if getattr(parallel_config, "all2all_backend", None) != "deepep_low_latency":
            raise ValueError(
                "HCU deepep_auto must be normalized to the vLLM 0.25 "
                "deepep_low_latency configuration contract"
            )
        # Static EPLB loads every physical expert directly from the
        # checkpoint before either layout is packed and never rearranges.
        if (
            getattr(parallel_config, "enable_eplb", False)
            and feature_config.expert_map_path is None
        ):
            raise ValueError(
                "deepep_auto with EPLB is not supported because the HT and "
                "LL expert weight layouts cannot be rebalanced atomically; "
                "use a static expert_map_path instead"
            )
        # Only V4 restores global prefill phase evidence for PCP-only auto.
        # Its native MTP draft runs against the restored global target batch.
        # Other PCP models can disagree on HT/LL when a shard has no queries.
        supports_pcp_only_auto = (
            int(getattr(parallel_config, "prefill_context_parallel_size", 1)) > 1
            and not {"DeepseekV4ForCausalLM", "DeepSeekV4MTPModel"}.isdisjoint(
                model_architectures(vllm_config)
            )
        )
        if (
            int(getattr(parallel_config, "data_parallel_size", 1)) <= 1
            and not supports_pcp_only_auto
        ):
            raise ValueError(
                "HCU deepep_auto requires data_parallel_size > 1; "
                "the PCP-only exception requires DeepSeek V4 or its native "
                "MTP draft with prefill_context_parallel_size > 1."
            )
        if not getattr(parallel_config, "enable_expert_parallel", False):
            raise ValueError(
                "HCU deepep_auto requires enable_expert_parallel=True."
            )
        if bool(getattr(parallel_config, "use_ubatching", False)):
            raise ValueError(
                "deepep_auto with ubatching is not supported because HT/LL "
                "delegate selection is not invocation-local"
            )
        if feature_config.moe_backend not in ("auto", "deep_gemm"):
            raise ValueError(
                "deepep_auto requires HCU moe_backend='auto' or "
                "'deep_gemm'"
            )

    if feature_config.enable_lightly_cp:
        if model_config is None:
            raise PatchCompatibilityError(
                "Lightly-CP requires VllmConfig.model_config"
            )
        if not getattr(model_config, "enforce_eager", False):
            raise ValueError(
                "Lightly context parallel currently only supports eager mode."
            )
        if parallel_config is None:
            raise PatchCompatibilityError(
                "Lightly-CP requires VllmConfig.parallel_config"
            )
        if getattr(parallel_config, "decode_context_parallel_size", 1) > 1:
            raise ValueError(
                "Lightly context parallel and DCP cannot be enabled simultaneously."
            )

    if feature_config.moe_backend == "deep_gemm":
        if kernel_config is None:
            raise PatchCompatibilityError(
                "deep_gemm requires VllmConfig.kernel_config"
            )
        upstream_backend = getattr(kernel_config, "moe_backend", None)
        if upstream_backend != "deep_gemm":
            raise ValueError(
                "HCU sidecar selects deep_gemm but official "
                "KernelConfig.moe_backend must match 'deep_gemm'; got "
                f"{upstream_backend!r}"
            )
    # vLLM replace() treats every attribute in vars(config) as a dataclass
    # field. Keep provenance inside our own sidecar, only after validation.
    additional = vllm_config.additional_config
    payload = _ResolvedHcuPayload(additional["hcu"])
    payload.owner = _policy_owner(vllm_config)
    payload.switches = tuple(payload[name] for name in _QWEN3_VL_SWITCHES)
    additional["hcu"] = payload
    return feature_config


def _request_cudagraph_buckets_enabled() -> bool:
    from vllm_hcu.platforms import envs as hcu_envs

    return bool(
        hcu_envs.VLLM_HCU_USE_CUSTOM_OPS
        and hcu_envs.VLLM_HCU_ENABLE_REQUEST_CUDAGRAPH_BUCKETS
    )


def _replace_with_request_cudagraph_buckets(
    vllm_config: object,
    *,
    compile_sizes_template: list[int | str] | None,
) -> None:
    compilation_config = getattr(vllm_config, "compilation_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if compilation_config is None or scheduler_config is None:
        raise PatchCompatibilityError(
            "request cudagraph buckets require compilation_config and scheduler_config"
        )
    current_sizes = getattr(compilation_config, "cudagraph_capture_sizes", None)
    max_size = getattr(compilation_config, "max_cudagraph_capture_size", None)
    if not current_sizes or not isinstance(max_size, int) or max_size < 1:
        return

    speculative_config = getattr(vllm_config, "speculative_config", None)
    num_speculative_tokens = getattr(speculative_config, "num_speculative_tokens", 0)
    decode_query_len = 1 + (num_speculative_tokens or 0)
    sizes = [
        request_size * decode_query_len
        for request_size in _REQUEST_CAPTURE_SIZES
        if request_size * decode_query_len <= max_size
    ]

    max_num_tokens = getattr(scheduler_config, "max_num_batched_tokens", None)
    if (
        isinstance(max_num_tokens, int)
        and max_num_tokens <= max_size
        and max_num_tokens not in sizes
    ):
        sizes.append(max_num_tokens)
    sizes = sorted(set(sizes))
    if not sizes:
        raise ValueError(
            "No valid request-oriented cudagraph bucket fits within "
            f"max_cudagraph_capture_size={max_size}"
        )

    compilation_config.cudagraph_capture_sizes = sizes
    compilation_config.max_cudagraph_capture_size = sizes[-1]
    # Upstream consumes the symbolic cudagraph sentinel during its first
    # post-init.  Restore the template and recompute after changing the list.
    compilation_config.compile_sizes = compile_sizes_template
    post_init = getattr(compilation_config, "post_init_cudagraph_sizes", None)
    if not callable(post_init):
        raise PatchCompatibilityError(
            "CompilationConfig.post_init_cudagraph_sizes is missing"
        )
    post_init()


def apply_to_module(module: ModuleType) -> bool:
    vllm_module = load_exact_module(TARGET_MODULE, module)
    vllm_config = getattr(vllm_module, "VllmConfig", None)
    model_config_class = getattr(vllm_module, "ModelConfig", None)
    if not isinstance(vllm_config, type):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}.VllmConfig is missing"
        )
    if not isinstance(model_config_class, type):
        raise PatchCompatibilityError(
            "required HCU patch target vllm.config.model.ModelConfig is missing"
        )
    if getattr(vllm_config, _MARKER, False):
        return False

    maybe_enable_breakable = vars(vllm_config).get(
        "_maybe_enable_breakable_cudagraph"
    )
    with_hf_config = vars(vllm_config).get("with_hf_config")
    set_cudagraph_sizes = vars(vllm_config).get("_set_cudagraph_sizes")
    get_v2_unsupported_features = vars(vllm_config).get(
        "_get_v2_model_runner_unsupported_features"
    )
    validate_v2_model_runner = vars(vllm_config).get("_validate_v2_model_runner")
    get_model_arch_config = vars(model_config_class).get("get_model_arch_config")
    if (
        not callable(maybe_enable_breakable)
        or not callable(with_hf_config)
        or not callable(set_cudagraph_sizes)
        or not callable(get_v2_unsupported_features)
        or not callable(validate_v2_model_runner)
        or not callable(get_model_arch_config)
    ):
        raise PatchCompatibilityError(
            "required HCU VllmConfig compatibility methods are missing"
        )
    maybe_enable_signature = inspect.signature(maybe_enable_breakable)
    if tuple(maybe_enable_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[6]} has incompatible "
            f"signature {maybe_enable_signature}"
        )
    model_arch_signature = inspect.signature(get_model_arch_config)
    if tuple(model_arch_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[4]} has incompatible "
            f"signature {model_arch_signature}"
        )
    with_hf_signature = inspect.signature(with_hf_config)
    if tuple(with_hf_signature.parameters) != (
        "self",
        "hf_config",
        "architectures",
    ):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[0]} has incompatible "
            f"signature {with_hf_signature}"
        )
    cudagraph_signature = inspect.signature(set_cudagraph_sizes)
    if tuple(cudagraph_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[1]} has incompatible "
            f"signature {cudagraph_signature}"
        )
    unsupported_features_signature = inspect.signature(get_v2_unsupported_features)
    if tuple(unsupported_features_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[2]} has incompatible "
            f"signature {unsupported_features_signature}"
        )
    validate_v2_signature = inspect.signature(validate_v2_model_runner)
    if tuple(validate_v2_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[3]} has incompatible "
            f"signature {validate_v2_signature}"
        )

    @functools.wraps(get_model_arch_config)
    def hcu_get_model_arch_config(self):
        hf_config = getattr(self, "hf_config", None)
        get_text_config = getattr(hf_config, "get_text_config", None)
        if not callable(get_text_config):
            raise PatchCompatibilityError(
                "ModelConfig.hf_config.get_text_config is missing"
            )
        self.hf_text_config = get_text_config()
        return get_model_arch_config(self)

    setattr(
        model_config_class,
        "_vllm_hcu_original_get_model_arch_config",
        get_model_arch_config,
    )
    setattr(
        model_config_class,
        "get_model_arch_config",
        hcu_get_model_arch_config,
    )

    @functools.wraps(with_hf_config)
    def hcu_with_hf_config(self, hf_config: object, architectures=None):
        updated = with_hf_config(self, hf_config, architectures)
        model_config = getattr(updated, "model_config", None)
        if model_config is None:
            return updated
        installed_hf_config = getattr(model_config, "hf_config", None)
        get_text_config = getattr(installed_hf_config, "get_text_config", None)
        if not callable(get_text_config):
            raise PatchCompatibilityError(
                "updated HuggingFace config does not expose get_text_config"
            )
        model_config.hf_text_config = get_text_config()
        refresh_model_arch_config = getattr(
            model_config, "get_model_arch_config", None
        )
        if not callable(refresh_model_arch_config):
            raise PatchCompatibilityError(
                "ModelConfig.get_model_arch_config is missing"
            )
        model_config.model_arch_config = refresh_model_arch_config()
        return updated

    @functools.wraps(set_cudagraph_sizes)
    def hcu_set_cudagraph_sizes(self) -> Any:
        # VllmConfig.__post_init__ performs its first cudagraph-size pass
        # before current_platform.check_and_update_config().  Bind directly
        # from the authoritative sidecar at this earlier boundary so the
        # CompilationConfig custom-SP wrapper observes the requested feature
        # during that first pass.  The later platform validation intentionally
        # keeps rebinding after spawn/unpickle.
        bind_hcu_config(self)
        compilation_config = getattr(self, "compilation_config", None)
        if compilation_config is None:
            raise PatchCompatibilityError("VllmConfig.compilation_config is missing")
        explicit_sizes = compilation_config.cudagraph_capture_sizes is not None
        compile_sizes = getattr(compilation_config, "compile_sizes", None)
        compile_sizes_template = (
            list(compile_sizes) if compile_sizes is not None else None
        )

        result = set_cudagraph_sizes(self)
        if explicit_sizes or not _request_cudagraph_buckets_enabled():
            return result
        _replace_with_request_cudagraph_buckets(
            self,
            compile_sizes_template=compile_sizes_template,
        )
        return result

    @functools.wraps(get_v2_unsupported_features)
    def hcu_get_v2_model_runner_unsupported_features(self) -> list[str]:
        unsupported = get_v2_unsupported_features(self)
        try:
            hcu_pcp_enabled = _validate_hcu_pcp_scope(self)
        except ValueError:
            # Leave every out-of-scope PCP configuration on the exact upstream
            # rejection path. The direct scope check provides its actionable
            # diagnostic without relaxing vLLM's generic V2 contract.
            return unsupported
        if not hcu_pcp_enabled:
            return unsupported
        return [
            feature
            for feature in unsupported
            if feature != "prefill context parallelism"
        ]

    @functools.wraps(validate_v2_model_runner)
    def hcu_validate_v2_model_runner(self) -> Any:
        parallel_config = _require_hcu_pcp_attribute(
            self, "parallel_config", "VllmConfig"
        )
        pcp_size = _require_hcu_pcp_attribute(
            parallel_config, "prefill_context_parallel_size", "ParallelConfig"
        )
        if pcp_size > 1:
            try:
                _validate_hcu_pcp_scope(self)
            except ValueError:
                # Preserve v0.25.1 validation for every rejected PCP shape.
                return validate_v2_model_runner(self)
        return validate_v2_model_runner(self)

    setattr(
        vllm_config,
        "_vllm_hcu_original_maybe_enable_breakable_cudagraph",
        maybe_enable_breakable,
    )
    setattr(
        vllm_config,
        "_maybe_enable_breakable_cudagraph",
        _wrap_maybe_enable_breakable_cudagraph(maybe_enable_breakable),
    )
    setattr(vllm_config, "_vllm_hcu_original_with_hf_config", with_hf_config)
    setattr(vllm_config, "with_hf_config", hcu_with_hf_config)
    setattr(
        vllm_config,
        "_vllm_hcu_original_set_cudagraph_sizes",
        set_cudagraph_sizes,
    )
    setattr(vllm_config, "_set_cudagraph_sizes", hcu_set_cudagraph_sizes)
    setattr(
        vllm_config,
        "_vllm_hcu_original_get_v2_model_runner_unsupported_features",
        get_v2_unsupported_features,
    )
    setattr(
        vllm_config,
        "_get_v2_model_runner_unsupported_features",
        hcu_get_v2_model_runner_unsupported_features,
    )
    setattr(
        vllm_config,
        "_vllm_hcu_original_validate_v2_model_runner",
        validate_v2_model_runner,
    )
    setattr(
        vllm_config,
        "_validate_v2_model_runner",
        hcu_validate_v2_model_runner,
    )
    setattr(vllm_config, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    vllm_module = load_exact_module(TARGET_MODULE, module)
    vllm_config = getattr(vllm_module, "VllmConfig", None)
    if not isinstance(vllm_config, type):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}.VllmConfig is missing"
        )
    return apply_once(
        patch_id=PATCH_ID,
        targets=TARGETS,
        marker_owner=vllm_config,
        marker=_MARKER,
        callback=lambda: apply_to_module(vllm_module),
    )


__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "apply",
    "apply_to_module",
    "validate_and_update_hcu_config",
]
