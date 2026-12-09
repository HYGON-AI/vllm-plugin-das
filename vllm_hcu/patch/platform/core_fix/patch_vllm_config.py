# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""VllmConfig adapters for HCU sidecar validation and graph buckets."""

from __future__ import annotations

import copy
import functools
import inspect
import os
from types import ModuleType
from typing import Any

from vllm_hcu.deepseek_v4_runtime import is_deepseek_v4, is_dspark_enabled
from vllm_hcu.patch.config import HY4_MEGAMOE_BACKEND, HcuFeatureConfig, get_hcu_config, set_hcu_config

from ._common import PatchCompatibilityError, apply_once, load_exact_module
from .patch_compilation_config import bind_hcu_config

TARGET_MODULE = "vllm.config.vllm"
PATCH_ID = "platform.core_fix.hcu_config.vllm"
TARGETS = (
    f"{TARGET_MODULE}.VllmConfig.__post_init__",
    f"{TARGET_MODULE}.VllmConfig.with_hf_config",
    f"{TARGET_MODULE}.VllmConfig._set_cudagraph_sizes",
    f"{TARGET_MODULE}.VllmConfig._get_v2_model_runner_unsupported_features",
    f"{TARGET_MODULE}.VllmConfig._validate_v2_model_runner",
    "vllm.config.model.ModelConfig.get_model_arch_config",
    "vllm_hcu.platforms.hcu.HCUPlatform.check_and_update_config",
)
_MARKER = "_vllm_hcu_feature_config_patch_applied"
_REQUEST_CAPTURE_SIZES = (
    *range(1, 9),
    *range(10, 33, 2),
    *range(40, 65, 4),
    *range(72, 257, 8),
)


def _uses_kimi_k3(vllm_config: object) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    architectures = getattr(model_config, "architectures", ())
    return any(
        isinstance(architecture, str) and architecture.startswith("KimiK3")
        for architecture in architectures
    )


def _apply_kimi_k3_source_compilation_defaults(vllm_config: object) -> None:
    """Align the implicit Kimi-K3 compilation path with the source runtime."""

    if not _uses_kimi_k3(vllm_config):
        return
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is None:
        raise PatchCompatibilityError("VllmConfig.compilation_config is missing")

    # An explicit mode or breakable-graph setting remains authoritative.
    if (
        getattr(compilation_config, "mode", None) is not None
        or "VLLM_USE_BREAKABLE_CUDAGRAPH" in os.environ
    ):
        return

    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    pass_config = getattr(compilation_config, "pass_config", None)
    if pass_config is None or not hasattr(pass_config, "fuse_act_quant"):
        raise PatchCompatibilityError(
            "CompilationConfig.pass_config.fuse_act_quant is missing"
        )
    if pass_config.fuse_act_quant is None:
        pass_config.fuse_act_quant = True


def _require_hcu_pcp_attribute(owner: object, name: str, owner_name: str) -> Any:
    try:
        return getattr(owner, name)
    except AttributeError as exc:
        raise PatchCompatibilityError(
            f"HCU PCP requires {owner_name}.{name} in vLLM 0.25.1"
        ) from exc


def _require_hyv4_pcp_mtp_contract(vllm_config: object) -> None:
    """Admit checkpoint-native replicated MTP with any token depth."""
    parallel = vllm_config.parallel_config
    speculative = vllm_config.speculative_config
    if speculative.method != "mtp":
        raise ValueError(
            "HYV4 PCP speculative decoding requires checkpoint-native MTP."
        )
    # The caller already checks topology, eager, MRV2 and the 41,37 partition.
    # Draft construction must retain the target checkpoint and its single
    # native layer; a registered draft architecture alone is insufficient.
    target = vllm_config.model_config
    draft = getattr(speculative, "draft_model_config", None)
    if draft is None:
        raise ValueError(
            "HYV4 PCP speculative decoding requires a native MTP draft model config."
        )
    target_hf = _require_hcu_pcp_attribute(target, "hf_config", "ModelConfig")
    draft_hf = _require_hcu_pcp_attribute(draft, "hf_config", "ModelConfig")
    if (
        _require_hcu_pcp_attribute(draft, "architectures", "ModelConfig")
        != ["HYV4MTPModel"]
        or _require_hcu_pcp_attribute(draft, "model", "ModelConfig")
        != _require_hcu_pcp_attribute(target, "model", "ModelConfig")
        or getattr(target_hf, "num_nextn_predict_layers", None) != 1
        or getattr(draft_hf, "num_nextn_predict_layers", None) != 1
        or getattr(draft_hf, "n_predict", None) != 1
    ):
        raise ValueError(
            "HYV4 PCP MTP requires exactly one checkpoint-native draft layer."
        )
    kernel = _require_hcu_pcp_attribute(vllm_config, "kernel_config", "VllmConfig")
    if (
        _require_hcu_pcp_attribute(parallel, "all2all_backend", "ParallelConfig")
        != "deepep_high_throughput"
        or _require_hcu_pcp_attribute(kernel, "moe_backend", "KernelConfig")
        != "deep_gemm"
        # Sparse MLA canonicalizes the E4M3 alias during native draft loading.
        # PCP-manager initialization revalidates that same resolved config.
        or _require_hcu_pcp_attribute(
            vllm_config.cache_config, "cache_dtype", "CacheConfig"
        ) not in ("fp8_e4m3", "fp8_ds_mla")
    ):
        raise ValueError(
            "HYV4 PCP MTP requires DeepEP HT, DeepGEMM and FP8 E4M3 KV."
        )
    feature_cfg = get_hcu_config(vllm_config)
    if (
        _require_hcu_pcp_attribute(parallel, "enable_eplb", "ParallelConfig")
        or feature_cfg.expert_map_path
        or feature_cfg.expert_map_record_path
        or feature_cfg.eplb_disable_rearrange
    ):
        static_pcp = (
            parallel.enable_eplb
            and feature_cfg.expert_map_path
            and not feature_cfg.expert_map_record_path
            and not feature_cfg.eplb_disable_rearrange
            and getattr(target, "quantization", None) == "compressed-tensors"
            and getattr(parallel, "pipeline_parallel_size", None) == 1
            and getattr(parallel, "tensor_parallel_size", None) == 1
            and getattr(parallel, "prefill_context_parallel_size", None) == 16
            and getattr(parallel, "data_parallel_size", None) == 1
            and getattr(parallel, "decode_context_parallel_size", None) == 1
            and getattr(getattr(parallel, "eplb_config", None),
                        "num_redundant_experts", None) in (
                            (0, 16) if __import__("os").environ.get(
                                "HY4_EXPERIMENTAL_STATIC_R16") == "1" else (0,))
        )
        if not static_pcp:
            raise ValueError("HYV4 PCP MTP does not support EPLB outside static W4A8 PCP16.")


def _is_hyv4_vl_mooncake_store(vllm_config: object) -> bool:
    """Return whether this is the narrowly supported HYV4-VL Store path."""
    model_config = getattr(vllm_config, "model_config", None)
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return (
        getattr(model_config, "architectures", None)
        == ["HYV4VLForConditionalGeneration"]
        and getattr(transfer, "kv_connector", None) == "MooncakeStoreConnector"
        and getattr(transfer, "kv_role", None) == "kv_both"
        and getattr(transfer, "kv_connector_module_path", None) is None
    )


def _is_hyv4_vl_mooncake_pd_store_producer(vllm_config: object) -> bool:
    """Allow the supported PCP producer to publish to P2P and Store."""
    model_config = getattr(vllm_config, "model_config", None)
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if (
        getattr(model_config, "architectures", None)
        != ["HYV4VLForConditionalGeneration"]
        or getattr(transfer, "kv_connector", None) != "MultiConnector"
        or getattr(transfer, "kv_role", None) != "kv_producer"
        or getattr(transfer, "kv_connector_module_path", None) is not None
    ):
        return False

    extra_config = getattr(transfer, "kv_connector_extra_config", None)
    connectors = extra_config.get("connectors") if isinstance(extra_config, dict) else None
    if not isinstance(connectors, list) or len(connectors) != 2:
        return False

    expected = {"MooncakeConnector", "MooncakeStoreConnector"}
    for child in connectors:
        if (
            not isinstance(child, dict)
            or child.get("kv_role") != "kv_producer"
            or child.get("kv_connector_module_path") is not None
        ):
            return False
        name = child.get("kv_connector")
        if not isinstance(name, str) or name not in expected:
            return False
        expected.remove(name)
    return True


def _is_hyv4_vl_mooncake_p2p_producer(vllm_config: object) -> bool:
    """Allow the supported PCP producer to publish KV through Mooncake P2P."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return (
        getattr(transfer, "kv_connector", None) == "MooncakeConnector"
        and str(getattr(transfer, "kv_role", None)) == "kv_producer"
        and getattr(transfer, "kv_connector_module_path", None) is None
    )


def _require_hyv4_vl_pcp_contract(vllm_config: object) -> None:
    """Validate standalone and producer HYV4-VL PCP16 configurations."""
    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    feature = get_hcu_config(vllm_config)
    raw_quantization = getattr(
        getattr(model, "hf_config", None), "quantization_config", None
    )
    if vllm_config.speculative_config is not None and (
        _is_hyv4_vl_mooncake_p2p_producer(vllm_config)
        or _is_hyv4_vl_mooncake_pd_store_producer(vllm_config)
    ):
        raise ValueError(
            "HYV4-VL PCP Mooncake P2P producers do not support MTP: "
            "draft KV layers have no matching decode consumer. "
            "Use direct MooncakeStoreConnector for PCP Store + MTP."
        )
    mooncake_store = (
        _is_hyv4_vl_mooncake_store(vllm_config)
        or _is_hyv4_vl_mooncake_pd_store_producer(vllm_config)
    )
    if mooncake_store and getattr(
        getattr(vllm_config, "cache_config", None), "cache_dtype", None
    ) not in ("fp8_e4m3", "fp8_ds_mla"):
        raise ValueError("HYV4-VL MooncakeStore PCP requires FP8 E4M3 KV cache.")
    if (
        vllm_config.kv_transfer_config is None
        or mooncake_store
        or _is_hyv4_vl_mooncake_p2p_producer(vllm_config)
    ) and not parallel.enable_eplb:
        expected = {
            "pipeline_parallel_size": 1,
            "tensor_parallel_size": 1,
            "prefill_context_parallel_size": 16,
            "data_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "enable_expert_parallel": True,
            "all2all_backend": "deepep_high_throughput",
        }
        if (
            any(getattr(parallel, name, None) != value
                for name, value in expected.items())
            or getattr(model.hf_config, "model_type", None) != "hy_v4_vl"
            or getattr(model, "quantization", None) != "compressed-tensors"
            or not isinstance(raw_quantization, dict)
            or raw_quantization.get("format") != "pack-quantized"
            or getattr(vllm_config.kernel_config, "moe_backend", None) != "deep_gemm"
            or feature.expert_map_path
            or feature.expert_map_record_path
            or feature.eplb_disable_rearrange
        ):
            raise ValueError(
                "Standalone HYV4-VL requires PP1/TP1/PCP16/DP1/DCP1/EP16, "
                "DeepEP HT, DeepGEMM and compressed-tensors W4A8 without EPLB."
            )
        return
    quant_format = raw_quantization.get("format") if isinstance(raw_quantization, dict) else None
    standalone_fp8 = (
        quant_format == "float-quantized" and vllm_config.kv_transfer_config is None
    )
    w4a8_producer = (
        quant_format == "pack-quantized"
        and vllm_config.kv_transfer_config is not None
        and (
            vllm_config.speculative_config is None
            or _is_hyv4_vl_mooncake_store(vllm_config)
        )
    )
    expected = {
        "pipeline_parallel_size": 1,
        "tensor_parallel_size": 1,
        "prefill_context_parallel_size": 16,
        "data_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": True,
        "all2all_backend": "deepep_high_throughput",
        "enable_eplb": True,
    }
    if (
        any(
            _require_hcu_pcp_attribute(parallel, name, "ParallelConfig") != value
            for name, value in expected.items()
        )
        or getattr(getattr(model, "hf_config", None), "model_type", None)
        != "hy_v4_vl"
        or getattr(model, "quantization", None) != "compressed-tensors"
        or not (standalone_fp8 or w4a8_producer)
        or getattr(getattr(vllm_config, "kernel_config", None), "moe_backend", None)
        != "deep_gemm"
        or not feature.expert_map_path
        or feature.expert_map_record_path
        or feature.eplb_disable_rearrange
        or getattr(
            getattr(parallel, "eplb_config", None), "num_redundant_experts", None
        ) not in (
            (0, 16) if os.environ.get("HY4_EXPERIMENTAL_STATIC_R16") == "1" else (0,)
        )
    ):
        raise ValueError(
            "HYV4-VL static EPLB requires PP1/TP1/PCP16/DP1/DCP1/EP16, "
            "DeepEP HT/DeepGEMM, compressed-tensors and an offline map with "
            "R0 or experimental R16. Use standalone channel FP8 or a W4A8 Mooncake producer."
        )


def validate_hyv4_vl_pcp_quantization(vllm_config: object, model: object) -> None:
    """Check native-resolved expert methods before allocating the VL tower.

    The raw checkpoint format check is only an early filter. Native compressed-tensors
    resolution owns targets, ignored modules and mixed groups; inspect every
    resulting expert method rather than reproducing that parser here.
    """
    model_config = getattr(vllm_config, "model_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    if getattr(model_config, "architectures", None) != ["HYV4VLForConditionalGeneration"]:
        return
    pcp = getattr(parallel, "prefill_context_parallel_size", 1) > 1
    mega = get_hcu_config(vllm_config).hy4_fp8_megamoe
    if not (pcp or mega):
        return

    route = "HYV4-VL MegaMoE" if mega else "HYV4-VL PCP"
    required = "channel FP8" if mega else "static W4A8 or channel FP8"
    try:
        layers = tuple(getattr(model, "moe_layers", ()))
    except TypeError as exc:
        raise ValueError(f"{route} requires resolved {required} MoE layers") from exc
    if not layers:
        raise ValueError(f"{route} requires resolved {required} MoE layers")

    raw_quantization = getattr(getattr(model_config, "hf_config", None), "quantization_config", None)
    if mega or (isinstance(raw_quantization, dict) and raw_quantization.get("format") == "float-quantized"):
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (
            CompressedTensorsW8A8Fp8MoEMethod,
        )

        for index, layer in enumerate(layers):
            method = getattr(getattr(layer, "routed_experts", None), "quant_method", None)
            if not (
                isinstance(method, CompressedTensorsW8A8Fp8MoEMethod)
                and method.weight_quant.strategy == "channel"
                and method.input_quant.strategy == "token"
                and method.input_quant.dynamic
                and method.fp8_backend.value == "HCU_DEEPGEMM"
                and (not pcp or method.supports_eplb)
            ):
                raise ValueError(
                    f"{route} MoE layer {index} requires channel FP8 weights, "
                    "dynamic per-token FP8 activations and HCU DeepGEMM"
                    + (" with EPLB" if pcp else "")
                )
        return

    from vllm_hcu.model_executor.layers.quantization.compressed_tensors_w4a8_moe import (
        HCU_COMPRESSED_W4A8_METHOD_MARKER,
    )

    for index, layer in enumerate(layers):
        method = getattr(getattr(layer, "routed_experts", None), "quant_method", None)
        if (
            getattr(method, HCU_COMPRESSED_W4A8_METHOD_MARKER, False) is not True
            or (getattr(parallel, "enable_eplb", False) and (
                getattr(method, "_hcu_static_eplb", False) is not True
                or getattr(method, "supports_eplb", False) is not True
            ))
        ):
            raise ValueError(
                f"HYV4-VL PCP MoE layer {index} requires resolved compressed-tensors "
                "W4A8 with static EPLB capability"
            )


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
    is_glm52 = architectures == ["GlmMoeDsaForCausalLM"]
    is_hyv4 = architectures == ["HYV4ForCausalLM"]
    is_hyv4_vl = architectures == ["HYV4VLForConditionalGeneration"]
    if is_hyv4_vl:
        _require_hyv4_vl_pcp_contract(vllm_config)
    if "HYV4MTPModel" in architectures:
        raise ValueError("HYV4 PCP does not support HYV4MTPModel.")
    if "HYV4ForCausalLM" in architectures and not is_hyv4:
        raise ValueError("HYV4 PCP requires exactly architecture HYV4ForCausalLM.")
    if use_mla and not (is_glm52 or is_hyv4 or is_hyv4_vl):
        raise ValueError(
            "HCU MLA PCP only supports GLM-5.2 architecture "
            "GlmMoeDsaForCausalLM, HYV4ForCausalLM or HYV4VLForConditionalGeneration."
        )
    mla_model = "HYV4" if is_hyv4 or is_hyv4_vl else "GLM-5.2"
    if (is_glm52 or is_hyv4 or is_hyv4_vl) and not use_mla:
        raise ValueError(f"{mla_model} PCP requires MLA or sparse MLA.")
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
    pp_size = _require_hcu_pcp_attribute(
        parallel_config, "pipeline_parallel_size", "ParallelConfig"
    )
    kv_transfer_config = _require_hcu_pcp_attribute(
        vllm_config, "kv_transfer_config", "VllmConfig"
    )
    if is_hyv4 and pp_size != 1 and kv_transfer_config is not None:
        raise ValueError("HYV4 PP + PCP + P/D disaggregation is not supported.")
    if pp_size != 1:
        if not is_hyv4:
            raise ValueError("HCU PCP does not support pipeline parallelism.")
        expected = {
            "pipeline_parallel_size": 2,
            "tensor_parallel_size": 1,
            "prefill_context_parallel_size": 4,
            "data_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "enable_expert_parallel": True,
        }
        if (
            any(
                _require_hcu_pcp_attribute(parallel_config, name, "ParallelConfig")
                != value
                for name, value in expected.items()
            )
            or not _require_hcu_pcp_attribute(
                model_config, "enforce_eager", "ModelConfig"
            )
            or os.environ.get("VLLM_PP_LAYER_PARTITION") != "41,37"
        ):
            raise ValueError(
                "Hy4 PP2+PCP4 requires PP=2, TP=1, PCP=4, DP=1, DCP=1, "
                "expert parallelism, eager execution, and "
                "VLLM_PP_LAYER_PARTITION=41,37."
            )
    dcp_size = int(
        _require_hcu_pcp_attribute(
            parallel_config, "decode_context_parallel_size", "ParallelConfig"
        )
    )
    if use_mla and dcp_size != 1:
        raise ValueError(
            f"{mla_model} PCP does not support decode context parallelism."
        )
    if not use_mla and dcp_size != 1:
        raise ValueError(
            "FlashAttention PCP does not support decode context parallelism."
        )
    if _require_hcu_pcp_attribute(
        parallel_config, "data_parallel_size", "ParallelConfig"
    ) != 1:
        raise ValueError("HCU PCP does not support data parallelism.")
    if use_mla and not _require_hcu_pcp_attribute(
        parallel_config, "enable_expert_parallel", "ParallelConfig"
    ):
        raise ValueError(f"{mla_model} PCP requires expert parallelism.")
    if use_mla and not _require_hcu_pcp_attribute(
        model_config, "enforce_eager", "ModelConfig"
    ):
        raise ValueError(f"{mla_model} PCP requires eager execution without graphs.")
    speculative_config = _require_hcu_pcp_attribute(
        vllm_config, "speculative_config", "VllmConfig"
    )
    if speculative_config is not None:
        if is_hyv4 or is_hyv4_vl:
            _require_hyv4_pcp_mtp_contract(vllm_config)
        if not use_mla:
            raise ValueError(
                "FlashAttention PCP does not support speculative decoding or MTP."
            )
        if not (is_hyv4 or is_hyv4_vl):
            method = _require_hcu_pcp_attribute(
                speculative_config, "method", "SpeculativeConfig"
            )
            if method != "mtp":
                raise ValueError("GLM-5.2 PCP only supports built-in MTP.")
    if _require_hcu_pcp_attribute(vllm_config, "lora_config", "VllmConfig") is not None:
        raise ValueError("HCU PCP does not support LoRA.")
    if not is_hyv4_vl and _require_hcu_pcp_attribute(
        model_config, "is_multimodal_model", "ModelConfig"
    ):
        raise ValueError("HCU PCP does not support multimodal models.")
    if _require_hcu_pcp_attribute(
        cache_config, "kv_offloading_size", "CacheConfig"
    ) is not None:
        raise ValueError("HCU PCP does not support KV offload.")

    if kv_transfer_config is not None and (
        is_hyv4
        or is_hyv4_vl
        or _require_hcu_pcp_attribute(
            kv_transfer_config, "kv_connector", "KVTransferConfig"
        )
        is not None
    ):
        # Accept the registered producer role or the explicitly supported
        # HYV4-VL Mooncake Store path; do not infer support from connector name.
        if not (
            _is_hyv4_vl_mooncake_store(vllm_config)
            or _is_hyv4_vl_mooncake_pd_store_producer(vllm_config)
            or (
                (is_hyv4 or is_hyv4_vl)
                and getattr(kv_transfer_config, "kv_connector", None)
                == "MooncakeConnector"
                and getattr(kv_transfer_config, "kv_role", None) == "kv_producer"
                and getattr(kv_transfer_config, "kv_connector_module_path", "")
                is None
            )
        ):
            raise ValueError(
                "HCU PCP P/D disaggregation requires HYV4 PP1 with the registered "
                "MooncakeConnector and kv_role='kv_producer'."
            )

    feature_config = get_hcu_config(vllm_config)
    if feature_config.enable_lightly_cp:
        raise ValueError("HCU PCP does not support lightly-CP.")
    if feature_config.enable_multi_layers_mtp:
        if use_mla:
            raise ValueError(f"{mla_model} PCP does not support HCU multi-layer MTP.")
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


def _validate_dspark_pd_scope(vllm_config: object) -> None:
    """Allow only the validated DeepSeek-V4 Mooncake DSpark P/D path."""

    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    connector = getattr(kv_transfer_config, "kv_connector", None)
    if not is_dspark_enabled(vllm_config) or connector is None:
        return

    if connector == "MooncakeConnector" and is_deepseek_v4(vllm_config):
        return
    architectures = getattr(
        getattr(vllm_config, "model_config", None), "architectures", ()
    )
    raise ValueError(
        "DeepSeek-V4 DSpark P/D disaggregation on HCU supports only "
        f"MooncakeConnector; got connector={connector!r}, "
        f"architectures={architectures!r}."
    )


def _resolve_hy4_megamoe_backend(config):
    kernel = getattr(config, "kernel_config", None)
    if getattr(kernel, "moe_backend", None) != HY4_MEGAMOE_BACKEND:
        return
    arch = getattr(config.model_config, "architectures", None)
    quant = getattr(getattr(config.model_config, "hf_config", None), "quantization_config", None)
    text_w4 = (arch == ["HYV4ForCausalLM"] and config.model_config.quantization == "compressed-tensors"
               and isinstance(quant, dict) and quant.get("format") == "pack-quantized")
    if not text_w4 and arch != ["HYV4VLForConditionalGeneration"]:
        return
    config.kernel_config = copy.copy(kernel)
    config.kernel_config.moe_backend = "deep_gemm"
    config.additional_config = dict(config.additional_config or {})
    set_hcu_config(config, moe_backend="deep_gemm", hy4_fp8_megamoe=not text_w4,
                   hy4_w4a8_megamoe=text_w4)


def validate_and_update_hcu_config(vllm_config: object) -> HcuFeatureConfig:
    """Validate cross-config invariants and bind the compilation adapter."""

    _validate_hcu_pcp_scope(vllm_config)
    _validate_dspark_pd_scope(vllm_config)
    feature_config = get_hcu_config(vllm_config)
    updates: dict[str, str] = {}
    if feature_config.hcu_flash_attn_mode is None:
        # Persist the resolved sub-mode before vLLM computes compilation cache
        # hashes. Classic, CUTLASS, and CUSTOM do not share a KV-cache ABI.
        from vllm_hcu.platforms import envs as hcu_envs

        updates["hcu_flash_attn_mode"] = hcu_envs.resolve_hcu_flash_attn_mode(None)
    if updates:
        feature_config = feature_config.with_updates(**updates)
    # Persist the resolved mode so it enters vLLM's compilation hash.
    set_hcu_config(vllm_config, feature_config)

    feature_config = bind_hcu_config(vllm_config)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    kernel_config = getattr(vllm_config, "kernel_config", None)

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
        if getattr(parallel_config, "enable_eplb", False):
            raise ValueError(
                "deepep_auto with EPLB is not supported because the HT and "
                "LL expert weight layouts cannot be rebalanced atomically"
            )
        if int(getattr(parallel_config, "data_parallel_size", 1)) <= 1:
            raise ValueError("HCU deepep_auto requires data_parallel_size > 1.")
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

    post_init = vars(vllm_config).get("__post_init__")
    with_hf_config = vars(vllm_config).get("with_hf_config")
    set_cudagraph_sizes = vars(vllm_config).get("_set_cudagraph_sizes")
    get_v2_unsupported_features = vars(vllm_config).get(
        "_get_v2_model_runner_unsupported_features"
    )
    validate_v2_model_runner = vars(vllm_config).get("_validate_v2_model_runner")
    get_model_arch_config = vars(model_config_class).get("get_model_arch_config")
    if (
        not callable(post_init)
        or not callable(with_hf_config)
        or not callable(set_cudagraph_sizes)
        or not callable(get_v2_unsupported_features)
        or not callable(validate_v2_model_runner)
        or not callable(get_model_arch_config)
    ):
        raise PatchCompatibilityError(
            "required HCU VllmConfig compatibility methods are missing"
        )
    post_init_signature = inspect.signature(post_init)
    if tuple(post_init_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[0]} has incompatible "
            f"signature {post_init_signature}"
        )
    model_arch_signature = inspect.signature(get_model_arch_config)
    if tuple(model_arch_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[5]} has incompatible "
            f"signature {model_arch_signature}"
        )
    with_hf_signature = inspect.signature(with_hf_config)
    if tuple(with_hf_signature.parameters) != (
        "self",
        "hf_config",
        "architectures",
    ):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[1]} has incompatible "
            f"signature {with_hf_signature}"
        )
    cudagraph_signature = inspect.signature(set_cudagraph_sizes)
    if tuple(cudagraph_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[2]} has incompatible "
            f"signature {cudagraph_signature}"
        )
    unsupported_features_signature = inspect.signature(get_v2_unsupported_features)
    if tuple(unsupported_features_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[3]} has incompatible "
            f"signature {unsupported_features_signature}"
        )
    validate_v2_signature = inspect.signature(validate_v2_model_runner)
    if tuple(validate_v2_signature.parameters) != ("self",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[4]} has incompatible "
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

    @functools.wraps(post_init)
    def hcu_post_init(self):
        _resolve_hy4_megamoe_backend(self)
        _apply_kimi_k3_source_compilation_defaults(self)
        return post_init(self)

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
    setattr(vllm_config, "_vllm_hcu_original_post_init", post_init)
    setattr(vllm_config, "__post_init__", hcu_post_init)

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
