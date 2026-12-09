# SPDX-License-Identifier: Apache-2.0
"""Explicit TP/DP trials using Core's target and dense-draft Graph managers."""

import os


def native_pd_consumer_requested(config):
    transfer = config.kv_transfer_config
    return (transfer is not None
            and all(os.environ.get(name) == "1" for name in (
                "HCU_HY4_FLASH_EXPERIMENTAL_PD",
                "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD",
                "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD_GRAPH"))
            and transfer.kv_connector == "MooncakeConnector"
            and transfer.kv_connector_module_path is None
            and transfer.kv_role == "kv_consumer")


def requested(config):
    value = (getattr(config, "additional_config", None) or {}).get(
        "hy4_flash_tp_dp_graph", False)
    if type(value) is not bool:
        raise ValueError("hy4_flash_tp_dp_graph must be a boolean")
    return value


def validate_config(config, *, breakable=False):
    model, parallel = config.model_config, config.parallel_config
    compilation = config.compilation_config
    priority = config.kernel_config.ir_op_priority
    mm = model.multimodal_config
    from .tp_dp_dfly_graph import enabled as dfly_enabled
    dfly = dfly_enabled(config)
    if (not requested(config) or breakable
            or (getattr(config, "additional_config", None) or {}).get("hy4_flash_tp_dp") is not True
            or (not dfly and (parallel.tensor_parallel_size, parallel.data_parallel_size) != (4, 2))
            or parallel.data_parallel_size_local != parallel.data_parallel_size
            or model.enforce_eager is not False or not config.use_v2_model_runner
            or model.hf_text_config.model_type != "hy_v4_flash"
            or model.quantization != "compressed-tensors"
            or mm is None or mm.language_model_only is not True
            or config.kernel_config.moe_backend != "aiter"
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.cache_config.enable_prefix_caching is not True
            or (config.speculative_config is not None and not dfly)
            or (config.kv_transfer_config is not None and not native_pd_consumer_requested(config))
            or config.attention_config.hisparse_config is not None or config.lora_config is not None
            or compilation.mode.name != "VLLM_COMPILE"
            or compilation.cudagraph_mode.name != "FULL_AND_PIECEWISE"
            or compilation.cudagraph_mm_encoder
            or not priority.rms_norm or priority.rms_norm[0] != "native"
            or not priority.fused_add_rms_norm or priority.fused_add_rms_norm[0] != "native"):
        raise ValueError(
            "TP/DP Graph trial requires explicit topology, APC, native norms "
            "and FULL_AND_PIECEWISE AITER W4A8; native PD and DFly require "
            "separate opt-ins, and HiSparse remains unsupported")

