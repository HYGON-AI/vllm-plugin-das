# SPDX-License-Identifier: Apache-2.0
"""TP/DP trials using Core's target and dense-draft Graph managers."""


def native_pd_consumer_requested(config):
    transfer = config.kv_transfer_config
    return (transfer is not None
            and requested(config)
            and getattr(transfer, "kv_connector", None) == "MooncakeConnector"
            and getattr(transfer, "kv_connector_module_path", None) is None
            and getattr(transfer, "kv_role", None) == "kv_consumer")


def requested(config):
    from .tp_dp_runtime import requested as tp_dp_requested

    model = getattr(config, "model_config", None)
    return tp_dp_requested(config) and getattr(model, "enforce_eager", True) is False


def validate_config(config, *, breakable=False):
    model, parallel = config.model_config, config.parallel_config
    compilation = config.compilation_config
    priority = config.kernel_config.ir_op_priority
    mm = model.multimodal_config
    from .quantization import supports_gather_moe
    from .tp_dp_dfly_graph import enabled as dfly_enabled
    dfly = dfly_enabled(config)
    # requested() already checks the supported TP/DP layouts in tp_dp_runtime.
    if (not requested(config) or breakable
            or parallel.data_parallel_size_local != parallel.data_parallel_size
            or model.enforce_eager is not False or not config.use_v2_model_runner
            or model.hf_text_config.model_type != "hy_v4_flash"
            or model.quantization != "compressed-tensors"
            or mm is None or mm.language_model_only is not True
            or not supports_gather_moe(config)
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.cache_config.enable_prefix_caching is not True
            or (config.speculative_config is not None and not dfly)
            or (config.kv_transfer_config is not None and not native_pd_consumer_requested(config))
            or config.attention_config.hisparse_config is not None or config.lora_config is not None
            or compilation.mode.name != "VLLM_COMPILE"
            or compilation.cudagraph_mode.name != "FULL_AND_PIECEWISE"
            or compilation.cudagraph_mm_encoder
            or (priority.rms_norm and priority.rms_norm[0] != "native")
            or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != "native")):
        raise ValueError(
            "TP/DP Graph trial requires explicit topology, APC, native norms "
            "and FULL_AND_PIECEWISE channel W4A8 or W8A8; native PD requires a Mooncake "
            "consumer, DFly requires a compatible draft, and HiSparse remains unsupported")
