# SPDX-License-Identifier: Apache-2.0
"""Core033 Flash PD admission, following upstream vLLM PR #70300.

Keep the native connector and target/draft KV aliases. Core owns the
parallel layout. The connector must preserve the same rank ownership.
No framework import or device initialization is needed for this policy.
"""


def _sibling(name):
    if __package__:
        from importlib import import_module

        return import_module("." + name, __package__)
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ordinary_tp_pd(config):
    parallel = config.parallel_config
    tp = getattr(parallel, "tensor_parallel_size", None)
    return (
        type(tp) is int and tp > 0
        and getattr(parallel, "data_parallel_size", None) == 1
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and getattr(parallel, "prefill_context_parallel_size", None) == 1
        and getattr(parallel, "decode_context_parallel_size", None) == 1
        and getattr(parallel, "enable_expert_parallel", False) is False
    )


def parallel_pd_enabled(config):
    """Preserve Core's native DP-aware KV routing and parallel ownership."""
    transfer = config.kv_transfer_config
    if transfer is None:
        return False
    parallel = config.parallel_config
    if (getattr(parallel, "prefill_context_parallel_size", 1) > 1
            and getattr(parallel, "enable_expert_parallel", False) is True
            and getattr(parallel, "all2all_backend", None) == "deepep_high_throughput"):
        pcp_ht = _sibling("pcp_ep_ht_runtime")

        if pcp_ht.requested(config):
            pcp_ht.validate_config(config, require_splitting=True)
            return True
    if _ordinary_tp_pd(config):
        return False
    if (getattr(transfer, "kv_connector", None) != "MooncakeConnector"
            or getattr(transfer, "kv_connector_module_path", None) is not None
            or getattr(transfer, "kv_role", None) not in ("kv_producer", "kv_consumer")):
        raise ValueError("Parallel Flash PD requires a native Mooncake producer or consumer")
    model, p = config.model_config, config.parallel_config
    additional = getattr(config, "additional_config", None) or {}
    hf = model.hf_text_config
    ll = getattr(hf, "flash_deepep_native1536", False)
    ht = getattr(hf, "flash_deepep_ht", False)
    pp = additional.get("hy4_flash_pp", False)
    layout = _sibling("parallel_layout")
    tp_dp = layout.gather_requested(config)
    modes = (ll, ht, tp_dp, pp)
    if any(type(value) is not bool for value in modes) or sum(modes) != 1:
        raise ValueError("Parallel Flash PD requires one explicit topology mode")
    dimensions = (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size)
    if (any(not layout.positive(value) for value in dimensions)
            or p.data_parallel_size_local != p.data_parallel_size
            or type(p.data_parallel_rank) is not int
            or not 0 <= p.data_parallel_rank < p.data_parallel_size
            or any(getattr(p, field) != 1 for field in (
                "prefill_context_parallel_size", "decode_context_parallel_size"))
            or any(getattr(p, field, False) for field in (
                "enable_eplb", "enable_dbo", "enable_elastic_ep",
                "enable_fault_tolerance", "use_ubatching"))):
        raise ValueError("Parallel Flash PD requires one intranode topology without CP/EPLB/DBO")
    tp, pipeline, dp = dimensions
    if ll or ht:
        backend = "deepep_low_latency" if ll else "deepep_high_throughput"
        valid = (pipeline == 1 and layout.ep_layout(hf, tp, dp)
                 and p.enable_expert_parallel is True and p.all2all_backend == backend)
    else:
        valid = ((tp_dp or (pp and pipeline > 1 and dp == 1 and layout.tp_layout(hf, tp)))
                 and p.enable_expert_parallel is False
                 and p.all2all_backend == "allgather_reducescatter"
                 and not getattr(p, "use_sequence_parallel_moe", False))
    if not valid:
        raise ValueError("Parallel Flash PD topology does not match its local execution mode")
    priority = config.kernel_config.ir_op_priority
    mm = model.multimodal_config
    graph = False
    if ll and model.enforce_eager is False:
        from .ep_dfly_graph import enabled as ep_dfly_graph
        graph = ep_dfly_graph(config)
    if model.enforce_eager is False and ht:
        from .ht_prefill_graph import requested, validate_config

        graph = requested(config)
        if graph:
            validate_config(config, require_splitting=True)
    if model.enforce_eager is False and tp_dp:
        from .tp_dp_graph import native_pd_consumer_requested, validate_config

        graph = native_pd_consumer_requested(config)
        if graph:
            validate_config(config)
    valid_moe = (
        _sibling("quantization").supports_gather_moe(config)
        if tp_dp else config.kernel_config.moe_backend == ("deep_gemm" if ll or ht else "aiter")
    )
    if ((model.enforce_eager is not True and not graph) or not config.use_v2_model_runner
            or hf.model_type != "hy_v4_flash" or model.quantization != "compressed-tensors"
            or (mm is not None and mm.language_model_only is not True)
            or not valid_moe
            or (config.speculative_config is not None and not graph) or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or (priority.rms_norm and priority.rms_norm[0] != "native")
            or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != "native")):
        raise ValueError("Parallel Flash PD requires a supported eager or graph MoE backend, native norms and FP8 MLA; DFly needs explicit admission and HiSparse is unsupported")
    return True


def _validate_parallel(parallel):
    expected = {
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
    }
    if (
        not _sibling("parallel_layout").positive(getattr(parallel, "tensor_parallel_size", None))
        or any(type(getattr(parallel, name, None)) is not int
            or getattr(parallel, name) != value
            for name, value in expected.items())
        or any(getattr(parallel, name, False) for name in (
            "enable_expert_parallel", "enable_eplb", "enable_dbo",
            "enable_elastic_ep", "use_ubatching",
        ))
    ):
        raise ValueError("Flash PD requires ordinary TP, DP/PP/PCP/DCP=1")


def experimental_pd_enabled(config):
    """Admit native Mooncake Flash PD from the served KV-transfer config.

    Upstream #70300 also admits Nixl; its HCU transport is not qualified here.
    DFly's immutable target owns admission, even during private draft setup.
    """
    transfer = config.kv_transfer_config
    if transfer is None:
        return False
    if getattr(config.parallel_config, "prefill_context_parallel_size", 1) > 1:
        if _sibling("pcp_runtime").enabled(config):
            return True
    if parallel_pd_enabled(config):
        return True
    if (
        getattr(transfer, "kv_connector", None) != "MooncakeConnector"
        or getattr(transfer, "kv_connector_module_path", None) is not None
        or getattr(transfer, "kv_role", None) not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("Flash PD requires a native Mooncake producer or consumer")
    _validate_parallel(config.parallel_config)
    spec = config.speculative_config
    model = config.model_config
    if spec is not None:
        if (
            spec.method != "dfly"
            or type(spec.num_speculative_tokens) is not int
            or not 1 <= spec.num_speculative_tokens <= 16
            or spec.enforce_eager is not False
            or spec.kv_cache_dtype not in (None, "fp8_ds_mla")
        ):
            raise ValueError("Flash PD DFly requires non-eager DFly")
        model = spec.target_model_config
        _validate_parallel(spec.target_parallel_config)
        if spec.target_parallel_config.tensor_parallel_size != config.parallel_config.tensor_parallel_size:
            raise ValueError("Flash PD requires matching target and draft TP")
    if getattr(model.hf_text_config, "model_type", None) != "hy_v4_flash":
        raise ValueError("Flash PD requires the Flash target identity")
    if not _sibling("parallel_layout").tp_layout(
            model.hf_text_config, config.parallel_config.tensor_parallel_size):
        raise ValueError("Flash PD attention heads must be divisible by TP")
    graph = False
    if model.enforce_eager is False:
        compilation = config.compilation_config
        mm = model.multimodal_config
        graph = (
            config.use_v2_model_runner
            and mm is not None and not mm.language_model_only
            and mm.get_limit_per_prompt("image") == 1
            and mm.get_limit_per_prompt("video") == 0
            and config.cache_config.enable_prefix_caching is True
            and compilation.mode.name == "VLLM_COMPILE"
            and compilation.cudagraph_mode.name == "FULL_AND_PIECEWISE"
            and not compilation.cudagraph_mm_encoder
        )
    priority = config.kernel_config.ir_op_priority
    if (
        not config.use_v2_model_runner
        or not (model.enforce_eager is True or graph)
        or (spec is not None and not graph)
        or (priority.rms_norm and priority.rms_norm[0] != "native")
        or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != "native")
        or config.lora_config is not None
        or config.attention_config.hisparse_config is not None
        or config.cache_config.cache_dtype != "fp8_ds_mla"
        or not _sibling("quantization").supports_gather_moe(config)
    ):
        raise ValueError(
            "Flash PD requires compatible channel MoE, native RMSNorm and fp8_ds_mla, "
            "without LoRA/HiSparse; Graph requires the V2 single-image prefix-cache lane"
        )
    return True
