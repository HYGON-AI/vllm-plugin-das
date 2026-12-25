# SPDX-License-Identifier: Apache-2.0
"""Core033 Flash PD admission, following upstream vLLM PR #70300.

Keep the native connector and target/draft KV aliases. This is an HCU TP4
subset, not qualification of upstream CUDA PP or HCU Nixl transport.
No framework import or device initialization is needed for this policy.
"""

import os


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


def _ordinary_tp4_pd(config):
    parallel = config.parallel_config
    return (
        getattr(parallel, "tensor_parallel_size", None) == 4
        and getattr(parallel, "data_parallel_size", None) == 1
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and getattr(parallel, "prefill_context_parallel_size", None) == 1
        and getattr(parallel, "decode_context_parallel_size", None) == 1
        and getattr(parallel, "enable_expert_parallel", False) is False
    )


def parallel_pd_enabled(config):
    """Admit bounded topology trials using Core's native DP-aware PD.

    This adds no connector, routing or KV-layout override. Each topology's own
    validator still owns expert geometry, token capacity and local execution.
    Ordinary TP4 PD stays on the separate TP4 path.
    """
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
    if _ordinary_tp4_pd(config):
        return False
    if (transfer.kv_connector != "MooncakeConnector"
            or transfer.kv_connector_module_path is not None
            or transfer.kv_role not in ("kv_producer", "kv_consumer")):
        raise ValueError("Parallel Flash PD requires a native Mooncake producer or consumer")
    model, p = config.model_config, config.parallel_config
    additional = getattr(config, "additional_config", None) or {}
    hf = model.hf_text_config
    ll = getattr(hf, "flash_deepep_native1536", False)
    ht = getattr(hf, "flash_deepep_ht", False)
    pp = additional.get("hy4_flash_pp", False)
    tp_dp = (
        not ll and not ht
        and (p.tensor_parallel_size, p.data_parallel_size) in ((2, 2), (2, 3), (2, 4), (4, 2))
        and p.pipeline_parallel_size == 1
        and getattr(p, "prefill_context_parallel_size", 1) == 1
        and getattr(p, "decode_context_parallel_size", 1) == 1
        and p.enable_expert_parallel is False
        and p.all2all_backend == "allgather_reducescatter"
    )
    modes = (ll, ht, tp_dp, pp)
    if any(type(value) is not bool for value in modes) or sum(modes) != 1:
        raise ValueError("Parallel Flash PD requires one explicit topology mode")
    dimensions = (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size)
    if (any(type(value) is not int for value in dimensions)
            or p.data_parallel_size_local != p.data_parallel_size
            or type(p.data_parallel_rank) is not int
            or not 0 <= p.data_parallel_rank < p.data_parallel_size
            or any(getattr(p, field) != 1 for field in (
                "prefill_context_parallel_size", "decode_context_parallel_size"))
            or any(getattr(p, field, False) for field in (
                "enable_eplb", "enable_dbo", "enable_elastic_ep",
                "enable_fault_tolerance", "use_ubatching"))):
        raise ValueError("Parallel Flash PD requires one intranode topology without CP/EPLB/DBO")
    ll, ht, tp_dp, pp = modes
    if ll or ht:
        topologies = ((1, 1, 4), (1, 1, 8), (2, 1, 2), (2, 1, 4), (4, 1, 2)) if ll else (
            (2, 1, 2), (2, 1, 4))
        backend = "deepep_low_latency" if ll else "deepep_high_throughput"
        moe = "deep_gemm"
        valid = p.enable_expert_parallel is True and p.all2all_backend == backend
    else:
        topologies = ((2, 1, 2), (2, 1, 3), (2, 1, 4), (4, 1, 2)) if tp_dp else (
            (1, 7, 1), (2, 4, 1), (4, 2, 1))
        moe = "aiter"
        valid = (p.enable_expert_parallel is False
                 and p.all2all_backend == "allgather_reducescatter"
                 and not getattr(p, "use_sequence_parallel_moe", False))
    if dimensions not in topologies or not valid:
        raise ValueError("Parallel Flash PD topology does not match its local execution mode")
    priority = config.kernel_config.ir_op_priority
    mm = model.multimodal_config
    graph = False
    if os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY") == "1":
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
    if ((model.enforce_eager is not True and not graph) or not config.use_v2_model_runner
            or hf.model_type != "hy_v4_flash" or model.quantization != "compressed-tensors"
            or (mm is not None and mm.language_model_only is not True)
            or config.kernel_config.moe_backend != moe
            or (config.speculative_config is not None and not graph) or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or (priority.rms_norm and priority.rms_norm[0] != "native")
            or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != "native")):
        raise ValueError("Parallel Flash PD requires bounded eager/consumer-Graph W4A8, native norms and FP8 MLA; DFly needs explicit admission and HiSparse is unsupported")
    return True


def _validate_parallel(parallel):
    expected = {
        "tensor_parallel_size": 4,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
    }
    if (
        any(type(getattr(parallel, name, None)) is not int
            or getattr(parallel, name) != value
            for name, value in expected.items())
        or any(getattr(parallel, name, False) for name in (
            "enable_expert_parallel", "enable_eplb", "enable_dbo",
            "enable_elastic_ep", "use_ubatching",
        ))
    ):
        raise ValueError("Experimental Flash PD requires ordinary TP4, DP/PP/PCP/DCP=1")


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
        transfer.kv_connector != "MooncakeConnector"
        or transfer.kv_connector_module_path is not None
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("Flash PD requires a native Mooncake producer or consumer")
    _validate_parallel(config.parallel_config)
    spec = config.speculative_config
    model = config.model_config
    if spec is not None:
        if (
            spec.method != "dfly"
            or type(spec.num_speculative_tokens) is not int
            or spec.num_speculative_tokens != 5
            or spec.enforce_eager is not False
            or spec.kv_cache_dtype not in (None, "fp8_ds_mla")
        ):
            raise ValueError("Flash PD DFly requires non-eager DFly5")
        model = spec.target_model_config
        _validate_parallel(spec.target_parallel_config)
    if getattr(model.hf_text_config, "model_type", None) != "hy_v4_flash":
        raise ValueError("Flash PD requires the Flash target identity")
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
        or config.kernel_config.moe_backend != "aiter"
    ):
        raise ValueError(
            "Flash PD requires AITER, native RMSNorm and fp8_ds_mla, "
            "without LoRA/HiSparse; Graph requires the V2 single-image prefix-cache lane"
        )
    return True
