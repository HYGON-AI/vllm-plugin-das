# SPDX-License-Identifier: Apache-2.0
"""Four/six/eight-GPU TP/DP trials using Core's gather/reduce-scatter."""

_TOPOLOGIES = ((2, 2), (2, 3), (2, 4), (4, 2))


def requested(config):
    parallel = getattr(config, "parallel_config", None)
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_text_config", None)
    topology = (
        getattr(parallel, "tensor_parallel_size", None),
        getattr(parallel, "data_parallel_size", None),
    )
    return (
        getattr(hf, "model_type", None) == "hy_v4_flash"
        and topology in _TOPOLOGIES
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(parallel, "enable_expert_parallel", False) is False
        and getattr(parallel, "all2all_backend", None) == "allgather_reducescatter"
        and not getattr(hf, "flash_deepep_native1536", False)
        and not getattr(hf, "flash_deepep_ht", False)
    )


def validate_config(config, *, enable_eplb=False):
    from .pd_runtime import parallel_pd_enabled
    from .tp_dp_graph import requested as graph_requested, validate_config as validate_graph
    from .tp_dp_dfly_graph import enabled as dfly_enabled

    model, parallel = config.model_config, config.parallel_config
    if not requested(config):
        raise ValueError("Mixed TP/DP requires TP2/DP2, TP2/DP3, TP2/DP4 or TP4/DP2 without EP")
    if graph_requested(config) or not model.enforce_eager:
        validate_graph(config)
    if (
        (parallel.tensor_parallel_size, parallel.data_parallel_size) not in ((2, 2), (2, 3), (2, 4), (4, 2))
        or not 0 <= parallel.data_parallel_rank < parallel.data_parallel_size
        or parallel.all2all_backend != "allgather_reducescatter"
        or any(getattr(parallel, field) != 1 for field in (
            "pipeline_parallel_size", "prefill_context_parallel_size",
            "decode_context_parallel_size"))
        or any(getattr(parallel, field, False) for field in (
            "enable_expert_parallel", "enable_elastic_ep", "enable_eplb",
            "enable_dbo", "use_sequence_parallel_moe", "enable_fault_tolerance"))
        or enable_eplb or parallel.eplb_config.num_redundant_experts != 0
    ):
        raise ValueError("Mixed TP/DP trial requires TP2/DP2, TP2/DP3, TP2/DP4 or TP4/DP2 without EP/PP/CP/SP")
    if (
        not config.use_v2_model_runner
        or model.hf_text_config.model_type != "hy_v4_flash"
        or getattr(model.hf_text_config, "flash_deepep_native1536", False)
        or model.quantization != "compressed-tensors"
        or config.kernel_config.moe_backend != "aiter"
        or (config.speculative_config is not None and not dfly_enabled(config))
        or (config.kv_transfer_config is not None and not parallel_pd_enabled(config))
        or config.attention_config.hisparse_config is not None
        or config.lora_config is not None
    ):
        raise ValueError("Mixed TP/DP requires bounded AITER W4A8 and admitted KV/DFly execution")
    mm = model.multimodal_config
    if mm is not None and not mm.language_model_only:
        raise ValueError("Mixed TP/DP initial trial requires language-model-only")
    from .quantization import _validate_aiter_w4a8_weight_residency

    if _validate_aiter_w4a8_weight_residency(config):
        raise ValueError("Mixed TP/DP trial requires resident expert weights")


def validate_moe_config(config, moe):
    """Core shards routed FFN width across TP*DP; attention retains its TP."""
    validate_config(config)
    p = moe.moe_parallel_config
    if (moe.tp_size, moe.dp_size, moe.ep_size, moe.pcp_size) != (
        config.parallel_config.tensor_parallel_size * config.parallel_config.data_parallel_size,
        config.parallel_config.data_parallel_size, 1, 1
    ) or p.use_ep:
        raise ValueError("Mixed TP/DP requires Core's TP*DP routed weight sharding")


def moe_input_capacity(config, moe):
    """Account for Core's DP all-gather before routed expert execution."""
    capacity = moe.max_num_tokens
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("MoE token capacity must be a positive integer")
    if requested(config):
        validate_moe_config(config, moe)
        # max_num_tokens is the scheduler's per-DP budget. AgRs dispatch gathers
        # DP inputs; TP replicas have identical tokens and add no further factor.
        return capacity * moe.dp_size
    return capacity
