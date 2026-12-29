# SPDX-License-Identifier: Apache-2.0
"""Mixed TP/DP with Core gather and reduce-scatter."""

from .parallel_layout import gather_requested as requested


def validate_config(config, *, enable_eplb=False):
    from .pd_runtime import parallel_pd_enabled
    from .tp_dp_graph import requested as graph_requested, validate_config as validate_graph
    from .quantization import supports_gather_moe
    from .tp_dp_dfly_graph import enabled as dfly_enabled

    model, parallel = config.model_config, config.parallel_config
    if not requested(config):
        raise ValueError("Mixed TP/DP requires shardable attention and FFN dimensions without EP")
    if graph_requested(config) or not model.enforce_eager:
        validate_graph(config)
    if (
        type(parallel.data_parallel_rank) is not int
        or not 0 <= parallel.data_parallel_rank < parallel.data_parallel_size
        or parallel.data_parallel_size_local != parallel.data_parallel_size
        or any(getattr(parallel, field) != 1 for field in (
            "pipeline_parallel_size", "prefill_context_parallel_size",
            "decode_context_parallel_size"))
        or any(getattr(parallel, field, False) for field in (
            "enable_expert_parallel", "enable_elastic_ep", "enable_eplb",
            "enable_dbo", "use_sequence_parallel_moe", "enable_fault_tolerance"))
        or enable_eplb or parallel.eplb_config.num_redundant_experts != 0
    ):
        raise ValueError("Mixed TP/DP requires local DP without EP/PP/CP/SP")
    if (
        not config.use_v2_model_runner
        or model.hf_text_config.model_type != "hy_v4_flash"
        or getattr(model.hf_text_config, "flash_deepep_native1536", False)
        or model.quantization != "compressed-tensors"
        or not supports_gather_moe(config)
        or (config.speculative_config is not None and not dfly_enabled(config))
        or (config.kv_transfer_config is not None and not parallel_pd_enabled(config))
        or config.attention_config.hisparse_config is not None
        or config.lora_config is not None
    ):
        raise ValueError("Mixed TP/DP requires bounded channel W4A8 or W8A8 and admitted KV/DFly execution")
    mm = model.multimodal_config
    if mm is not None and not mm.language_model_only:
        raise ValueError("Mixed TP/DP requires language-model-only")
    from .quantization import _validate_aiter_w4a8_weight_residency

    if _validate_aiter_w4a8_weight_residency(config):
        raise ValueError("Mixed TP/DP requires resident expert weights")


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
