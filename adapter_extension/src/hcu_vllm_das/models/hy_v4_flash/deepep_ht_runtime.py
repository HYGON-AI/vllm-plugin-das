# SPDX-License-Identifier: Apache-2.0
"""Explicit bounded HT trials with unchanged dense TP ownership."""


def _hf_requested(model):
    value = getattr(getattr(model, 'hf_text_config', None), 'flash_deepep_ht', False)
    if type(value) is not bool:
        raise ValueError('flash_deepep_ht must be a boolean')
    return value


def requested(model_or_config):
    """Admit HT from the PCP producer opt-in, or from the legacy HF flag."""
    config = None
    model = model_or_config
    if (getattr(model_or_config, 'model_config', None) is not None
            and hasattr(model_or_config, 'parallel_config')):
        config = model_or_config
        model = config.model_config
    if _hf_requested(model):
        return True
    if config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none
            current = get_current_vllm_config_or_none()
        except Exception:
            current = None
        if current is not None and getattr(current, 'model_config', None) is model:
            config = current
    if config is None:
        return False
    from .pcp_ep_ht_runtime import requested as pcp_requested

    return pcp_requested(config)


def validate_token_budgets(scheduler, *, megamoe_pcp_size=1):
    """Bound the rows presented to the executor without changing the scheduler."""
    batched = getattr(scheduler, 'max_num_batched_tokens', None)
    scheduled = getattr(scheduler, 'max_num_scheduled_tokens', None)
    if scheduled is None:
        scheduled = batched
    if any(type(n) is not int or n < 1 for n in (batched, scheduled)):
        raise ValueError('Flash HT token budgets must be positive integers')
    limit = 8192
    if max(batched, scheduled) <= limit:
        return
    # MegaMoE allocates a rank-local buffer. Use the very same conservative
    # bound, including the rounding of both chunks of each prefill request.
    if megamoe_pcp_size > 1:
        from ...dsv41.profile_worker import local_token_bound

        seqs = scheduler.max_num_seqs
        if (type(seqs) is int and seqs > 0 and scheduled <= batched
                and local_token_bound(batched, seqs, megamoe_pcp_size) <= limit):
            return
    raise ValueError('Flash HT token budgets exceed the per-rank limit of 8192')


def validate_config(config):
    from .pcp_ep_ht_runtime import requested as pcp_requested, validate_config as validate_pcp

    if pcp_requested(config):
        validate_pcp(config, require_splitting=True)
        return
    from .pd_runtime import parallel_pd_enabled
    from .deepep1536_runtime import requested as ll_requested
    from .quantization import _validate_aiter_w4a8_weight_residency
    from .ht_prefill_graph import requested as graph_requested, validate_config as validate_graph

    model, p = config.model_config, config.parallel_config
    if not requested(config) or ll_requested(model):
        raise ValueError('Flash HT requires an exclusive explicit HT opt-in')
    from .parallel_layout import ep_layout
    if (not ep_layout(model.hf_text_config, p.tensor_parallel_size, p.data_parallel_size)
            or p.data_parallel_size_local != p.data_parallel_size
            or not 0 <= p.data_parallel_rank < p.data_parallel_size
            or not p.enable_expert_parallel or p.all2all_backend != 'deepep_high_throughput'
            or any(getattr(p, field) != 1 for field in (
                'pipeline_parallel_size', 'prefill_context_parallel_size', 'decode_context_parallel_size'))
            or any(getattr(p, field, False) for field in (
                'enable_dbo', 'enable_eplb', 'enable_elastic_ep',
                'enable_fault_tolerance', 'use_ubatching'))
            or p.eplb_config.num_redundant_experts != 0):
        raise ValueError('Flash HT requires local EP with even expert sharding without PP/CP/SP/EPLB/DBO')
    graph = graph_requested(config)
    if graph:
        validate_graph(config, require_splitting=True)
    if ((not model.enforce_eager and not graph) or not config.use_v2_model_runner
            or model.hf_text_config.model_type != 'hy_v4_flash'
            or model.quantization != 'compressed-tensors' or config.kernel_config.moe_backend != 'deep_gemm'
            or config.speculative_config is not None
            or (config.kv_transfer_config is not None and not parallel_pd_enabled(config))
            or config.lora_config is not None or config.attention_config.hisparse_config is not None
            or (model.multimodal_config is not None and not model.multimodal_config.language_model_only)
            or _validate_aiter_w4a8_weight_residency(config)):
        raise ValueError('Flash HT requires eager or explicitly admitted producer Graph W4A8 and native MRV2')
    if not graph:
        validate_token_budgets(config.scheduler_config)


def validate_moe(config, moe):
    import torch
    from .megamoe_runtime import selected_backend

    validate_config(config)
    p, actual = config.parallel_config, moe.moe_parallel_config
    ranks = p.tensor_parallel_size * p.data_parallel_size * p.prefill_context_parallel_size
    if (moe.num_experts % ranks
            or (actual.tp_size, actual.dp_size, actual.ep_size, actual.pcp_size)
            != (1, p.data_parallel_size, ranks, p.prefill_context_parallel_size)
            or not actual.use_ep or actual.enable_eplb or actual.is_sequence_parallel
            or actual.all2all_backend != 'deepep_high_throughput'
            or not 0 <= actual.ep_rank < ranks
            or (moe.num_experts, moe.num_logical_experts, moe.num_local_experts,
                moe.hidden_dim, moe.intermediate_size, moe.experts_per_token) != (512, 512, 512 // ranks, 1536, 1536, 16)
            or moe.moe_backend != selected_backend(config) or moe.in_dtype != torch.bfloat16
            or moe.activation.value != 'silu' or not moe.is_act_and_mul or moe.has_bias
            or moe.is_lora_enabled or moe.swiglu_limit != 10
            or moe.swiglu_alpha not in (None, 1.) or moe.swiglu_beta not in (None, 0.)
            or moe.apply_router_weight_on_input
            or moe.max_num_tokens != config.scheduler_config.max_num_batched_tokens):
        raise ValueError('Flash HT experts must preserve the full latent1536 CT geometry and EP membership')
    if p.prefill_context_parallel_size > 1 and (
            actual.tp_rank != 0 or actual.dp_rank != 0
            or actual.pcp_rank != actual.ep_rank // p.tensor_parallel_size):
        raise ValueError('Flash PCP HT expert ranks must match the PCP token owners')


def make_quant_config(source, config):
    from .deepep_ht_w4a8_moe import FlashDeepEPHTConfig
    from .megamoe_runtime import requested as mega_requested

    validate_config(config)
    cls = FlashDeepEPHTConfig
    if mega_requested(config):
        from .megamoe_w4a8 import FlashMegaMoEConfig

        cls = FlashMegaMoEConfig
    result = cls.for_moe(source)
    result._runtime_config = config
    return result
