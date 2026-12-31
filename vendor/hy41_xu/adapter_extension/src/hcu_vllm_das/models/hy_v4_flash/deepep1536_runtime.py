# SPDX-License-Identifier: Apache-2.0
"""Explicit bounded DP/EP model admission for native1536 LL trials."""


def requested(model):
    value = getattr(getattr(model, 'hf_text_config', None), 'flash_deepep_native1536', False)
    if type(value) is not bool:
        raise ValueError('flash_deepep_native1536 must be a boolean')
    return value


def transport_capacity(config):
    additional = getattr(config, 'additional_config', None) or {}
    capacity = additional.get('hy4_flash_ll_capacity', 384)
    if type(capacity) is not int or capacity not in (64, 128, 384):
        raise ValueError('Flash LL transport capacity must be the integer 64, 128 or 384')
    if capacity == 128:
        parallel = config.parallel_config
        from .supernode16 import enabled as supernode_enabled
        expected = 16 if supernode_enabled(config) else 8
        if parallel.tensor_parallel_size * parallel.data_parallel_size != expected:
            raise ValueError('Flash LL transport capacity 128 is qualified only for EP8')
    for field in ('max_num_batched_tokens', 'max_num_scheduled_tokens'):
        value = getattr(config.scheduler_config, field)
        if type(value) is not int or not 1 <= value <= capacity:
            raise ValueError(f'Flash LL {field} must not exceed transport capacity {capacity}')
    return capacity


def validate_config(config, *, enable_eplb=False):
    from .pd_runtime import parallel_pd_enabled
    from .ep_dfly_graph import enabled as ep_dfly_graph

    model, parallel = config.model_config, config.parallel_config
    if not requested(model):
        raise ValueError('Native1536 LL requires explicit flash_deepep_native1536=true')
    dp = parallel.data_parallel_size
    topology = parallel.tensor_parallel_size, dp
    from .supernode16 import enabled as supernode_enabled
    topologies = ((1, 16),) if supernode_enabled(config) else ((1, 4), (1, 8), (2, 2), (2, 4), (4, 2))
    if (topology not in topologies
            or not parallel.enable_expert_parallel
            or parallel.all2all_backend != 'deepep_low_latency'
            or not 0 <= parallel.data_parallel_rank < dp
            or any(getattr(parallel, name) != 1 for name in (
                'pipeline_parallel_size', 'prefill_context_parallel_size', 'decode_context_parallel_size'))
            or any(getattr(parallel, name, False) for name in (
                'enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'enable_fault_tolerance'))
            or enable_eplb or parallel.eplb_config.num_redundant_experts != 0):
        raise ValueError('Native1536 LL trial requires intranode TP1DP4/8, TP2DP2/4 or TP4DP2 with EP=TP*DP')
    graph = ep_dfly_graph(config)
    if ((not model.enforce_eager and not graph) or not config.use_v2_model_runner
            or model.hf_text_config.model_type != 'hy_v4_flash'
            or model.quantization != 'compressed-tensors'
            or config.kernel_config.moe_backend != 'deep_gemm'
            or (config.speculative_config is not None and not graph)
            or (config.kv_transfer_config is not None and not parallel_pd_enabled(config))
            or config.lora_config is not None or config.attention_config.hisparse_config is not None):
        raise ValueError('Native1536 LL model trial requires eager W4A8, native MRV2 and local KV')
    mm = model.multimodal_config
    if mm is not None and not mm.language_model_only:
        raise ValueError('Native1536 LL initial model trial requires language-model-only')
    transport_capacity(config)
    from .quantization import _validate_aiter_w4a8_weight_residency

    if _validate_aiter_w4a8_weight_residency(config):
        raise ValueError('Native1536 LL trial requires resident expert weights')


def make_quant_config(source, config):
    import deep_ep
    from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
    from .deepep1536_w4a8_moe import FlashDeepEP1536Config

    validate_config(config)
    capacity = transport_capacity(config)
    dp = config.parallel_config.data_parallel_size
    ranks = config.parallel_config.tensor_parallel_size * dp
    manager = get_ep_all2all_manager()
    if manager.world_size != ranks or manager.dp_world_size != dp or manager.internode:
        raise ValueError('Native1536 LL transport requires one intranode Core EP manager')
    kwargs = manager._make_all2all_kwargs(capacity, 1536, ranks, 512, 512 // ranks)
    kwargs['num_rdma_bytes'] = max(kwargs['num_rdma_bytes'],
        deep_ep.Buffer.get_low_latency_rdma_size_hint(capacity, 1536, ranks, 512,
                                                     quant_group_size=0, num_topk=16))
    buffer = manager.handle_cache.get_or_create(kwargs, deep_ep.Buffer)
    result = FlashDeepEP1536Config.with_transport(source, buffer, capacity=capacity)
    result._runner_owned = True
    return result
