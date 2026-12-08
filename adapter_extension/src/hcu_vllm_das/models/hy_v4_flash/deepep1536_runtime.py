# SPDX-License-Identifier: Apache-2.0
"""Explicit eager, bounded DP/EP model admission for native1536 LL trials."""


def requested(model):
    value = getattr(getattr(model, 'hf_text_config', None), 'flash_deepep_native1536', False)
    if type(value) is not bool:
        raise ValueError('flash_deepep_native1536 must be a boolean')
    return value


def validate_config(config, *, enable_eplb=False):
    model, parallel = config.model_config, config.parallel_config
    if not requested(model):
        raise ValueError('Native1536 LL requires explicit flash_deepep_native1536=true')
    ranks = parallel.data_parallel_size
    if (ranks not in (4, 8) or parallel.tensor_parallel_size != 1
            or not parallel.enable_expert_parallel
            or parallel.all2all_backend != 'deepep_low_latency'
            or not 0 <= parallel.data_parallel_rank < ranks
            or any(getattr(parallel, name) != 1 for name in (
                'pipeline_parallel_size', 'prefill_context_parallel_size', 'decode_context_parallel_size'))
            or any(getattr(parallel, name, False) for name in (
                'enable_dbo', 'enable_eplb', 'enable_elastic_ep',
                'use_sequence_parallel_moe', 'enable_fault_tolerance'))
            or enable_eplb or parallel.eplb_config.num_redundant_experts != 0):
        raise ValueError('Native1536 LL trial requires intranode TP1/DP4-8/EP4-8')
    if (not model.enforce_eager or not config.use_v2_model_runner
            or model.hf_text_config.model_type != 'hy_v4_flash'
            or model.quantization != 'compressed-tensors'
            or config.kernel_config.moe_backend != 'deep_gemm'
            or config.speculative_config is not None or config.kv_transfer_config is not None
            or config.lora_config is not None or config.attention_config.hisparse_config is not None):
        raise ValueError('Native1536 LL model trial requires eager W4A8, native MRV2 and local KV')
    mm = model.multimodal_config
    if mm is not None and not mm.language_model_only:
        raise ValueError('Native1536 LL initial model trial requires language-model-only')
    for field in ('max_num_batched_tokens', 'max_num_scheduled_tokens'):
        value = getattr(config.scheduler_config, field)
        if type(value) is not int or not 1 <= value <= 384:
            raise ValueError('Native1536 LL initial model trial requires token budgets <=384')
    from .quantization import _validate_aiter_w4a8_weight_residency

    if _validate_aiter_w4a8_weight_residency(config):
        raise ValueError('Native1536 LL trial requires resident expert weights')


def make_quant_config(source, config):
    import deep_ep
    from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
    from .deepep1536_w4a8_moe import FlashDeepEP1536Config

    validate_config(config)
    ranks = config.parallel_config.data_parallel_size
    manager = get_ep_all2all_manager()
    if manager.world_size != ranks or manager.dp_world_size != ranks or manager.internode:
        raise ValueError('Native1536 LL transport requires one intranode Core EP manager')
    kwargs = manager._make_all2all_kwargs(384, 1536, ranks, 512, 512 // ranks)
    kwargs['num_rdma_bytes'] = max(kwargs['num_rdma_bytes'],
        deep_ep.Buffer.get_low_latency_rdma_size_hint(384, 1536, ranks, 512,
                                                     quant_group_size=0, num_topk=16))
    buffer = manager.handle_cache.get_or_create(kwargs, deep_ep.Buffer)
    result = FlashDeepEP1536Config.with_transport(source, buffer, capacity=384)
    result._runner_owned = True
    return result
