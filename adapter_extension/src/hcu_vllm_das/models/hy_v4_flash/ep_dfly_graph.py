# SPDX-License-Identifier: Apache-2.0
"""Single-node Flash EP Graph and matching dense DFly policy.

Core owns target capture, DP synchronization and KV transfer. The dense draft
keeps the target's DP identity but never joins its expert collectives.
"""

from .parallel_layout import draft_fits, ep_layout, positive


def _topology_enabled(tp, dp):
    return positive(tp) and positive(dp) and dp > 1


def requested(model, parallel):
    hf = model.hf_text_config
    expected = dict(pipeline_parallel_size=1, prefill_context_parallel_size=1,
                    decode_context_parallel_size=1)
    dp = getattr(parallel, "data_parallel_size", None)
    return (
        hf.model_type == 'hy_v4_flash'
        and getattr(hf, 'flash_deepep_native1536', False) is True
        and getattr(model, 'enforce_eager', True) is False
        and str(model.dtype) == 'torch.bfloat16'
        and model.quantization == 'compressed-tensors'
        and ep_layout(hf, parallel.tensor_parallel_size, dp)
        and all(type(getattr(parallel, name, None)) is int
                and getattr(parallel, name) == value for name, value in expected.items())
        and type(getattr(parallel, 'data_parallel_size_local', None)) is int
        and parallel.data_parallel_size_local == dp
        and type(getattr(parallel, 'data_parallel_rank', None)) is int
        and 0 <= parallel.data_parallel_rank < dp
        and parallel.enable_expert_parallel is True
        and parallel.all2all_backend == 'deepep_low_latency'
        and not any(getattr(parallel, name, False) for name in (
            'enable_dbo', 'enable_eplb', 'enable_elastic_ep',
            'enable_fault_tolerance', 'use_ubatching'))
    )


def enabled(config):
    if (getattr(config, 'speculative_config', None) is None
            or not requested(config.model_config, config.parallel_config)):
        return False
    spec, compilation = config.speculative_config, config.compilation_config
    mm = config.model_config.multimodal_config
    priority = config.kernel_config.ir_op_priority
    from .deepep1536_runtime import transport_capacity

    capacity = transport_capacity(config)
    if (not config.use_v2_model_runner
            or mm is None or mm.language_model_only is not True
            or config.kernel_config.moe_backend != 'deep_gemm'
            or config.cache_config.cache_dtype != 'fp8_ds_mla'
            or config.cache_config.enable_prefix_caching is not True
            or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or compilation.mode.name != 'VLLM_COMPILE'
            or compilation.cudagraph_mode.name != 'FULL_AND_PIECEWISE'
            or compilation.cudagraph_mm_encoder
            or (priority.rms_norm and priority.rms_norm[0] != 'native')
            or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != 'native')
            or spec is None or spec.method != 'dfly'
            or spec.enforce_eager is not False
            or spec.draft_model_config.enforce_eager is not False
            or spec.kv_cache_dtype not in (None, 'fp8_ds_mla')
            or spec.rejection_sample_method != 'standard'
            or type(config.scheduler_config.max_num_seqs) is not int
            or not draft_fits(spec.num_speculative_tokens, config.scheduler_config.max_num_seqs, capacity)):
        raise ValueError('Flash EP Graph trial requires single-node EP, APC, native norms, '
                         'FULL_AND_PIECEWISE and non-eager DFly within token capacity')
    validate_runtime_parallel(config.parallel_config, spec.target_model_config,
                              spec.target_parallel_config)
    transfer = config.kv_transfer_config
    if transfer is not None and not (
            getattr(transfer, "kv_connector", None) == 'MooncakeConnector'
            and getattr(transfer, "kv_connector_module_path", None) is None
            and getattr(transfer, "kv_role", None) == 'kv_consumer'):
        raise ValueError('Flash EP Graph PD requires a native Mooncake consumer')
    return True


def validate_runtime_parallel(actual, target_model, target_parallel):
    if not requested(target_model, target_parallel):
        raise ValueError('Flash EP DFly requires its immutable EP target owner')
    for name in ('tensor_parallel_size', 'data_parallel_size', 'data_parallel_size_local',
                 'data_parallel_rank', 'pipeline_parallel_size',
                 'prefill_context_parallel_size', 'decode_context_parallel_size'):
        if getattr(actual, name) != getattr(target_parallel, name):
            raise ValueError(f'Flash DFly parallel owner differs from target: {name}')
    if getattr(actual, 'is_moe_model', None) is False:
        if actual.enable_expert_parallel:
            raise ValueError('Flash dense DFly draft cannot join target EP')
    elif not requested(target_model, actual):
        raise ValueError('Flash target lost its EP ownership')


def validate_step(dp_size, dp_rank, state, *, local_reqs, dummy_run, target_tp_size=1):
    if dummy_run:
        return
    if (not _topology_enabled(target_tp_size, dp_size)
            or type(dp_rank) is not int or not 0 <= dp_rank < dp_size
            or state is None or type(state.eager) is not bool
            or len(state.num_tokens_across_dp) != dp_size
            or type(local_reqs) is not int or not 0 <= local_reqs <= state.num_reqs):
        raise ValueError('Flash DFly needs its target TP/DP geometry and existing DP synchronization')
