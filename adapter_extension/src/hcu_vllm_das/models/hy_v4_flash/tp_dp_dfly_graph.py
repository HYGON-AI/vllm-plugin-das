# SPDX-License-Identifier: Apache-2.0
"""Opt-in native TP/DP Graph DFly; Core owns DP synchronization and capture."""

import os


def topology_enabled(tp, dp):
    return (type(tp) is int and type(dp) is int
            and (tp, dp) in ((2, 2), (2, 3), (2, 4), (4, 2)))


def requested(model, parallel):
    if os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_TP_DP_DFLY') != '1':
        return False
    return (
        model.hf_text_config.model_type == 'hy_v4_flash'
        and not getattr(model.hf_text_config, 'flash_deepep_native1536', False)
        and not getattr(model.hf_text_config, 'flash_deepep_ht', False)
        and model.enforce_eager is False
        and str(model.dtype) == 'torch.bfloat16'
        and model.quantization == 'compressed-tensors'
        and topology_enabled(parallel.tensor_parallel_size, parallel.data_parallel_size)
        and type(parallel.data_parallel_size_local) is int
        and parallel.data_parallel_size_local == parallel.data_parallel_size
        and type(parallel.data_parallel_rank) is int
        and 0 <= parallel.data_parallel_rank < parallel.data_parallel_size
        and all(type(getattr(parallel, name, None)) is int
                and getattr(parallel, name) == 1 for name in (
                    'pipeline_parallel_size', 'prefill_context_parallel_size',
                    'decode_context_parallel_size'))
        and parallel.enable_expert_parallel is False
        and parallel.all2all_backend == 'allgather_reducescatter'
        and not any(getattr(parallel, name, False) for name in (
            'enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'enable_fault_tolerance',
            'use_ubatching', 'use_sequence_parallel_moe'))
    )


def validate_runtime_parallel(actual, target_model, target_parallel):
    if not requested(target_model, target_parallel):
        raise ValueError('Flash TP/DP DFly requires its immutable non-EP target owner')
    for name in ('tensor_parallel_size', 'data_parallel_size', 'data_parallel_size_local',
                 'data_parallel_rank', 'pipeline_parallel_size',
                 'prefill_context_parallel_size', 'decode_context_parallel_size',
                 'all2all_backend'):
        if getattr(actual, name) != getattr(target_parallel, name):
            raise ValueError(f'Flash TP/DP DFly parallel owner differs from target: {name}')
    if actual.enable_expert_parallel:
        raise ValueError('Flash TP/DP target and dense draft cannot join EP')


def enabled(config):
    if not requested(config.model_config, config.parallel_config):
        return False
    spec = config.speculative_config
    if spec is None:
        return False
    additional = config.additional_config or {}
    budget = config.scheduler_config.max_num_batched_tokens
    scheduled = getattr(config.scheduler_config, 'max_num_scheduled_tokens', budget)
    if (additional.get('hy4_flash_tp_dp') is not True
            or additional.get('hy4_flash_tp_dp_graph') is not True
            or spec.method != 'dfly'
            or type(spec.num_speculative_tokens) is not int or spec.num_speculative_tokens != 5
            or spec.enforce_eager is not False
            or spec.draft_model_config.enforce_eager is not False
            or spec.kv_cache_dtype not in (None, 'fp8_ds_mla')
            or spec.rejection_sample_method != 'standard'
            or type(config.scheduler_config.max_num_seqs) is not int
            or not 1 <= config.scheduler_config.max_num_seqs * 6 <= min(budget, scheduled)):
        raise ValueError('Flash TP/DP Graph requires explicit non-eager DFly5 within per-DP token capacity')
    validate_runtime_parallel(config.parallel_config, spec.target_model_config,
                              spec.target_parallel_config)
    transfer = config.kv_transfer_config
    if transfer is not None:
        from .tp_dp_graph import native_pd_consumer_requested
        if (not native_pd_consumer_requested(config)
                or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_PD_DFLY') != '1'):
            raise ValueError('Flash TP/DP DFly PD requires an explicitly enabled native consumer')
    return True


def validate_step(dp_size, dp_rank, state, *, local_reqs, dummy_run, target_tp_size):
    if dummy_run:
        return
    if (not topology_enabled(target_tp_size, dp_size)
            or type(dp_rank) is not int or not 0 <= dp_rank < dp_size
            or state is None or type(state.eager) is not bool
            or len(state.num_tokens_across_dp) != dp_size
            or type(local_reqs) is not int or not 0 <= local_reqs <= state.num_reqs):
        raise ValueError('Flash TP/DP DFly needs its existing Core DP synchronization')
