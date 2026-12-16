# SPDX-License-Identifier: Apache-2.0
"""Explicit single-node Flash DP8/EP8 Graph and rank-local DFly policy.

Core owns target capture, DP synchronization and KV transfer. The dense draft
keeps the target's DP identity but never joins its expert collectives.
"""

import os


EAGER_DRAFT_FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY_EAGER_DRAFT'
EAGER_DRAFT_KEY = 'hy4_flash_eager_dfly_draft'


def eager_draft_requested():
    """Separate DP16 trial; preserve the qualified graph-draft default."""
    value = os.environ.get(EAGER_DRAFT_FLAG, '0')
    if value not in ('0', '1'):
        raise ValueError('Flash eager DFly draft opt-in must be 0 or 1')
    if value == '1' and os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') != '1':
        raise ValueError('Flash eager DFly draft trial requires supernode16')
    return value == '1'


def requested(model, parallel):
    if os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY') != '1':
        return False
    hf = model.hf_text_config
    size = 16 if os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1' else 8
    expected = dict(tensor_parallel_size=1, data_parallel_size=8,
                    pipeline_parallel_size=1, prefill_context_parallel_size=1,
                    decode_context_parallel_size=1)
    expected['data_parallel_size'] = size
    return (
        hf.model_type == 'hy_v4_flash'
        and getattr(hf, 'flash_deepep_native1536', False) is True
        and model.enforce_eager is False
        and str(model.dtype) == 'torch.bfloat16'
        and model.quantization == 'compressed-tensors'
        and all(type(getattr(parallel, name, None)) is int
                and getattr(parallel, name) == value for name, value in expected.items())
        and parallel.data_parallel_size_local == size
        and type(parallel.data_parallel_rank) is int
        and 0 <= parallel.data_parallel_rank < size
        and parallel.enable_expert_parallel is True
        and parallel.all2all_backend == 'deepep_low_latency'
        and not any(getattr(parallel, name, False) for name in (
            'enable_dbo', 'enable_eplb', 'enable_elastic_ep',
            'enable_fault_tolerance', 'use_ubatching'))
    )


def enabled(config):
    if not requested(config.model_config, config.parallel_config):
        return False
    spec, compilation = config.speculative_config, config.compilation_config
    mm = config.model_config.multimodal_config
    priority = config.kernel_config.ir_op_priority
    from .deepep1536_runtime import transport_capacity

    capacity = transport_capacity(config)
    draft_eager = eager_draft_requested()
    value = (getattr(config, 'additional_config', None) or {}).get(EAGER_DRAFT_KEY, False)
    if type(value) is not bool or value != draft_eager:
        raise ValueError('Flash eager DFly draft requires matching environment/config opt-ins')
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
            or not priority.rms_norm or priority.rms_norm[0] != 'native'
            or not priority.fused_add_rms_norm or priority.fused_add_rms_norm[0] != 'native'
            or spec is None or spec.method != 'dfly'
            or type(spec.num_speculative_tokens) is not int or spec.num_speculative_tokens != 5
            or spec.enforce_eager is not draft_eager
            or spec.draft_model_config.enforce_eager is not draft_eager
            or spec.kv_cache_dtype not in (None, 'fp8_ds_mla')
            or spec.rejection_sample_method not in ('standard', 'synthetic')
            or type(config.scheduler_config.max_num_seqs) is not int
            or not 1 <= config.scheduler_config.max_num_seqs * 6 <= capacity):
        raise ValueError('Flash EP Graph trial requires DP8/EP8, APC, native norms, '
                         'FULL_AND_PIECEWISE and non-eager DFly5 within token capacity')
    validate_runtime_parallel(config.parallel_config, spec.target_model_config,
                              spec.target_parallel_config)
    transfer = config.kv_transfer_config
    if transfer is not None and not (
            all(os.environ.get(name) == '1' for name in (
                'HCU_HY4_FLASH_EXPERIMENTAL_PD',
                'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD',
                'HCU_HY4_FLASH_EXPERIMENTAL_PD_DFLY'))
            and transfer.kv_connector == 'MooncakeConnector'
            and transfer.kv_connector_module_path is None
            and transfer.kv_role == 'kv_consumer'):
        raise ValueError('Flash EP Graph PD requires an explicitly enabled native Mooncake consumer')
    return True


def validate_runtime_parallel(actual, target_model, target_parallel):
    if not requested(target_model, target_parallel):
        raise ValueError('Flash EP DFly requires its immutable DP8/EP8 target owner')
    for name in ('tensor_parallel_size', 'data_parallel_size', 'data_parallel_size_local',
                 'data_parallel_rank', 'pipeline_parallel_size',
                 'prefill_context_parallel_size', 'decode_context_parallel_size'):
        if getattr(actual, name) != getattr(target_parallel, name):
            raise ValueError(f'Flash DFly parallel owner differs from target: {name}')
    if getattr(actual, 'is_moe_model', None) is False:
        if actual.enable_expert_parallel:
            raise ValueError('Flash dense DFly draft cannot join target EP')
    elif not requested(target_model, actual):
        raise ValueError('Flash target lost its DP8/EP8 ownership')


def validate_step(dp_size, dp_rank, state, *, local_reqs, dummy_run):
    if dummy_run:
        return
    size = 16 if os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1' else 8
    if (dp_size != size or type(dp_rank) is not int or not 0 <= dp_rank < size
            or state is None or type(state.eager) is not bool
            or len(state.num_tokens_across_dp) != size
            or type(local_reqs) is not int or not 0 <= local_reqs <= state.num_reqs):
        raise ValueError('Flash DFly needs the target runner\'s existing DP8 synchronization')
