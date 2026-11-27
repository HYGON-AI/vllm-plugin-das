# SPDX-License-Identifier: Apache-2.0
"""CPU-only capacity policy for the explicit synchronous reclaim runtime.

Host slots back *every* logical page, including resident pages. Consequently
host and GPU capacities must never be added to admit a longer request.
"""
import math
import os


def reclaim_enabled():
    return os.environ.get('VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM') == '1'


def reclaim_options(config):
    if not reclaim_enabled():
        return None
    if os.environ.get('VLLM_HCU_HISPARSE_RESIDENCY') != '1':
        raise ValueError('GPU block reclaim requires HiSparse residency=1')
    if os.environ.get('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK') == '1':
        raise ValueError('GPU block reclaim cannot use SKIP_MAXLEN_CHECK')
    transfer = config.kv_transfer_config
    if getattr(transfer, 'kv_connector', None) != 'HiSparseConnector':
        raise ValueError('reclaim requires a direct HiSparseConnector (no MultiConnector)')
    extra = transfer.kv_connector_extra_config or {}
    if not isinstance(extra.get('reclaim_runtime_factory'), str) or not extra['reclaim_runtime_factory']:
        raise ValueError('reclaim_runtime_factory must supply the synchronous worker driver')
    working_set = extra.get('resident_working_set_tokens')
    if not isinstance(working_set, int) or isinstance(working_set, bool) or working_set <= 0:
        raise ValueError('resident_working_set_tokens must be a positive top-k/tail/chunk budget')
    host_gib = float(extra.get('host_pool_gib', 0))
    if not math.isfinite(host_gib) or host_gib <= 0:
        raise ValueError('reclaim requires a finite positive host_pool_gib per rank')
    if (not config.model_config.enforce_eager
            or config.scheduler_config.async_scheduling
            or getattr(config, 'use_v2_model_runner', False)
            or getattr(config, 'speculative_config', None) is not None
            or config.cache_config.enable_prefix_caching):
        raise ValueError('reclaim requires eager synchronous V1, no speculation/prefix caching')
    parallel = config.parallel_config
    if any(getattr(parallel, name, 1) != 1 for name in (
            'pipeline_parallel_size', 'decode_context_parallel_size',
            'prefill_context_parallel_size')):
        raise ValueError('reclaim does not support PP/DCP/PCP')
    if getattr(config.cache_config, 'num_gpu_blocks_override', None) is not None:
        raise ValueError('reclaim capacity acceptance requires no GPU block override')
    return extra


def check_sparse_specs(specs):
    """Only exclusive sparse MLA geometry has a reclaim ownership contract."""
    if not specs:
        raise ValueError('reclaim requires nonempty sparse MLA cache specs')
    sizes = set()
    for name, spec in specs.items():
        if ('indexer' in name or getattr(spec, 'cache_dtype_str', None) != 'fp8_ds_mla'
                or type(spec).__name__ == 'SlidingWindowMLASpec'):
            raise ValueError('reclaim requires exclusive fp8_ds_mla groups; mixed/indexer unsupported')
        sizes.add(spec.block_size)
    if len(sizes) != 1 or next(iter(sizes)) <= 0:
        raise ValueError('reclaim requires a common positive sparse page size')


def check_residency_capacity(*, gpu_bytes, full_context_bytes, host_bytes,
                             max_model_len, resident_working_set_tokens,
                             estimate_gpu_max_len):
    """Keep the wheel's exact size/estimator, including its null-page reserve."""
    if gpu_bytes <= 0:
        raise ValueError('no usable GPU KV memory for the resident working set')
    if full_context_bytes > host_bytes:
        raise ValueError('HiSparse host pool cannot back max_model_len (all logical pages)')
    resident_limit = estimate_gpu_max_len(gpu_bytes)
    if min(max_model_len, resident_working_set_tokens) > resident_limit:
        raise ValueError('HiSparse top-k/tail/prefill working set exceeds GPU KV capacity')
    return resident_limit
