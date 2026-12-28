# SPDX-License-Identifier: Apache-2.0
"""Select the rank-local memory-profile worker through the HCU platform seam."""
from __future__ import annotations

from ..environment import dsv41_profile_worker_enabled

WORKER = "hcu_vllm_das.dsv41.worker.HcuDSV41PcpWorker"
HT_FIXED_CAPACITY_KEY = "hcu_dsv41_w4a8_ht_fixed_capacity"
HT_SENDER_INT8_KEY = "hcu_dsv41_w4a8_ht_sender_int8"


def local_token_bound(global_tokens, max_reqs, pcp_size):
    # Core gives a prefill rank two ceil(query_len / (2 * PCP)) chunks.
    # Two extra rows per request cover their rounding and replicated decodes.
    return min(global_tokens, (global_tokens + pcp_size - 1) // pcp_size + 2 * max_reqs)


def profile_token_capacity(config, pcp_size, default_capacity):
    """Size per-rank storage for the worker selected during config resolution."""
    # Bounded replay pads retained rows to the global batch. The worker runs
    # Core's full dummy forward in this case, including Engram and MoE.
    if (config.parallel_config.worker_cls != WORKER
            or config.cache_config.swa_bounded_replay):
        return default_capacity
    from .worker import uses_pcp_channel_fp8

    if not uses_pcp_channel_fp8(config):
        return default_capacity
    scheduler = config.scheduler_config
    return local_token_bound(scheduler.max_num_batched_tokens, scheduler.max_num_seqs, pcp_size)


def w4a8_profile_selected(config):
    from ..v41_pcp_activation import pcp_enabled_for

    if (not dsv41_profile_worker_enabled()
            or not pcp_enabled_for(config)
            or config.model_config.quantization != 'hcu_dsv41_ct_w4a8'):
        return False
    from .w4a8_profile import uses_w4a8_pcp_profile

    return uses_w4a8_pcp_profile(config)


def _select(worker_cls: str, config) -> str:
    """Replace only Core's own default; a deliberate choice stays untouched."""
    from .. import dsv4_prefill

    # V4 needs the runner binding independently of V4.1's optional profiling.
    if dsv4_prefill.is_v4(config):
        return WORKER if dsv4_prefill.requires_pcp_worker(config) else worker_cls

    from ..v41_pcp_activation import pcp_enabled_for

    if dsv41_profile_worker_enabled() and pcp_enabled_for(config):
        from .worker import uses_pcp_channel_fp8

        if uses_pcp_channel_fp8(config):
            return WORKER
    return worker_cls


def install(platform) -> bool:
    platform.register_worker_selector(_select)
    return True


__all__ = ["WORKER", "install"]
