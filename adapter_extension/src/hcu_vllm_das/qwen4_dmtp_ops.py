# SPDX-License-Identifier: Apache-2.0
"""Qwen4 DMTP attention and prefix cache integration."""

from copy import copy
from functools import wraps
from types import SimpleNamespace


def flash_attn_provider():
    try:
        from flash_attn import dmtp_paged_attn_fp8_func, store_kv_fp8_func
    except ImportError:
        return None

    if not callable(dmtp_paged_attn_fp8_func) or not callable(store_kv_fp8_func):
        return None
    return SimpleNamespace(
        dmtp_paged_attn_fp8_e5m2=dmtp_paged_attn_fp8_func,
        store_kv_fp8_e5m2=store_kv_fp8_func,
    )


# Core gathers all source pages into a temporary before scattering. Qwen4
# hybrid blocks can be several MiB each (5.39 GiB in one prefill step).
_COPY_BATCH = 64


def install_bounded_cow(model_runner, speculator_cls):
    runner = model_runner.GPUModelRunner
    original = runner.update_requests
    if getattr(original, "_hcu_dmtp_cow", False):
        return

    @wraps(original)
    def update_requests(self, scheduler_output):
        if not isinstance(self.speculator, speculator_cls):
            return original(self, scheduler_output)
        pairs = scheduler_output.kv_cache_block_copies
        if not pairs or len(pairs) <= _COPY_BATCH:
            return original(self, scheduler_output)

        # A chain or cycle needs Core's single snapshot. Never split a write
        # conflict, even if a future scheduler starts emitting such plans.
        destinations = {dst for _, dst in pairs}
        if len(destinations) != len(pairs) or any(
            src in destinations for src, _ in pairs
        ):
            return original(self, scheduler_output)

        # MRV2 must append block IDs and zero fresh pages before any CoW.
        # Keep the scheduler's plan intact for other consumers and use Core's
        # original layout/alias handling for every chunk.
        state = copy(scheduler_output)
        state.kv_cache_block_copies = None
        result = original(self, state)
        for pos in range(0, len(pairs), _COPY_BATCH):
            model_runner.copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                pairs[pos : pos + _COPY_BATCH],
            )
        return result

    update_requests._hcu_dmtp_cow = True
    runner.update_requests = update_requests
