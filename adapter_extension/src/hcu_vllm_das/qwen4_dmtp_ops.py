# SPDX-License-Identifier: Apache-2.0
"""Qwen4 DMTP attention and prefix cache integration."""

import sys
from copy import copy
from functools import wraps
from types import BuiltinFunctionType, FunctionType, SimpleNamespace


def flash_attn_provider():
    try:
        import flash_attn
    except (ImportError, OSError):
        return None

    # The DTK wheel re-exports both functions from the loaded interface. Do
    # not trigger lazy stub attributes or force-load the GPU extension on CPU.
    interface = sys.modules.get("flash_attn.flash_attn_interface")
    if interface is None:
        return None
    native = vars(interface).get("flash_attn_cuda")
    symbols = getattr(native, "__dict__", {})
    reader = vars(interface).get("dmtp_paged_attn_fp8_func")
    writer = vars(interface).get("store_kv_fp8_func")
    if (vars(flash_attn).get("dmtp_paged_attn_fp8_func") is not reader
            or vars(flash_attn).get("store_kv_fp8_func") is not writer):
        return None
    # Adapter Missing objects are callable, including when already cached.
    if not all(isinstance(fn, (FunctionType, BuiltinFunctionType)) for fn in (
        reader, writer, symbols.get("dmtp_paged_attention_fp8"), symbols.get("store_kv_fp8"),
    )):
        return None
    return SimpleNamespace(
        dmtp_paged_attn_fp8_e5m2=reader,
        store_kv_fp8_e5m2=writer,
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
        result = apply_copies(self, scheduler_output)
        # Only the inner Core update sees the stripped plan. Register repairs
        # once, after every copy succeeded, from the original scheduler output.
        boundary = getattr(self.speculator, "_boundary", None)
        if boundary is not None and (
            not boundary.selective or scheduler_output.scheduled_new_reqs
            or scheduler_output.finished_req_ids or scheduler_output.preempted_req_ids
        ):
            boundary.update(scheduler_output)
        elif boundary is None and any(
            hasattr(req, "_das_repair_end")
            for req in getattr(scheduler_output, "scheduled_new_reqs", ())
        ):
            raise RuntimeError("DMTP repair scheduled without a worker boundary")
        return result

    def apply_copies(self, scheduler_output):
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
