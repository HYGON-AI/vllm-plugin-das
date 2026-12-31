# SPDX-License-Identifier: Apache-2.0
"""Bind an optional wide-union resolver to one Core HiSparse index group."""

from copy import copy
from threading import RLock, get_ident

import torch

from hcu_vllm_das.environment import optional_custom_ops_allowed

_lock = RLock()


class _WideCacheOps:
    """Adapt the Core 0.36 resolver ABI. Core still owns planning and invalidation."""

    def __init__(self, core, resolve, gather, runtime):
        self.hisparse_invalidate_written_slots = core.hisparse_invalidate_written_slots
        self.hisparse_gather_plan = core.hisparse_gather_plan
        self.hisparse_gather_compact = gather
        self._resolve = resolve
        self._rows = torch.arange(runtime.max_swap_rows, dtype=torch.int32, device=runtime.device)

    def hisparse_resolve_residency(
        self, host, hot, table, logical, slots, mapped, lru, states, capacity, union,
        stats, physical, stride, requests, host_table, host_size, counts, src, dst,
        copies, device_table, device_size, num_valid_rows,
    ):
        # Core passes a live device scalar. The private ABI masks padding by
        # negative request ID, including when the valid length changes on replay.
        if num_valid_rows is not None:
            invalid = self._rows[:requests.shape[0]] >= num_valid_rows
            requests = requests.masked_fill(invalid, -1)
        self._resolve(
            host, hot, table, logical, slots, mapped, lru, states, capacity, union,
            stats=stats, attention_indices=physical, attention_block_stride=stride,
            request_ids=requests, host_block_table=host_table, host_block_size=host_size,
            valid_counts=counts, swap_host_physical_rows=src, swap_device_physical_rows=dst,
            swap_counts=copies, device_block_table=device_table, device_block_size=device_size,
        )


def build_index_group(build, cfg, width, *args, **kwargs):
    """Use Core normally. Only retry a rejected, independently validated geometry."""
    try:
        return build(cfg, *args, **kwargs)
    except ValueError as exc:
        if "shared memory per block" not in str(exc) or not optional_custom_ops_allowed():
            raise

    from vllm.v1.hisparse import runtime as core

    from .qwen4_hisparse import select_hisparse_ops

    config = core.ResolvedHiSparseConfig.from_vllm_config(cfg, width)
    device = kwargs["device"]
    capacity = config.device_buffer_size
    rows, remainder = divmod(config.max_union_rows, width)
    if remainder or device.type != "cuda":
        raise ValueError("Unexpected HiSparse residency geometry")
    with _lock:
        resolve, gather = select_hisparse_ops(device, capacity, width, rows)
        if resolve is torch.ops._C_cache_ops.hisparse_resolve_residency:
            return build(cfg, *args, **kwargs)
        # Core 0.36 checks the Core kernel before calling backend.create_cache_ops.
        # Substitute the validated launch decision once, only for this construction.
        original = core._check_residency_shared_memory
        owner = get_ident()
        admitted = False

        def check(device, config):
            nonlocal admitted
            if (get_ident() != owner or admitted or device != target or config != expected):
                return original(device, config)
            admitted = True

        target, expected = device, config
        core._check_residency_shared_memory = check
        try:
            group = build(cfg, *args, **kwargs)
        finally:
            core._check_residency_shared_memory = original
        runtime = group.cache(0).runtime
        if (not admitted or runtime.device != device or runtime.hot_buffer_stride != capacity
                or runtime.max_union_rows != config.max_union_rows or runtime.cache_ops is not None):
            raise RuntimeError("HiSparse cache owner changed during construction")

        create = runtime.backend.create_cache_ops
        backend = copy(runtime.backend)
        backend.create_cache_ops = lambda rt: _WideCacheOps(create(rt), resolve, gather, rt)
        runtime.backend = backend
        return group
