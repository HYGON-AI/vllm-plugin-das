# SPDX-License-Identifier: Apache-2.0
"""Process- and device-local AITER MoE plan reuse across quantization formats."""

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from types import MappingProxyType
from typing import Any


def _flat_config(vendor):
    values = getattr(vendor, "config", None)
    return isinstance(values, dict) and all(
        isinstance(k, str) and type(v) in (str, int, float, bool, type(None))
        for k, v in values.items()
    )


@dataclass(frozen=True)
class _ReadOnlyConfig:
    quant_type: Any
    solution_type: Any
    dtype: Any
    need_shuffle: bool
    need_shuffle_scale: bool
    config: MappingProxyType


class _Unshareable(Exception):
    """Return an unfamiliar vendor layout without placing it in the LRU."""


@lru_cache(maxsize=512)
def _cached_plan(pid, device, query, resolve, *args, **kwargs):
    # Only module-level resolvers and immutable query arguments belong here.
    # Never retain an expert, its tensors or its per-layer PreparedWeights.
    if resolve is None:
        # Raw INT8 consumers check native dicts and distinguish a vendor miss
        # from a layout rejection. Preserve that ABI and the original plan.
        result = query(*args, **kwargs)
        found, vendor = result
        if not found:
            # Some releases return an empty config object on a miss.
            # The fallback needs only the status, never the placeholder.
            return False, None
        if _flat_config(vendor):
            return result
        raise _Unshareable(result)

    plan = resolve(query, *args)
    vendor = getattr(plan, "vendor_config", plan)
    if not _flat_config(vendor):
        raise _Unshareable(plan)
    frozen = _ReadOnlyConfig(
        vendor.quant_type, vendor.solution_type, getattr(vendor, "dtype", None),
        vendor.need_shuffle, vendor.need_shuffle_scale, MappingProxyType(dict(vendor.config)),
    )
    return replace(plan, vendor_config=frozen) if vendor is not plan else frozen


def shared_plan(query, resolve, *args, device=None, **kwargs):
    """Share selection metadata, never weights or outputs. None keeps the native ABI."""
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        device = device.index
    if device is None and torch.cuda.is_initialized():
        device = torch.cuda.current_device()
    if resolve is not None and kwargs:
        raise TypeError("Resolved AITER plans require positional policy arguments")
    try:
        return _cached_plan(os.getpid(), device, query, resolve, *args, **kwargs)
    except _Unshareable as exc:
        return exc.args[0]
