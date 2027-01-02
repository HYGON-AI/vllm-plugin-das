# SPDX-License-Identifier: Apache-2.0
"""Process- and device-local AITER MoE plan reuse across quantization formats."""

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite
from types import MappingProxyType
from typing import Any, NamedTuple


def require_local_aiter():
    """Check explicit providers before allocating or reordering expert weights."""
    from hcu_vllm_das.environment import optional_custom_ops_allowed

    if not optional_custom_ops_allowed():
        raise ValueError(
            "Local AITER MoE is disabled by VLLM_HCU_USE_CUSTOM_OPS=0. "
            "Select a Core backend supported by the checkpoint."
        )


def resolve_gemm1_limit(config, *layers):
    """Translate Core's optional SwiGLU clamp once, before preparing weights."""
    limit = getattr(config, "swiglu_limit", None)
    for owner in (config, *layers):
        value = getattr(owner, "swiglu_limit", None)
        if value is not None and (type(value) not in (int, float) or not 0 < value
                                  or not isfinite(value)):
            raise ValueError("AITER swiglu_limit must be positive and finite")
        if value != limit:
            raise ValueError("AITER swiglu_limit differs between layer and MoE")
    return float(limit) if limit is not None else None


class PackedActivation(NamedTuple):
    """Arguments for AITER on split [gate | up] expert weights."""

    name: str
    alpha: float | None
    limit: float | None

    @property
    def plain_silu(self):
        return self.name == "silu" and self.alpha is None and self.limit is None


def packed_activation(owner, *, allow_uninterleaved=False):
    """Keep the position of the clamp, including a provider-owned default."""
    activation = getattr(owner, "activation", "silu")
    name = getattr(activation, "value", activation)
    alpha = getattr(owner, "swiglu_alpha", None)
    beta = getattr(owner, "swiglu_beta", None)
    limit = resolve_gemm1_limit(owner)
    if name in ("silu", "swiglustep") and alpha is None and beta is None:
        return PackedActivation(name, None, limit)
    # AITER swigluoai reads alternating pairs. Its silu + alpha ABI consumes
    # split columns and adds 1 to the up branch.
    if (allow_uninterleaved and name == "swigluoai_uninterleave" and limit is not None
            and type(alpha) in (int, float) and isfinite(alpha) and alpha > 0
            and type(beta) in (int, float) and beta == 1):
        return PackedActivation("silu", float(alpha), limit)
    raise ValueError("Unsupported packed AITER activation or alpha/beta overrides")


def _flat_config(vendor):
    values = getattr(vendor, "config", None)
    return isinstance(values, dict) and all(
        type(k) is str and type(v) in (str, int, float, bool, type(None))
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


@dataclass(frozen=True, slots=True)
class _NativeConfig:
    """Keep only the six native ABI fields, never the vendor object."""

    quant_type: Any
    solution_type: Any
    dtype: Any
    need_shuffle: bool
    need_shuffle_scale: bool
    _values: MappingProxyType

    @property
    def config(self):
        # AITER's INT8 consumers require a dict. Isolate even in-place writes
        # from subsequent calls and from the resident TP layout.
        return self._values.copy()


def _lookup(pid, device, query, resolve, *args, **kwargs):
    if resolve is None:
        result = query(*args, **kwargs)
        found, vendor = result
        if not found:
            return False, None
        if not _flat_config(vendor):
            raise _Unshareable(result)
        import torch

        fields = (getattr(vendor, "quant_type", None), getattr(vendor, "solution_type", None),
                  getattr(vendor, "dtype", None), getattr(vendor, "need_shuffle", None),
                  getattr(vendor, "need_shuffle_scale", None))
        if any(type(v) not in (str, int, bool, torch.dtype, type(None)) for v in fields):
            raise _Unshareable(result)
        return True, _NativeConfig(*fields, MappingProxyType(dict(vendor.config)))

    plan = resolve(query, *args)
    vendor = getattr(plan, "vendor_config", plan)
    if not _flat_config(vendor):
        raise _Unshareable(plan)
    frozen = _ReadOnlyConfig(
        vendor.quant_type, vendor.solution_type, getattr(vendor, "dtype", None),
        vendor.need_shuffle, vendor.need_shuffle_scale, MappingProxyType(dict(vendor.config)),
    )
    return replace(plan, vendor_config=frozen) if vendor is not plan else frozen


# Independent eviction domains prevent one quantization's prefill shapes
# from evicting every decode plan of another in a mixed checkpoint.
_CACHES = {family: lru_cache(maxsize=512)(_lookup) for family in ("int8", "w4a8", "fp8")}


def shared_plan(query, resolve, *args, device=None, family="int8", **kwargs):
    """Share selection metadata, never weights or outputs. None keeps the native ABI."""
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        device = device.index
    if device is None and torch.cuda.is_initialized():
        device = torch.cuda.current_device()
    if (resolve is None) != (family == "int8"):
        raise ValueError("Choose the AITER plan family matching the resolver")
    if resolve is not None and kwargs:
        raise TypeError("Resolved AITER plans require positional policy arguments")
    try:
        return _CACHES[family](os.getpid(), device, query, resolve, *args, **kwargs)
    except _Unshareable as exc:
        return exc.args[0]
