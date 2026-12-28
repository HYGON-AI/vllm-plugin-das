# SPDX-License-Identifier: Apache-2.0
"""Config-driven DTK INT8 selection for Core 0.36 compressed tensors.

The 0.36 INT8 oracle has no OOT slot. Keep selection local to the CT
consumer. Core owns weight loading, quant config, routing and finalization.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import os
from typing import Callable

from hcu_adapter.infra import hcu_env, registry


@dataclass(frozen=True)
class Backend:
    value: str
    experts_cls: type
    convert: Callable
    pid: int


_backend: Backend | None = None
_bindings = ()


def get_int8_moe_backend(name):
    backend = _backend
    if backend is None or backend.pid != os.getpid() or backend.value != name:
        return None
    if any(getattr(module, attr, None) is not fn for module, attr, fn in _bindings):
        raise RuntimeError("HCU INT8 selection owner changed")
    return backend


def require_current_int8_moe_backend(backend):
    if get_int8_moe_backend(backend.value) is not backend:
        raise ValueError("INT8 backend is not active in this process")


def register_int8_moe_backend(name, experts_cls, convert):
    global _backend, _bindings
    from vllm.model_executor.layers.fused_moe.oracle import int8 as oracle
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8 as ct,
    )

    if name != "aiter" or get_int8_moe_backend(name) is not None:
        raise ValueError("Unexpected or duplicate HCU INT8 backend")
    backend = Backend(name, experts_cls, convert, os.getpid())
    if _bindings:
        # A fork inherits the wrappers but must publish its own provider.
        if any(getattr(owner, attr, None) is not fn for owner, attr, fn in _bindings):
            raise RuntimeError("Foreign INT8 consumer after fork")
        _backend = backend
        return backend

    select = oracle.select_int8_moe_backend
    pack = oracle.convert_to_int8_moe_kernel_format
    if (ct.select_int8_moe_backend is not select
            or ct.convert_to_int8_moe_kernel_format is not pack):
        raise RuntimeError("Foreign CT INT8 selector or converter")
    if oracle.Int8MoEKernelOracle.oot_backend is not None:
        raise RuntimeError("Re-evaluate the official INT8 OOT hook before binding")

    @wraps(select)
    def choose(config, weight_key=oracle.kInt8StaticChannelSym,
               activation_key=oracle.kInt8DynamicTokenSym):
        if config.moe_backend != "aiter" or not hcu_env.vllm_custom_ops_allowed():
            return select(config, weight_key, activation_key)
        source = oracle.Int8MoEKernelOracle.maybe_skip_for_requantization_source()
        if source is not None:
            return source
        active = get_int8_moe_backend("aiter")
        if active is None:
            raise RuntimeError("HCU AITER INT8 must activate in the worker")
        cls = active.experts_cls
        supported, reason = cls.is_supported_config(
            cls, config, weight_key, activation_key, config.activation_format,
        )
        if not supported:
            raise ValueError(f"Unsupported HCU AITER INT8 config: {reason}")
        return active, cls

    @wraps(pack)
    def convert_weights(int8_backend, w13, w2, layer=None, w13_scale=None):
        if not isinstance(int8_backend, Backend):
            return pack(int8_backend, w13, w2, layer, w13_scale)
        require_current_int8_moe_backend(int8_backend)
        return int8_backend.convert(w13=w13, w2=w2, layer=layer, w13_scale=w13_scale)

    _bindings = (
        (ct, select.__name__, choose),
        (ct, pack.__name__, convert_weights),
    )
    for owner, attr, replacement in _bindings:
        registry.replace(owner, attr, replacement, namespace="hcu_int8_moe",
                         expected=getattr(oracle, attr))
    _backend = backend
    return backend
