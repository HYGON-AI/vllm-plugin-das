# SPDX-License-Identifier: Apache-2.0
"""Admission for INT8 consumers whose native execution would be bypassed."""
from functools import lru_cache
from inspect import getclosurevars
from types import FunctionType, MethodType

import torch
from vllm.model_executor.kernels.linear.scaled_mm import triton as scaled_mm_triton
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonInt8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)

from ..adapter_api import adapter_module_name, optional_adapter_module
from ..dsv41.humming_projections import _Projection, eligible_batch
from . import v41_int8_quant as sources
from .v41_int8_quant import declared_method, native_quant, reviewed_function, source_matches

# Check the reviewed source once, before any tracing. Read the live Triton
# binding on every admission, even when the model already passed preflight.
_QUANT = reviewed_function(native_quant(scaled_mm_triton.ops), sources.QUANT_SOURCE)
_MODULE_CALL = declared_method(torch.nn.Module, '__call__', '_wrapped_call_impl')
_CALL_IMPL = declared_method(torch.nn.Module, '_call_impl')
_HCU_LINEAR = getattr(optional_adapter_module(adapter_module_name('dsv41_int8_linear')),
                      'HcuDSV41Int8LinearMethod', None)
_HCU_APPLY = getattr(_HCU_LINEAR, '_hcu_wq_b_int8_apply_v1', None)
_PROJECTION_APPLY = declared_method(_Projection, 'apply')
_PROJECTION_RUN = declared_method(_Projection, '_run')
_LINEAR_APPLY = reviewed_function(
    CompressedTensorsLinearMethod.apply,
    sources.LINEAR_APPLY_SOURCE,
)
_SCHEME_APPLY = reviewed_function(
    CompressedTensorsW8A8Int8.apply_weights,
    sources.SCHEME_APPLY_SOURCE,
)
_KERNEL_APPLY = reviewed_function(
    TritonInt8ScaledMMLinearKernel.apply_weights,
    sources.KERNEL_APPLY_SOURCE,
)
_KERNEL_PARAMS = reviewed_function(
    TritonInt8ScaledMMLinearKernel._get_layer_params,
    sources.KERNEL_PARAMS_SOURCE,
)
_CHANNEL_PARAMS = ('weight', 'weight_scale', 'input_scale', 'input_zero_point', 'azp_adj')


# Only Markov bypasses the scaled-MM op itself. WO-B still calls it.
_INT8_OP = getattr(torch.ops.vllm, 'int8_scaled_mm_func', None)
if (not isinstance(_INT8_OP, torch._ops.OpOverloadPacket)
        or str(_INT8_OP) != 'vllm.int8_scaled_mm_func'):
    _INT8_OP = None
_INT8_IMPL = reviewed_function(
    getattr(scaled_mm_triton, '_int8_scaled_mm_func', None),
    sources.INT8_IMPL_SOURCE,
)
_HCU_BRIDGE = 'hcu_adapter.bridges.vllm_scaled_mm'
_TRITON_SOURCE = '265db419551558ac5e50b310dea0dee6f04c70aca7681242296f7e857b4c0e9d'


@lru_cache(maxsize=2)
def _reviewed_scaled_mm(fn):
    if source_matches(fn, _TRITON_SOURCE):
        return True
    # The adapter can install its bridge after this module was imported.
    # Validate its fallback too, so a wrapped provider cannot inherit trust.
    if (fn.__module__ != _HCU_BRIDGE
            or not source_matches(fn, '9b8e12debb88eb0d1c8b2f65c27d086d4054f2cd3fa5e4e0bfcefd66248e8423')):
        return False
    return source_matches(getclosurevars(fn).nonlocals.get('original'), _TRITON_SOURCE)


def native_scaled_mm():
    fn = getattr(scaled_mm_triton, 'triton_scaled_mm', None)
    if (_INT8_IMPL is None
            or getattr(scaled_mm_triton, '_int8_scaled_mm_func', None) is not _INT8_IMPL
            or _INT8_OP is None
            or getattr(torch.ops.vllm, 'int8_scaled_mm_func', None) is not _INT8_OP
            or not isinstance(fn, FunctionType) or not _reviewed_scaled_mm(fn)):
        return None
    if fn.__module__ == _HCU_BRIDGE:
        marker = getattr(scaled_mm_triton, '_hcu_lightop_scaled_mm', None)
        query = getattr(fn, '_hcu_markov_uses_lt', None)
        if (not isinstance(marker, tuple) or not marker or marker[0] is not fn
                or not callable(query) or query is not fn.__globals__.get('_markov_uses_lt')):
            return None
    return fn


def markov_scales_first(rows, device):
    """Resolve the active W2 epilogue after computing base logits on this stream."""
    provider = native_scaled_mm()
    if provider is None:
        return None
    if provider.__module__ == _HCU_BRIDGE:
        return provider._hcu_markov_uses_lt(rows, device)
    return False


def bound_method_matches(owner, name, expected) -> bool:
    method = getattr(owner, name, None)
    return (expected is not None and isinstance(method, MethodType)
            and method.__self__ is owner and method.__func__ is expected)


def original_method(owner, name, expected) -> bool:
    # Track instance overrides separately for compiled methods rebound to a
    # different object but still referencing the same Python function.
    return name not in owner.__dict__ and bound_method_matches(owner, name, expected)


def native_module_call(layer) -> bool:
    # nn.Module can run a compiled wrapper or an overridden call entry point
    # even when forward is unchanged and no hooks have been registered.
    return (
        _MODULE_CALL is not None and type(layer).__call__ is _MODULE_CALL
        and getattr(layer, '_compiled_call_impl', None) is None
        and original_method(layer, '_call_impl', _CALL_IMPL)
        # Dynamo may skip guards on empty hook attributes. Explicit lengths
        # on the instance dictionaries track hooks registered after tracing.
        and len(layer.__dict__['_forward_hooks']) == 0
        and len(layer.__dict__['_forward_pre_hooks']) == 0
        and len(torch.nn.modules.module._global_forward_hooks) == 0
        and len(torch.nn.modules.module._global_forward_pre_hooks) == 0
    )


def _native_wo_b_fallback(layer, method, rows):
    # Only the owned WO-B wrapper can delegate to the reviewed HCU method.
    # An arbitrary apply override must still see the ordinary BF16 output.
    apply = getattr(method, 'apply', None)
    if not isinstance(apply, MethodType) or apply.__func__ is not _PROJECTION_APPLY:
        return False
    op = apply.__self__
    return (
        type(op) is _Projection and op.name == 'wo_b' and op.layer is layer
        and original_method(op, '_run', _PROJECTION_RUN)
        and _HCU_APPLY is not None and getattr(type(method), 'apply', None) is _HCU_APPLY
        and isinstance(op.original, MethodType) and op.original.__self__ is method
        and op.original.__func__ is _HCU_APPLY
        and (torch.compiler.is_compiling() or not eligible_batch('wo_b', rows, op.pages()))
    )


def native_channel_int8_consumer(layer, *, allow_hcu_linear=False, wo_b_rows=None) -> bool:
    method = getattr(layer, 'quant_method', None)
    if type(method) is CompressedTensorsLinearMethod:
        expected = _LINEAR_APPLY
    elif allow_hcu_linear and type(method) is _HCU_LINEAR:
        # The HCU implementation delegates ordinary nonempty inputs to CT.
        if _LINEAR_APPLY is None or CompressedTensorsLinearMethod.apply is not _LINEAR_APPLY:
            return False
        expected = _HCU_APPLY
    else:
        return False

    scheme = getattr(layer, 'scheme', None)
    kernel = getattr(scheme, 'kernel', None)
    # The native implementation looks up all five tensors by name. A custom
    # mapping can select different values even when apply_weights is unchanged.
    names = getattr(kernel, 'layer_param_names', None)
    return (
        _QUANT is not None and native_quant(scaled_mm_triton.ops) is _QUANT
        and (original_method(method, 'apply', expected)
             or (wo_b_rows is not None and type(method) is _HCU_LINEAR
                 and _native_wo_b_fallback(layer, method, wo_b_rows)))
        and type(scheme) is CompressedTensorsW8A8Int8
        and original_method(scheme, 'apply_weights', _SCHEME_APPLY)
        and getattr(scheme, 'strategy', None) == 'channel'
        and not getattr(scheme, 'is_static_input_scheme', True)
        and getattr(scheme, 'input_symmetric', False)
        and type(kernel) is TritonInt8ScaledMMLinearKernel
        and original_method(kernel, 'apply_weights', _KERNEL_APPLY)
        and original_method(kernel, '_get_layer_params', _KERNEL_PARAMS)
        and type(names) in (list, tuple) and tuple(names) == _CHANNEL_PARAMS
        and getattr(layer, 'input_scale', None) is None
        and getattr(layer, 'input_zero_point', None) is None
        and getattr(layer, 'azp_adj', None) is None
    )
