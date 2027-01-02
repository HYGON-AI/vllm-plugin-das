# SPDX-License-Identifier: Apache-2.0
"""Admission for INT8 consumers whose native execution would be bypassed."""
from functools import lru_cache
from inspect import getclosurevars
from types import FunctionType, MethodType

import torch
from vllm.model_executor.kernels.linear.int8 import triton as scaled_mm_triton
from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)

from ..adapter_api import adapter_module_name, optional_adapter_module
from . import triton_quant_activation as _triton_qa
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
_LINEAR_APPLY = reviewed_function(
    CompressedTensorsLinearMethod.apply,
    sources.LINEAR_APPLY_SOURCE,
)
_SCHEME_APPLY = reviewed_function(
    CompressedTensorsW8A8Int8.apply_weights,
    sources.SCHEME_APPLY_SOURCE,
)
_KERNEL_APPLY = reviewed_function(
    _triton_qa.native_int8_apply_binding(TritonInt8LinearKernel),
    sources.KERNEL_APPLY_SOURCE,
)
_KERNEL_PARAMS = reviewed_function(
    TritonInt8LinearKernel._get_layer_params,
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
_TRITON_SOURCE = '133288d01423772bbe713c54a582674bfe7a04d1aed1b25e9862ac30f466adc8'


@lru_cache(maxsize=2)
def _reviewed_scaled_mm(fn):
    if source_matches(fn, _TRITON_SOURCE):
        return True
    # The adapter can install its bridge after this module was imported.
    # Validate its fallback too, so a wrapped provider cannot inherit trust.
    if (fn.__module__ != _HCU_BRIDGE
            or not source_matches(fn, '5b24a5e56181d5c2b12d25523994629ae2dbff7e90c381e77f6f3cb0076b750d')):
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


def _native_kernel_apply(kernel) -> bool:
    if _KERNEL_APPLY is None:
        return False
    if original_method(kernel, 'apply_weights', _KERNEL_APPLY):
        return True
    binding = _triton_qa._INT8_APPLY_BINDING
    if (
        binding is not None
        and binding[0] is type(kernel)
        and binding[2] is _KERNEL_APPLY
        and getattr(type(kernel), 'apply_weights', None) is binding[1]
    ):
        return original_method(kernel, 'apply_weights', binding[1])
    return False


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


def native_channel_int8_consumer(layer, *, allow_hcu_linear=False) -> bool:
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
        and original_method(method, 'apply', expected)
        and type(scheme) is CompressedTensorsW8A8Int8
        and original_method(scheme, 'apply_weights', _SCHEME_APPLY)
        and getattr(scheme, 'strategy', None) == 'channel'
        and not getattr(scheme, 'is_static_input_scheme', True)
        and getattr(scheme, 'input_symmetric', False)
        and type(kernel) is TritonInt8LinearKernel
        and getattr(getattr(kernel, 'config', None), 'input_symmetric', False)
        and _native_kernel_apply(kernel)
        and original_method(kernel, '_get_layer_params', _KERNEL_PARAMS)
        and type(names) in (list, tuple) and tuple(names) == _CHANNEL_PARAMS
        and getattr(layer, 'input_scale', None) is None
        and getattr(layer, 'input_zero_point', None) is None
        and getattr(layer, 'azp_adj', None) is None
    )
