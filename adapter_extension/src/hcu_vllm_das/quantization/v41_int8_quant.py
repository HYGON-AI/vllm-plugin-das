# SPDX-License-Identifier: Apache-2.0
"""Reviewed vLLM INT8 functions used by V4.1 projections."""
import hashlib
import inspect

QUANT_SOURCE = '195d8e863eb49e6ba2e59f6f822845a956a722f12a7a3b185c279a84d6b1f2ab'
LINEAR_APPLY_SOURCE = 'f2267a9c76789466651134de4df7a8ec75fb0928c0b8780c82443c07f62abe73'
SCHEME_APPLY_SOURCE = '7560e8139c47af3606304a13dd4aee4aaa5ec8f9a7a7f050d73e8001c575ec5f'
KERNEL_APPLY_SOURCE = 'c825e9cc457413d572e4bcffafd50d3256026d36e3ab83208947e7337371b0eb'
KERNEL_PARAMS_SOURCE = '748b270e83d959bdd74167e048c8df573806f6928930061aa08c06d1ab5489e1'
INT8_IMPL_SOURCE = '90fac41461e287ff9da855adc7408073d459bc729ac5f0a8dd3e99413592b940'


def source_matches(fn, digest):
    if not inspect.isfunction(fn) or hasattr(fn, '__wrapped__'):
        return False
    try:
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == digest
    except (OSError, TypeError):
        return False


def reviewed_function(fn, digest):
    # Save only an unmodified implementation. A first import may follow a
    # class-level patch, including a wrapper decorated with functools.wraps.
    return fn if source_matches(fn, digest) else None


def declared_method(cls, name, implementation=None):
    """Check the defining class before remembering an inherited method."""
    for base in getattr(cls, '__mro__', ()):
        if name not in vars(base):
            continue
        fn = vars(base)[name]
        if (inspect.isfunction(fn) and not hasattr(fn, '__wrapped__')
                and fn.__globals__.get('__name__') == base.__module__
                and fn.__code__.co_qualname == f'{base.__qualname__}.{implementation or name}'):
            return fn
        break
    return None


def native_quant(ops):
    # Only the adapter can identify its own wrapper. An unrelated decorator
    # can use functools.wraps while changing the codes or the scale.
    quant = getattr(ops, 'scaled_int8_quant', None)
    if hasattr(quant, '__wrapped__'):
        try:
            from hcu_adapter.bridges.vllm_input_quant_int8_lightop import native_quant_binding
        except ImportError:
            return quant
        return native_quant_binding(ops)
    return quant
