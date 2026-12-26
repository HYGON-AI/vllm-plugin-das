# SPDX-License-Identifier: Apache-2.0
"""Reviewed vLLM INT8 functions used by V4.1 projections."""
import hashlib
import inspect

QUANT_SOURCE = '195d8e863eb49e6ba2e59f6f822845a956a722f12a7a3b185c279a84d6b1f2ab'
LINEAR_APPLY_SOURCE = 'f2267a9c76789466651134de4df7a8ec75fb0928c0b8780c82443c07f62abe73'
SCHEME_APPLY_SOURCE = '13546f78a6bc79fa8d36960cb1423e477fc154594cdb627aecc7f049db01bfc3'
KERNEL_APPLY_SOURCE = 'caa340fd88fb7144b84f375f47ad4b62daa4c6eff3b80d6edcae1bf7c0e02e9e'
KERNEL_PARAMS_SOURCE = 'af53e9fdd83d4006525acb03209e1c771f02bddf22caf0efe6ca5524e1ac70cc'
INT8_IMPL_SOURCE = 'e2c7b3aa5411303823c2f644abe9481a70b86b90cfeead5dcabba7527713976f'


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
