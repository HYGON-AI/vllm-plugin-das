# SPDX-License-Identifier: Apache-2.0
"""Identify the vLLM per-token INT8 quantizer used by V4.1 projections."""
import hashlib
import inspect

QUANT_SOURCE = '195d8e863eb49e6ba2e59f6f822845a956a722f12a7a3b185c279a84d6b1f2ab'


def source_matches(fn, digest):
    if not inspect.isfunction(fn) or hasattr(fn, '__wrapped__'):
        return False
    try:
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == digest
    except (OSError, TypeError):
        return False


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
