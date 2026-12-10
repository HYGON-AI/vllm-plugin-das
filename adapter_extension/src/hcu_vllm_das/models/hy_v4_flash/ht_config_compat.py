# SPDX-License-Identifier: Apache-2.0
"""Bind HT producer admission through the active Core033 configuration path.

The breakable-graph decision receives the complete VllmConfig before Core sets
splitting ops. Only an explicitly admitted producer may restore PIECEWISE after
Core disables HT capture; dynamic MoE dispatch stays outside captured segments.
"""

import ast
from functools import wraps
import hashlib
import inspect
import os
from threading import RLock
import textwrap

from . import ht_prefill_graph as admission


_BREAKABLE_ABI = 'de963d5cdeeaa92ec4df73c1591dc54e9ae77de531a809a27598c780726cb23b'
_lock = RLock()
_state = None


def _check_breakable_abi(function):
    if (function.__module__ != 'vllm.config.vllm'
            or hasattr(function, '__wrapped__')
            or tuple(inspect.signature(function).parameters) != ('self',)):
        raise RuntimeError('HT config decision has a foreign owner or incompatible ABI')
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if digest != _BREAKABLE_ABI:
        raise RuntimeError('HT reviewed Core breakable-graph decision changed')


def _methods(original_decision, original_split, piecewise):
    @wraps(original_decision)
    def decision(self):
        check_health()
        enabled = original_decision(self)
        if enabled or os.environ.get('VLLM_USE_BREAKABLE_CUDAGRAPH') != '0':
            raise ValueError('HT PIECEWISE trial requires explicit breakable graphs off')
        admission.bind_config(self)
        return enabled

    @wraps(original_split)
    def splitting(self, all2all_backend, data_parallel_size=1):
        check_health()
        selected = admission.prepare_splitting(
            self, all2all_backend, data_parallel_size, original_split)
        result = original_split(self, all2all_backend, data_parallel_size)
        if selected:
            admission.finish_splitting(self, piecewise)
        return result

    return decision, splitting


def check_health():
    if _state is None:
        raise RuntimeError('HT active config compatibility is not installed')
    pid, config_cls, compilation_cls, decision, splitting = _state
    if (pid != os.getpid() or os.environ.get(admission.FLAG) != '1'
            or config_cls._maybe_enable_breakable_cudagraph is not decision
            or compilation_cls.set_splitting_ops_for_v1 is not splitting):
        raise RuntimeError('HT active config ownership changed; restart the process')
    return {'installed': True, 'pid': pid, 'active_adapter_path': True,
            'gpu_execution_qualified': False}


def install_compat():
    global _state
    if os.environ.get(admission.FLAG) != '1':
        return False
    with _lock:
        if _state is not None:
            check_health()
            return False
        from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig

        decision = VllmConfig._maybe_enable_breakable_cudagraph
        splitting = CompilationConfig.set_splitting_ops_for_v1
        _check_breakable_abi(decision)
        if hasattr(splitting, '__wrapped__'):
            raise RuntimeError('HT refuses a previously wrapped Core splitting callback')
        admission._check_split_abi(splitting)
        wrappers = _methods(decision, splitting, CUDAGraphMode.PIECEWISE)
        try:
            VllmConfig._maybe_enable_breakable_cudagraph = wrappers[0]
            CompilationConfig.set_splitting_ops_for_v1 = wrappers[1]
            _state = os.getpid(), VllmConfig, CompilationConfig, *wrappers
            check_health()
        except BaseException:
            if VllmConfig._maybe_enable_breakable_cudagraph is wrappers[0]:
                VllmConfig._maybe_enable_breakable_cudagraph = decision
            if CompilationConfig.set_splitting_ops_for_v1 is wrappers[1]:
                CompilationConfig.set_splitting_ops_for_v1 = splitting
            _state = None
            raise
        return True
