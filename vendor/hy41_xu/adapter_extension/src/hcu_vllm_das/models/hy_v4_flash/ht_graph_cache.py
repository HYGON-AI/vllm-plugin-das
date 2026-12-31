# SPDX-License-Identifier: Apache-2.0
"""Guard Core033 HT subgraph cache entries with Inductor's graph fingerprint.

This does not enable HT Graph execution. Its separate admission must exclude
dynamic MoE communication from capture and qualify the complete producer.
"""

import ast
from functools import wraps
import hashlib
import inspect
import os
from threading import RLock
import textwrap


_FIELD = 'hy4_ht_fx_graph_fingerprint_v1'
_FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_HT_PREFILL_GRAPH'
_OPS = frozenset(('vllm::moe_forward', 'vllm::moe_forward_shared'))
_CORE_ABI = {
    'load': '84e568fda74eaf0831077c5dbdd5167215074b602f76eb77409600794686ade3',
    'compile': 'cb7fadd90b59714e3cce1a64527349aae82da22366e4ce056c736c2fa83d3924',
}
_lock = RLock()
_state = None


def _active(manager):
    config = manager.compilation_config
    return (os.environ.get(_FLAG) == '1'
        and getattr(config.mode, 'name', None) == 'VLLM_COMPILE'
        and getattr(config.cudagraph_mode, 'name', None) == 'PIECEWISE'
        and _OPS.issubset(config.splitting_ops or ()))


def _fingerprint(graph, example_inputs):
    from torch._inductor.codecache import BypassFxGraphCache, compiled_fx_graph_hash

    try:
        value, _ = compiled_fx_graph_hash(graph, example_inputs, {}, ())
    except BypassFxGraphCache:
        return None
    if not isinstance(value, str) or not value:
        raise RuntimeError('HT subgraph fingerprint has an incompatible Inductor ABI')
    return value


def _methods(original_load, original_compile):
    @wraps(original_load)
    def load(self, graph, example_inputs, graph_index, compile_range):
        if _active(self):
            fingerprint = _fingerprint(graph, example_inputs)
            key = (compile_range, graph_index, self.compiler.name)
            entry = self.cache.get(key)
            if (fingerprint is None or not isinstance(entry, dict)
                    or entry.get(_FIELD) != fingerprint):
                return None
        return original_load(self, graph, example_inputs, graph_index, compile_range)

    @wraps(original_compile)
    def compile(self, graph, example_inputs, additional_inductor_config,
                compilation_config, compile_range, graph_index=0,
                num_graphs=1, is_encoder=False):
        active = _active(self)
        fingerprint = _fingerprint(graph, example_inputs) if active else None
        key = (compile_range, graph_index, self.compiler.name)
        previous = self.cache.get(key) if active else None
        result = original_compile(self, graph, example_inputs, additional_inductor_config,
            compilation_config, compile_range, graph_index, num_graphs, is_encoder)
        if active:
            entry = self.cache.get(key)
            # Core replaces the entry only when a new artifact handle exists.
            # Never attach a new fingerprint to an untouched legacy handle.
            if isinstance(entry, dict) and entry is not previous:
                if fingerprint is None:
                    entry.pop(_FIELD, None)
                else:
                    entry[_FIELD] = fingerprint
                self.is_cache_updated = True
        return result

    return load, compile


def _check_abi(function, name):
    original = inspect.unwrap(function)
    if original.__module__ != 'vllm.compilation.backends':
        raise RuntimeError('HT compiler cache has a foreign owner: ' + name)
    source = textwrap.dedent(inspect.getsource(original))
    node = ast.parse(source).body[0]
    digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if digest != _CORE_ABI[name]:
        raise RuntimeError('HT compiler cache reviewed Core source changed: ' + name)


def check_health():
    if _state is None:
        raise RuntimeError('HT subgraph cache guard is not installed')
    pid, manager, load, compile = _state
    if pid != os.getpid() or manager.load is not load or manager.compile is not compile:
        raise RuntimeError('HT subgraph cache guard ownership changed; restart worker')
    return {'installed': True, 'cache_fingerprint': 'torch.compiled_fx_graph_hash',
        'legacy_unfingerprinted_entries_rejected': True, 'ht_graph_execution_qualified': False}


def install_compat():
    global _state
    if os.environ.get(_FLAG) != '1':
        return False
    with _lock:
        if _state is not None:
            check_health()
            return False
        from vllm.compilation.backends import CompilerManager

        original_load, original_compile = CompilerManager.load, CompilerManager.compile
        for name, function in (('load', original_load), ('compile', original_compile)):
            _check_abi(function, name)
        load, compile = _methods(original_load, original_compile)
        try:
            CompilerManager.load, CompilerManager.compile = load, compile
            _state = os.getpid(), CompilerManager, load, compile
            check_health()
        except BaseException:
            if CompilerManager.load is load:
                CompilerManager.load = original_load
            if CompilerManager.compile is compile:
                CompilerManager.compile = original_compile
            _state = None
            raise
        return True
