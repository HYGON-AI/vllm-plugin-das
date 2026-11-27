# SPDX-License-Identifier: Apache-2.0
"""Residency-aware startup checks scoped to a validated HiSparse config.

GPU allocation sizes are untouched. Both wheel entry points retain their exact
memory calculations and null-block reserve; only the full-context residency
assumption changes inside their capacity-check call.
"""
import functools
import inspect
import os
from contextvars import ContextVar

from ._common import load_exact_module, require_callable

TARGET_MODULE = 'vllm.v1.core.kv_cache_utils'
PATCH_ID = 'platform.framework_opt.hisparse_capacity'
TARGETS = (f'{TARGET_MODULE}.check_enough_kv_cache_memory',
           f'{TARGET_MODULE}.get_kv_cache_configs')
_MARKER = '_hcu_hisparse_capacity'
_CONTEXT = ContextVar('hcu_hisparse_capacity', default=None)


def apply_to_module(module=None):
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    check = require_callable(target, '_check_enough_kv_cache_memory', TARGET_MODULE)
    entries = [(name, require_callable(target, name, TARGET_MODULE)) for name in
               ('check_enough_kv_cache_memory', 'get_kv_cache_configs')]

    @functools.wraps(check)
    def resident_check(available_memory, get_needed_memory, max_model_len, estimate_max_model_len):
        # The legacy opt-in module is imported but not registered by this
        # wheel's core dispatcher. Honor its explicit benchmark/startup switch
        # here as well, without changing allocation or scheduler admission.
        if (os.environ.get('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK') == '1'
                and os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') != '1'):
            return None
        context = _CONTEXT.get()
        if context is None:
            return check(available_memory, get_needed_memory, max_model_len, estimate_max_model_len)
        from vllm_hcu.hisparse.capacity import check_residency_capacity
        options = context
        check_residency_capacity(gpu_bytes=available_memory,
            full_context_bytes=get_needed_memory(), host_bytes=int(float(options['host_pool_gib']) * 2**30),
            max_model_len=max_model_len,
            resident_working_set_tokens=options['resident_working_set_tokens'],
            estimate_gpu_max_len=estimate_max_model_len)

    def wrap_entry(name, original):
        signature = inspect.signature(original)

        @functools.wraps(original)
        def entry(*args, **kwargs):
            from vllm_hcu.hisparse.alignment import enabled
            if enabled():
                return original(*args, **kwargs)
            from vllm_hcu.hisparse.capacity import reclaim_enabled, reclaim_options, check_sparse_specs
            if not reclaim_enabled():
                return original(*args, **kwargs)
            arguments = signature.bind(*args, **kwargs).arguments
            options = reclaim_options(arguments['vllm_config'])
            specs = arguments['kv_cache_spec' if name == 'check_enough_kv_cache_memory' else 'kv_cache_specs']
            for worker_specs in ([specs] if isinstance(specs, dict) else specs):
                check_sparse_specs(worker_specs)
            token = _CONTEXT.set(options)
            try:
                return original(*args, **kwargs)
            finally:
                _CONTEXT.reset(token)
        return entry

    target._check_enough_kv_cache_memory = resident_check
    for name, original in entries:
        setattr(target, name, wrap_entry(name, original))
    setattr(target, _MARKER, True)
    return True


apply = apply_to_module
