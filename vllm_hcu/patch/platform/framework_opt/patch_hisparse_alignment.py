# SPDX-License-Identifier: Apache-2.0
"""Lazy installation of the pinned upstream HiSparse service path."""
import importlib
import functools

from ._common import load_exact_module

TARGET_MODULE = 'vllm.v1.core.kv_cache_utils'
PATCH_ID = 'platform.framework_opt.hisparse_alignment'
TARGETS = (TARGET_MODULE,)

_HOOKS = {
    'vllm.config.attention': 'install_attention_config',
    'vllm.v1.request': 'install_request',
    'vllm.v1.core.single_type_kv_cache_manager': 'install_managers',
    'vllm.v1.core.kv_cache_manager': 'install_manager_factory',
    'vllm.v1.core.sched.scheduler': 'install_scheduler',
    'vllm.v1.engine.core': 'install_engine',
    'vllm.model_executor.layers.attention_layer_base': 'install_attention_layer',
    'vllm.v1.worker.gpu.attn_utils': 'install_attn_utils',
    'vllm.v1.worker.gpu.model_runner': 'install_runner',
    'vllm.v1.worker.gpu.kv_connector': 'install_worker_connector',
    'vllm.v1.worker.gpu.spec_decode.speculator': 'install_draft_marking',
    'vllm_hcu.hisparse.connector_meta': 'install_connector_metadata',
    'vllm.v1.attention.backends.mla.flashmla_sparse': 'install_sparse_backend',
    'vllm.models.kimi_k3.common.dsa_cache': 'install_dsa_cache',
    'vllm.model_executor.layers.attention.mla_attention': 'install_mla_layer',
}


def _callback(name, module):
    from vllm_hcu.hisparse import alignment
    if not alignment.enabled():
        return False
    getattr(alignment, name)(module)
    return True


def apply_to_module(module=None):
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, '_hcu_hisparse_alignment', False):
        return False
    from vllm_hcu.hisparse import alignment
    alignment.install_planning(target)
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
    for name, hook in _HOOKS.items():
        IMPORT_COORDINATOR.register_callback(PATCH_ID + '.' + hook, name,
            functools.partial(_callback, hook), targets=(name,))
    target._hcu_hisparse_alignment = True
    return True


apply = apply_to_module
