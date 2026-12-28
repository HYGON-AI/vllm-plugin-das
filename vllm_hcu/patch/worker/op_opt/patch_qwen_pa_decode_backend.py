# SPDX-License-Identifier: Apache-2.0
"""Set the qualified PA unit-scale scope without the Vivo bootstrap."""
from types import ModuleType

from ._common import load_exact_module

TARGET_MODULE = 'vllm_hcu.v1.attention.backends.flash_attn'
PATCH_ID = 'worker.op_opt.qwen_pa_decode_backend'
TARGETS = (TARGET_MODULE + '.FlashAttentionImpl.forward',)
_MARKER = '_hcu_independent_pa_decode_backend'


def apply_to_module(module: ModuleType) -> bool:
    from vllm_hcu.ops.qwen_pa_decode import enabled, install_backend
    if not enabled():
        return False
    backend = load_exact_module(TARGET_MODULE, module)
    if getattr(backend, _MARKER, False):
        return False
    install_backend(backend)
    setattr(backend, _MARKER, True)
    return True
