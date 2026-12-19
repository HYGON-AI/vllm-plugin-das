# SPDX-License-Identifier: Apache-2.0
"""Route qualified PA512 decode without requiring G1's legacy ABI patch."""
from types import ModuleType
from ._common import load_exact_module

TARGET_MODULE = 'vllm_hcu.v1.attention.backends.fa_utils'
PATCH_ID = 'worker.op_opt.qwen_pa_decode_route'
TARGETS = (TARGET_MODULE + '._run_stride_aware_paged_attention',)
_MARKER = '_hcu_independent_pa_decode_route'


def apply_to_module(module: ModuleType) -> bool:
    from vllm_hcu.ops.qwen_pa_decode import enabled, install_standalone_route
    if not enabled():
        return False
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    install_standalone_route(target)
    setattr(target, _MARKER, True)
    return True
