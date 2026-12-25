# SPDX-License-Identifier: Apache-2.0
"""Arm the guarded native PA wrapper without Attention/MoE/ROI assets."""
from types import ModuleType

from ._common import load_exact_module

TARGET_MODULE = 'flash_attn.flash_attn_interface'
PATCH_ID = 'worker.op_opt.qwen_pa_decode_interface'
TARGETS = ('flash_attn_2_cuda.paged_attention',)
_MARKER = '_hcu_independent_pa_decode_interface'


def apply_to_module(module: ModuleType) -> bool:
    from vllm_hcu.ops.qwen_pa_decode import enabled, install_interface
    if not enabled():
        return False
    interface = load_exact_module(TARGET_MODULE, module)
    if getattr(interface, _MARKER, False):
        return False
    install_interface()
    setattr(interface, _MARKER, True)
    return True
