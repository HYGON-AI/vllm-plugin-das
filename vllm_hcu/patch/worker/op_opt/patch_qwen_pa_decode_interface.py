# SPDX-License-Identifier: Apache-2.0
"""Arm the guarded native PA wrapper without Attention/MoE/ROI assets."""
import os
from types import ModuleType

from ._common import load_exact_module

TARGET_MODULE = 'flash_attn.flash_attn_interface'
PATCH_ID = 'worker.op_opt.qwen_pa_decode_interface'
TARGETS = ('flash_attn_2_cuda.paged_attention',)
_MARKER = '_hcu_independent_pa_decode_interface'


def apply_to_module(module: ModuleType) -> bool:
    if os.environ.get('VLLM_HCU_QWEN_PA_DECODE', '0') != '1':
        return False
    interface = load_exact_module(TARGET_MODULE, module)
    if getattr(interface, _MARKER, False):
        return False
    from vllm_hcu.ops.qwen_pa_decode import install_interface
    install_interface()
    setattr(interface, _MARKER, True)
    return True
