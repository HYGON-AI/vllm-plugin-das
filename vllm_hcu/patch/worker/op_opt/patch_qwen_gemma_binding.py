# SPDX-License-Identifier: Apache-2.0
"""Bind Gemma operands through the existing worker import coordinator."""
import functools
import os
from types import ModuleType

from ._common import load_exact_module, require_class
from vllm_hcu.platforms import envs as henvs

TARGET_MODULE = 'vllm.model_executor.models.qwen3_5'
PATCH_ID = 'worker.op_opt.qwen_gemma_operand_binding'
TARGETS = (TARGET_MODULE + '.Qwen3_5MoeForConditionalGeneration.__init__',)
_MARKER = '_hcu_independent_gemma_binding'


def apply_to_module(module: ModuleType) -> bool:
    if (not henvs.optional_custom_op_enabled(henvs.VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM)
            or not henvs.custom_quantization_gemm_enabled()
            or not (henvs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT or henvs.VLLM_HCU_USE_FUSED_RMS_QUANT)
            or os.environ.get('VLLM_HCU_GEMMA_NORM_QUANT', '0') != '1'
            or os.environ.get('VLLM_HCU_GEMMA_NORM_QUANT_COMPILE', '0') != '1'):
        return False
    qwen = load_exact_module(TARGET_MODULE, module)
    cls = require_class(qwen, 'Qwen3_5MoeForConditionalGeneration', TARGETS[0].rsplit('.', 1)[0])
    original = cls.__init__
    if getattr(original, _MARKER, False):
        return False

    @functools.wraps(original)
    def initialize(model, *args, **kwargs):
        original(model, *args, **kwargs)
        from vllm_hcu.ops.gemma_norm_quant import bind_model, fusion_enabled
        if fusion_enabled(compiled=True):
            bind_model(model)

    setattr(initialize, _MARKER, True)
    cls.__init__ = initialize
    return True
