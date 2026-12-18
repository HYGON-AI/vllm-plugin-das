# SPDX-License-Identifier: Apache-2.0
"""Select vLLM's existing gated QK projection on qualified Qwen3.5 HCU layers."""
import functools
import logging
import torch
from vllm_hcu.platforms import envs as henvs
from ._common import require_class, require_exact_signature, load_exact_module

TARGET_MODULE = "vllm.model_executor.models.qwen3_next"
PATCH_ID = "worker.op_opt.qwen35_qk"
TARGETS = (TARGET_MODULE + ".Qwen3NextAttention.__init__",)


def eligible(layer, rope_cls):
    rope = layer.rotary_emb
    return (
        getattr(layer.config, 'model_type', '') == 'qwen3_5_moe_text'
        and type(rope) is rope_cls and not layer.use_fused_qk_norm_rope_gate
        and layer.attn_output_gate and layer.head_dim == 256
        and layer.num_heads == 16 and layer.num_kv_heads == 2
        and layer.q_size == 4096 and layer.kv_size == 512
        and layer.q_norm.variance_epsilon == layer.k_norm.variance_epsilon
        and rope.is_neox_style and rope.rotary_dim == 64 and rope.mrope_interleaved
        and tuple(rope.mrope_section or ()) == (11, 11, 10)
        and rope.dtype == torch.bfloat16
        and layer.q_norm.weight.dtype == layer.k_norm.weight.dtype == torch.bfloat16
        and tuple(layer.q_norm.weight.shape) == tuple(layer.k_norm.weight.shape) == (256,)
    )


def apply_to_module(module):
    if not henvs.VLLM_HCU_QWEN35_QK:
        return False
    target = load_exact_module(TARGET_MODULE, module)
    cls = require_class(target, 'Qwen3NextAttention', TARGET_MODULE)
    rope_cls = require_class(target, 'MRotaryEmbedding', TARGET_MODULE)
    init = cls.__init__
    if getattr(init, '_hcu_qwen35_qk', False):
        return False
    require_exact_signature(cls._project_qkv_gate, '_project_qkv_gate',
                            positional=('self', 'qkv', 'positions'))

    @functools.wraps(init)
    def wrapped(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if eligible(self, rope_cls):
            arch = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),
                           'gcnArchName', '').split(':')[0]
            if arch == 'gfx936':
                self.use_fused_qk_norm_rope_gate = True
                logging.getLogger('vllm.hcu.qk').info('Using vLLM gated D256 MRoPE')

    wrapped._hcu_qwen35_qk = True
    cls.__init__ = wrapped
    return True


def apply(module=None):
    if not henvs.VLLM_HCU_QWEN35_QK:
        return False
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
