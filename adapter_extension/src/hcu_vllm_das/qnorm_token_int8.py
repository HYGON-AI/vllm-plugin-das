# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Owned Channel-INT8 Q/KV RMSNorm + dynamic token-INT8 fusion for Fp4Attention.

Produces bit-identical (qr_int8, qr_scale, kv_bf16) in a single Triton launch,
replacing fused_q_kv_rmsnorm + dynamic_scaled_int8_quant across all 40
attention layers (and sharing (qr_int8, qr_scale) with indexer.wq_b on the 8
indexer layers).
"""
import torch

from .adapter_api import adapter_module, optional_adapter_module
from .environment import fp8_fusions_enabled

_op_disabled = adapter_module('kill_switch').op_disabled


def configure(attention, config):
    """Bind eligible gfx938 W8A8/W4A8 INT8 Fp4Attention layers."""
    if not fp8_fusions_enabled() or _op_disabled('vllm_qkv_norm_int8'):
        return None
    parallel = config.parallel_config
    if (parallel.tensor_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or attention.use_pcp or attention.kv_mxfp8
            or attention.accepts_unnormed_unroped_query
            or attention.q_lora_rank != 1280 or attention.head_dim != 512
            or getattr(attention, '_wq_b_uses_aiter_block_scaled', False)):
        return None
    from .fp4_indexer import Fp4Attention, Fp4Indexer
    if type(attention) is not Fp4Attention:
        return None
    indexer = attention.indexer
    if indexer is not None and type(indexer) is not Fp4Indexer:
        return None
    module = optional_adapter_module('hcu_adapter.kernels.qkv_norm_token_fp8_triton')
    if module is None or not (
            callable(getattr(module, 'supported', None))
            and callable(getattr(module, 'norm_quantize_int8', None))):
        return None
    return module


def try_split(attention, x):
    """Return (qr_int8, qr_scale, kv_bf16) when every consumer matches INT8 ABI."""
    module = getattr(attention, '_hcu_qnorm_token_int8', None)
    if module is None:
        return None
    if not fp8_fusions_enabled() or _op_disabled('vllm_qkv_norm_int8'):
        return None
    if (not isinstance(x, torch.Tensor) or x.ndim != 2
            or not 1 <= x.shape[0] <= 256
            or x.shape[1] != attention.q_lora_rank + attention.head_dim
            or torch.compiler.is_compiling()):
        return None
    if (hasattr(attention, '_prepare_and_attn_fn')
            and attention._prepare_and_attn_fn != getattr(attention, '_prepare_and_attn', None)):
        return None
    from .fp4_indexer import Fp4Indexer
    from .int8_wq_b import _layer_matches
    if not _layer_matches(attention.wq_b, x.device, indexer=False):
        return None
    indexer = attention.indexer
    if indexer is not None:
        if (getattr(indexer.forward_q, '__func__', None) is not Fp4Indexer.forward_q
                or not _layer_matches(indexer.wq_b, x.device, indexer=True)):
            return None
    qw = attention.q_norm.weight.data
    kw = attention.kv_norm.weight.data
    if not module.supported(x, qw, kw, attention.eps):
        return None
    return module.norm_quantize_int8(x, qw, kw, attention.eps)
