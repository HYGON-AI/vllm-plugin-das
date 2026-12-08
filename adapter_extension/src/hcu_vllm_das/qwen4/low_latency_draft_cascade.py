# SPDX-License-Identifier: Apache-2.0
"""Opt-in all-vocabulary partial-screen private learned-MTP head."""
import os
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_int8_head import (
    Int8DecodeLMHeadMethod,Int8DecodeLinearLMHeadMethod,_decode_int8_head,
)
from .low_latency_draft_cascade_topk_candidate import project

_heads=[]
_counts=dict(selected_eager_or_capture=0,fallback_eager_or_capture=0)


def _decode(x:torch.Tensor,weight:torch.Tensor,q8:torch.Tensor,s8:torch.Tensor,
            bias:torch.Tensor|None=None)->torch.Tensor:
    if (x.shape==(1,2048) and x.dtype==torch.bfloat16 and x.is_cuda
            and x.stride(1)==1 and bias is None):
        _counts['selected_eager_or_capture']+=1
        from .low_latency_draft_int4 import _observe
        _observe(x,q8)
        return project(x,q8,s8,partial=512,keep=32)
    _counts['fallback_eager_or_capture']+=1
    return _decode_int8_head(x,weight,q8,s8,bias)


def _fake(x,weight,q8,s8,bias=None):
    return x.new_empty((*x.shape[:-1],weight.shape[0]))


direct_register_custom_op('hcu_qwen4_private_draft_cascade_head',_decode,fake_impl=_fake)


class _DraftCascadeMixin:
    def apply(self,layer,x,bias=None):
        return torch.ops.vllm.hcu_qwen4_private_draft_cascade_head(
            x,layer.weight,layer._hcu_head_int8_weight,layer._hcu_head_int8_scale,bias)


class DraftCascadeLMHeadMethod(_DraftCascadeMixin,Int8DecodeLMHeadMethod):
    pass


class DraftCascadeLinearLMHeadMethod(_DraftCascadeMixin,Int8DecodeLinearLMHeadMethod):
    pass


def configure_private_head(head,target):
    enabled=os.getenv('HCU_QWEN4_DRAFT_CASCADE','0')
    if enabled=='0':return False
    if enabled!='512x32':raise ValueError('Private draft cascade must be0 or512x32')
    if (os.getenv('HCU_QWEN4_INT8_LM_HEAD','draft')!='draft'
            or os.getenv('HCU_QWEN4_DRAFT_INT4_HEAD','0')!='0'
            or os.getenv('HCU_QWEN4_DRAFT_VOCAB_LIMIT','0')!='0'
            or head is target or head.weight is not target.weight
            or not getattr(head,'_hcu_draft_int8_head',False)):
        raise RuntimeError('Cascade requires isolated existing INT8 draft head and disabled other proposal-head experiments')
    methods={Int8DecodeLMHeadMethod:DraftCascadeLMHeadMethod,
             Int8DecodeLinearLMHeadMethod:DraftCascadeLinearLMHeadMethod}
    if type(head.quant_method) not in methods:raise TypeError('Unexpected private draft method')
    head.quant_method=methods[type(head.quant_method)]()
    _heads.append((head,target,type(target.quant_method)))
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled private nativeMTP all-vocabulary partial512/select32/refine2048 cascade')
    return True


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_DRAFT_CASCADE','0')=='512x32',
                **_counts,heads=[dict(private_id=id(h),target_id=id(t),
                private_method=type(h.quant_method).__name__,partial=512,keep=32,
                shared_bf16_weight=h.weight is t.weight,
                target_method_preserved=type(t.quant_method) is method,
                target_method=type(t.quant_method).__name__) for h,t,method in _heads],
                scope='Approximate proposal distribution from native learnedMTP hidden states. Eager/capture counts are not replay counts. Target head independent.')
