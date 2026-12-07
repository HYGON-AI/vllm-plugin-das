# SPDX-License-Identifier: Apache-2.0
"""Opt-in vocabulary pruning of the private learned MTP head only."""
import os
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_int8_head import (
    Int8DecodeLMHeadMethod, Int8DecodeLinearLMHeadMethod, _decode_int8_head,
)
from .low_latency_draft_vocab_candidate import project

_heads=[]
_counts=dict(selected_eager_or_capture=0,fallback_eager_or_capture=0)


def _decode(x: torch.Tensor, weight: torch.Tensor, q8: torch.Tensor,
            s8: torch.Tensor, limit: int,
            bias: torch.Tensor | None = None) -> torch.Tensor:
    if (x.shape == (1,2048) and x.dtype == torch.bfloat16 and x.is_cuda
            and x.stride(1)==1 and bias is None):
        _counts['selected_eager_or_capture']+=1
        from .low_latency_draft_int4 import _observe
        _observe(x,q8)
        if os.getenv("HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC", "0") == "1":
            from .low_latency_target_draft_pair_diagnostic import record
            record(x)
        return project(x,q8,s8,limit=limit)
    _counts['fallback_eager_or_capture']+=1
    return _decode_int8_head(x,weight,q8,s8,bias)


def _fake(x,weight,q8,s8,limit,bias=None):
    return x.new_empty((*x.shape[:-1],weight.shape[0]))


direct_register_custom_op('hcu_qwen4_private_draft_vocab_head',_decode,fake_impl=_fake)


def _decode_compact(x:torch.Tensor,weight:torch.Tensor,q8:torch.Tensor,
                    s8:torch.Tensor,compact_q:torch.Tensor,compact_s:torch.Tensor,
                    ranges:list[int],bias:torch.Tensor|None=None)->torch.Tensor:
    if (x.shape==(1,2048) and x.dtype==torch.bfloat16 and x.is_cuda
            and x.stride(1)==1 and bias is None):
        _counts['selected_eager_or_capture']+=1
        from .low_latency_draft_int4 import _observe
        _observe(x,q8)
        if os.getenv('HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC','0')=='1':
            from .low_latency_target_draft_pair_diagnostic import record
            record(x)
        from .low_latency_draft_compact_candidate import project as compact_project
        intervals=tuple(zip(ranges[::2],ranges[1::2]))
        return compact_project(x,compact_q,compact_s,ranges=intervals)
    _counts['fallback_eager_or_capture']+=1
    return _decode_int8_head(x,weight,q8,s8,bias)


def _fake_compact(x,weight,q8,s8,compact_q,compact_s,ranges,bias=None):
    return x.new_empty((*x.shape[:-1],weight.shape[0]))


direct_register_custom_op('hcu_qwen4_private_draft_compact_head',_decode_compact,
                          fake_impl=_fake_compact)


def _decode_refine(x:torch.Tensor,weight:torch.Tensor,q8:torch.Tensor,
                   s8:torch.Tensor,block:int,bias:torch.Tensor|None=None)->torch.Tensor:
    if (x.shape==(1,2048) and x.dtype==torch.bfloat16 and x.is_cuda
            and x.stride(1)==1 and bias is None
            and weight.shape==(248320,2048) and weight.dtype==torch.bfloat16
            and weight.is_contiguous() and q8.shape==(2048,248320)
            and s8.shape==(248320,1) and block==1024
            and x.device==weight.device==q8.device==s8.device):
        _counts.setdefault('refine_selected_eager_or_capture',0)
        _counts['refine_selected_eager_or_capture']+=1
        from .low_latency_draft_bf16_refine_candidate import project as refine_project
        return refine_project(x,weight,q8,s8,block=block)
    _counts.setdefault('refine_fallback_eager_or_capture',0)
    _counts['refine_fallback_eager_or_capture']+=1
    return _decode_int8_head(x,weight,q8,s8,bias)


def _fake_refine(x,weight,q8,s8,block,bias=None):
    return x.new_empty((*x.shape[:-1],weight.shape[0]))


direct_register_custom_op('hcu_qwen4_private_draft_bf16_refine_head',_decode_refine,
                          fake_impl=_fake_refine)


class _DraftVocabMixin:
    def apply(self,layer,x,bias=None):
        if getattr(layer,'_hcu_draft_bf16_refine_block',0):
            return torch.ops.vllm.hcu_qwen4_private_draft_bf16_refine_head(
                x,layer.weight,layer._hcu_head_int8_weight,layer._hcu_head_int8_scale,
                layer._hcu_draft_bf16_refine_block,bias)
        if getattr(layer,'_hcu_draft_vocab_ranges',None):
            return torch.ops.vllm.hcu_qwen4_private_draft_compact_head(
                x,layer.weight,layer._hcu_head_int8_weight,layer._hcu_head_int8_scale,
                layer._hcu_draft_compact_weight,layer._hcu_draft_compact_scale,
                layer._hcu_draft_vocab_ranges,bias)
        return torch.ops.vllm.hcu_qwen4_private_draft_vocab_head(
            x,layer.weight,layer._hcu_head_int8_weight,layer._hcu_head_int8_scale,
            layer._hcu_draft_vocab_limit,bias)


class DraftVocabLMHeadMethod(_DraftVocabMixin,Int8DecodeLMHeadMethod):
    pass


class DraftVocabLinearLMHeadMethod(_DraftVocabMixin,Int8DecodeLinearLMHeadMethod):
    pass


def configure_private_head(head,target):
    limit=int(os.getenv('HCU_QWEN4_DRAFT_VOCAB_LIMIT','0'))
    if limit==0:return False
    if limit not in (65536,131072,196608):
        raise ValueError('Draft vocabulary limit must be 0/65536/131072/196608')
    if (os.getenv('HCU_QWEN4_INT8_LM_HEAD','0')!='draft'
            or os.getenv('HCU_QWEN4_DRAFT_INT4_HEAD','0')!='0'
            or head is target or head.weight is not target.weight
            or not getattr(head,'_hcu_draft_int8_head',False)):
        raise RuntimeError('Vocabulary pruning requires the isolated existing INT8 MTP head')
    methods={Int8DecodeLMHeadMethod:DraftVocabLMHeadMethod,
             Int8DecodeLinearLMHeadMethod:DraftVocabLinearLMHeadMethod}
    if type(head.quant_method) not in methods:
        raise TypeError('Unexpected private draft method')
    head._hcu_draft_vocab_limit=limit
    spec=os.getenv('HCU_QWEN4_DRAFT_VOCAB_RANGES','').strip()
    refine=int(os.getenv('HCU_QWEN4_DRAFT_BF16_REFINE','0'))
    if refine not in (0,1024):
        raise ValueError('Private BF16 refinement block must be 0/1024')
    if refine and (limit!=131072 or spec):
        raise ValueError('Private BF16 refinement requires prefix131072 and empty ranges')
    head._hcu_draft_bf16_refine_block=0
    head._hcu_draft_bf16_refine_admission='disabled'
    if refine:
        from vllm.config import get_current_vllm_config_or_none
        config=get_current_vllm_config_or_none()
        speculative=getattr(config,'speculative_config',None)
        # One-winner output is a learned greedy proposal, not full BF16 logits.
        # Keep the existing INT8 prefix for probabilistic/unknown proposal owners.
        if (getattr(speculative,'draft_sample_method',None)=='greedy'
                and not getattr(speculative,'enable_adaptive_verification',False)):
            head._hcu_draft_bf16_refine_block=refine
            head._hcu_draft_bf16_refine_admission='native-greedy-no-adaptive-verification'
        else:
            head._hcu_draft_bf16_refine_admission='fallback-existing-prefix-unsupported-owner'
    if spec:
        from .low_latency_draft_compact_candidate import pack,validate_ranges
        ranges=validate_ranges(tuple(tuple(int(n) for n in part.split(':'))
                                     for part in spec.split(',')))
        q,s=pack(head._hcu_head_int8_weight,head._hcu_head_int8_scale,ranges)
        head.register_buffer('_hcu_draft_compact_weight',q,persistent=False)
        head.register_buffer('_hcu_draft_compact_scale',s,persistent=False)
        head._hcu_draft_vocab_ranges=[n for pair in ranges for n in pair]
    head.quant_method=methods[type(head.quant_method)]()
    if os.getenv("HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC", "0") == "1":
        from .low_latency_target_draft_pair_diagnostic import initialize
        initialize(head)
    _heads.append((head,target,type(target.quant_method)))
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info(
        'Enabled private learned-MTP proposal vocabulary prefix %d/248320; static intervals=%s',limit,spec or 'none')
    return True


def audit():
    return dict(enabled=int(os.getenv('HCU_QWEN4_DRAFT_VOCAB_LIMIT','0'))!=0,
                **_counts,heads=[dict(private_id=id(h),target_id=id(t),
                private_method=type(h.quant_method).__name__,limit=h._hcu_draft_vocab_limit,
                ranges=getattr(h,'_hcu_draft_vocab_ranges',None),
                bf16_refine_block=getattr(h,'_hcu_draft_bf16_refine_block',0),
                bf16_refine_admission=getattr(h,'_hcu_draft_bf16_refine_admission','disabled'),
                retained_entries=(h._hcu_draft_compact_weight.shape[1] if hasattr(h,'_hcu_draft_compact_weight') else h._hcu_draft_vocab_limit),
                shared_bf16_weight=h.weight is t.weight,
                target_method_preserved=type(t.quant_method) is method,
                target_method=type(t.quant_method).__name__)
                for h,t,method in _heads],
                scope='Changes private learned-MTP proposals. Eager/capture counts are not replay counts. Target head independent; excluded proposal logits -inf.')
