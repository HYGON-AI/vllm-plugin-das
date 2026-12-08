# SPDX-License-Identifier: Apache-2.0
"""Opt-in W4A8 private MTP proposal head; target projection is untouched.

Approximate proposals change. This is not an exact INT8-head replacement.
Small-row fallbacks retain the existing INT8 draft method. Diagnostic input
references add no GPU copy/compute; exports are explicit idle-worker RPCs.
"""
from pathlib import Path
import hashlib
import os
import json
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_int8_head import (
    Int8DecodeLMHeadMethod, Int8DecodeLinearLMHeadMethod, _decode_int8_head,
)
from .low_latency_draft_int4_candidate import prepare, project

_heads = []
_references = {}
_counts = dict(selected_eager_or_capture=0, fallback_eager_or_capture=0)


def _observe(x, packed):
    if os.getenv('HCU_QWEN4_DRAFT_HEAD_INPUT_REFS', '1') != '1':
        return
    key = (x.data_ptr(), tuple(x.shape), tuple(x.stride()), packed.data_ptr())
    # Startup can capture more than16 head input addresses. Keep a bounded
    # recent window so the initial dummy graphs cannot exclude later graphs.
    if key in _references:
        value = _references.pop(key)
    else:
        value = (x.detach(), packed.data_ptr())
    _references[key] = value
    while len(_references) > 128:
        _references.pop(next(iter(_references)))


def _decode(x: torch.Tensor, weight: torch.Tensor, q8: torch.Tensor,
            s8: torch.Tensor, q4: torch.Tensor, s4: torch.Tensor,
            bias: torch.Tensor | None = None) -> torch.Tensor:
    if (x.ndim == 2 and x.shape == (1, 2048) and x.dtype == torch.bfloat16
            and x.is_cuda and x.stride(1) == 1 and bias is None):
        _counts['selected_eager_or_capture'] += 1
        _observe(x, q4)
        return project(x, (q4, s4), group_size=2048, bn=8, warps=2)
    _counts['fallback_eager_or_capture'] += 1
    return _decode_int8_head(x, weight, q8, s8, bias)


def _fake(x, weight, q8, s8, q4, s4, bias=None):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op('hcu_qwen4_private_draft_int4_head', _decode, fake_impl=_fake)


def _prepare(layer):
    signature = (layer.weight.data_ptr(), layer.weight._version)
    if getattr(layer, '_hcu_draft_int4_signature', None) == signature:
        return
    q4, s4 = prepare(layer.weight.contiguous(), group_size=2048)
    layer.register_buffer('_hcu_draft_int4_weight', q4, persistent=False)
    layer.register_buffer('_hcu_draft_int4_scale', s4, persistent=False)
    layer._hcu_draft_int4_signature = signature


class _DraftInt4Mixin:
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        _prepare(layer)

    def apply(self, layer, x, bias=None):
        return torch.ops.vllm.hcu_qwen4_private_draft_int4_head(
            x, layer.weight, layer._hcu_head_int8_weight, layer._hcu_head_int8_scale,
            layer._hcu_draft_int4_weight, layer._hcu_draft_int4_scale, bias)


class DraftInt4LMHeadMethod(_DraftInt4Mixin, Int8DecodeLMHeadMethod):
    pass


class DraftInt4LinearLMHeadMethod(_DraftInt4Mixin, Int8DecodeLinearLMHeadMethod):
    pass


def configure_private_head(head, target):
    if os.getenv('HCU_QWEN4_DRAFT_INT4_HEAD', '0') != '1':
        return False
    if (os.getenv('HCU_QWEN4_INT8_LM_HEAD', 'draft') != 'draft'
            or head is target or head.weight is not target.weight
            or not getattr(head, '_hcu_draft_int8_head', False)):
        raise RuntimeError('W4A8 is restricted to the isolated existing MTP draft head')
    methods = {Int8DecodeLMHeadMethod: DraftInt4LMHeadMethod,
               Int8DecodeLinearLMHeadMethod: DraftInt4LinearLMHeadMethod}
    if type(head.quant_method) not in methods:
        raise TypeError('Unexpected private draft quantization method')
    _prepare(head)
    head.quant_method = methods[type(head.quant_method)]()
    head._hcu_draft_int4_head = True
    _heads.append((head, target, type(target.quant_method)))
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info(
        'Enabled experimental W4A8 private MTP proposal head; draft logits change')
    return True


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_DRAFT_INT4_HEAD', '0') == '1',
                input_refs_enabled=os.getenv('HCU_QWEN4_DRAFT_HEAD_INPUT_REFS', '1') == '1',
                **_counts, reference_count=len(_references),
                scope='Private MTP proposals only. Counters run at eager/capture, not replay. Target BF16/certified path is independent.',
                heads=[dict(private_id=id(h), target_id=id(t), shared_bf16_weight=h.weight is t.weight,
                            target_method=type(t.quant_method).__name__,
                            target_method_preserved=type(t.quant_method) is method,
                            private_method=type(h.quant_method).__name__,
                            packed_shape=list(h._hcu_draft_int4_weight.shape),
                            scale_shape=list(h._hcu_draft_int4_scale.shape))
                       for h, t, method in _heads])


def snapshot(directory):
    target = Path(directory).resolve()
    if not target.is_relative_to(Path('/pod/workspace/qwen4/logs')):
        raise ValueError('Draft input evidence must be written under the task logs')
    target.mkdir(parents=True, exist_ok=False)
    torch.cuda.synchronize()
    rows = []
    for index, (x, weight_ptr) in enumerate(_references.values()):
        cpu = x.detach().cpu()
        digest = hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        path = target/('draft-input-'+str(index)+'.pt')
        torch.save(dict(hidden_states=cpu, graph_input_ptr=x.data_ptr(), packed_weight_ptr=weight_ptr,
                        source='private_mtp_graph_input_reference', scope='Bracket requests and verify changed hash before calling this a real request input'), path)
        rows.append(dict(path=str(path), input_ptr=x.data_ptr(), weight_ptr=weight_ptr,
                         shape=list(x.shape), stride=list(x.stride()), sha256=digest,
                         finite=bool(torch.isfinite(cpu).all())))
    result = dict(audit=audit(), references=rows,
                  scope='Idle-worker snapshot of retained draft graph input references. Only references whose hashes change across bracketing real requests are qualified as real request inputs.')
    (target/'manifest.json').write_text(json.dumps(result, indent=2))
    return result
