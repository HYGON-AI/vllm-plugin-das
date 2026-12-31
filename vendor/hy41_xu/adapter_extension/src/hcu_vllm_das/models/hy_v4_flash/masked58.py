# SPDX-License-Identifier: Apache-2.0
"""Stable single-group sigmoid top-16 for the admitted Flash HCU route."""

from triton.language.extra import libdevice

import triton
import triton.language as tl


@triton.jit
def _flash_sigmoid_gate58(Logits, Bias, Weights, Indices, Padding, SCALE: tl.constexpr,
                        PRECOMPUTED: tl.constexpr = False):
    row = tl.program_id(0)
    expert = tl.arange(0, 512)
    raw = tl.load(Logits + row * 512 + expert)
    if PRECOMPUTED:
        sigmoid = raw
    else:
        sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-raw))
    selection = sigmoid + tl.load(Bias + expert)
    selection = tl.where(selection == 0.0, 0.0, selection)
    bits = selection.to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits & 0x80000000) != 0, 0xffffffff, 0x80000000)
    ordered = tl.where(selection != selection, 0xffffffff, ordered).to(tl.uint32)
    # Ordered score bits plus inverse expert ID preserve stable descending
    # argsort, including ties. SGLang gate_topk uses the same key strategy.
    key = (ordered.to(tl.uint64) << 16) | (512 - expert).to(tl.uint64)
    selected = tl.sort(tl.topk(key, 16, dim=0), dim=0, descending=True)
    ids = 512 - (selected & 0xffff).to(tl.int32)
    scores = tl.gather(sigmoid, ids, axis=0)
    # Preserve the native AITER gate's FP32 accumulation order.
    denominator = tl.full((1,), 0.0, tl.float32)
    for index in tl.static_range(16):
        denominator += tl.gather(scores, tl.full((1,), index, tl.int32), axis=0)
    weights = tl.div_rn(scores, denominator) * SCALE
    slot = tl.arange(0, 16)
    # Preserve the same ID order and FP32 weights. Padding is the actual
    # per-token vLLM boolean mask updated just before each graph replay.
    pad=tl.load(Padding+row)
    tl.store(Indices + row * 16 + slot,tl.where(pad,-1,ids))
    tl.store(Weights + row * 16 + slot,tl.where(pad,0.,weights))

import torch
_seen119=set()
def routed(logits,bias,scale,use64,padding):
    active=(logits.shape==(12,512) and logits.dtype==torch.float32 and logits.is_contiguous()
            and bias.dtype==torch.float32 and bias.numel()==512 and bias.is_contiguous()
            and use64 and padding.is_contiguous() and padding.dtype==torch.bool)
    if active and torch.cuda.is_current_stream_capturing() and bias.data_ptr() not in _seen119:
        _seen119.add(bias.data_ptr())
        print("D119_SIG_GATE_M12",len(_seen119),flush=True)
    scores=logits if active else torch.sigmoid(logits)
    weights=torch.empty((logits.shape[0],16),device=logits.device,dtype=torch.float32)
    indices=torch.empty_like(weights,dtype=torch.int64 if use64 else torch.int32)
    _flash_sigmoid_gate58[(logits.shape[0],)](
        scores,bias,weights,indices,padding,scale,not active,
        num_warps=4,enable_fp_fusion=False)
    return weights,indices
