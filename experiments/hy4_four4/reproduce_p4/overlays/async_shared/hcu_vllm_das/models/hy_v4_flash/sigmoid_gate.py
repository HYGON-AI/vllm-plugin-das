# SPDX-License-Identifier: Apache-2.0
"""Stable single-group sigmoid top-16 for the admitted Flash HCU route."""

from triton.language.extra import libdevice

from vllm.triton_utils import tl, triton


@triton.jit
def _flash_sigmoid_gate(Logits, Bias, Weights, Indices, SCALE: tl.constexpr,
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
    tl.store(Indices + row * 16 + slot, ids)
    tl.store(Weights + row * 16 + slot, weights)


def _original_gate28(logits, bias, weights, indices, scale, *, precomputed=False):
    _flash_sigmoid_gate[(logits.shape[0],)](
        logits, bias, weights, indices, scale, precomputed,
        num_warps=4, enable_fp_fusion=False,
    )


# SPDX-License-Identifier: Apache-2.0
"""Appended by stage_router28.py. Original gate remains in the same module."""
import os

import torch
from triton.language.extra import libdevice
from vllm.triton_utils import tl, triton


@triton.jit
def _sigmoid28(Logits, Bias, Weights, Indices, SCALE:tl.constexpr, RESORT:tl.constexpr):
    row=tl.program_id(0)
    expert=tl.arange(0,512)
    raw=tl.load(Logits+row*512+expert)
    sigmoid=tl.div_rn(1.,1.+libdevice.exp(-raw))
    selection=sigmoid+tl.load(Bias+expert)
    selection=tl.where(selection==0.,0.,selection)
    bits=selection.to(tl.uint32,bitcast=True)
    ordered=bits^tl.where((bits&0x80000000)!=0,0xffffffff,0x80000000)
    ordered=tl.where(selection!=selection,0xffffffff,ordered).to(tl.uint32)
    key=(ordered.to(tl.uint64)<<16)|(512-expert).to(tl.uint64)
    selected=tl.topk(key,16,dim=0)
    if RESORT:
        selected=tl.sort(selected,dim=0,descending=True)
    ids=512-(selected&0xffff).to(tl.int32)
    # Re-read only the 16 winning logits, avoiding gather across 512 values.
    scores=tl.div_rn(1.,1.+libdevice.exp(-tl.load(Logits+row*512+ids)))
    denominator=tl.full((1,),0.,tl.float32)
    for index in tl.static_range(16):
        denominator+=tl.gather(scores,tl.full((1,),index,tl.int32),axis=0)
    weights=tl.div_rn(scores,denominator)*SCALE
    slot=tl.arange(0,16)
    tl.store(Indices+row*16+slot,ids)
    tl.store(Weights+row*16+slot,weights)



# PCP4 producer only. The existing full routing contract and caller are
# retained. Small rows, precomputed logits and graph capture stay native.
_ROUTE28_ENABLE = os.getenv("HCU_HY4_FLASH_ROUTE28") == "1"
_ROUTE28_COUNTS = {}
_ROUTE28_SKIP = set()


def _route28_log(x, msg):
    try:
        from vllm.distributed import get_pcp_group
        rank = get_pcp_group().rank_in_group
    except (RuntimeError, ImportError, AssertionError, AttributeError):
        rank = x.device.index
    print(f"HY4_ROUTE28 mode=reload_w1 pid={os.getpid()} rank={rank} "
          f"dev={x.device.index} rows={x.shape[0]} {msg}", flush=True)


def flash_sigmoid_gate(logits, bias, weights, indices, scale, *, precomputed=False):
    if (_ROUTE28_ENABLE and not precomputed and not torch.compiler.is_compiling()
            and logits.is_cuda and logits.ndim == 2
            and 8192 <= logits.shape[0] <= 16384 and logits.shape[1] == 512
            and type(scale) in (float, int) and scale in (1.0, 3.998)
            and weights.shape == indices.shape == (logits.shape[0], 16)
            and bias.shape == (512,)
            and logits.dtype == weights.dtype == bias.dtype == torch.float32
            and indices.dtype == torch.int32
            and logits.device == bias.device == indices.device == weights.device
            and all(t.is_contiguous() for t in (logits, bias, weights, indices))
            and torch.cuda.current_device() == logits.device.index
            and not torch.cuda.is_current_stream_capturing()):
        dev = logits.device.index
        prop = torch.cuda.get_device_properties(dev)
        if (dev not in _ROUTE28_SKIP and prop.gcnArchName.split(':')[0] == 'gfx938'
                and prop.multi_processor_count == 64):
            hits = _ROUTE28_COUNTS.get(dev, 0)
            if hits == 0:
                try:
                    from vllm.distributed import get_pcp_group
                    group_ok = get_pcp_group().world_size == 4
                except (RuntimeError, ImportError, AssertionError, AttributeError):
                    group_ok = False
                if not group_ok:
                    _ROUTE28_SKIP.add(dev)
                    _route28_log(logits, 'fallback=topology')
                    return _original_gate28(logits, bias, weights, indices, scale)
                ref_w = torch.empty_like(weights)
                ref_i = torch.empty_like(indices)
                _original_gate28(logits, bias, ref_w, ref_i, scale)
            _sigmoid28[(logits.shape[0],)](logits, bias, weights, indices, scale, False, num_warps=1, enable_fp_fusion=False)
            if hits == 0:
                if not (torch.equal(ref_i, indices)
                        and torch.equal(ref_w.view(torch.int32), weights.view(torch.int32))):
                    _ROUTE28_SKIP.add(dev)
                    _route28_log(logits, 'exact=False fallback=mismatch')
                    indices.copy_(ref_i)
                    weights.copy_(ref_w)
                    return
                _route28_log(logits, 'exact=True count=1')
            _ROUTE28_COUNTS[dev] = hits + 1
            if hits + 1 in (41, 410, 4100):
                _route28_log(logits, f'count={hits + 1}')
            return
    return _original_gate28(logits, bias, weights, indices, scale, precomputed=precomputed)
