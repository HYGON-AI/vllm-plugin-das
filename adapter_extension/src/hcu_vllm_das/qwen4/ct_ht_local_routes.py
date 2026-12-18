"""Qwen4, TP1 DP2 HT: avoid GEMMs on non-local top-k slots.

No change to routing or quantization. Keep the original token/slot addressing
for both Marlin stages, but the expert-sorted view ends after expert 127.
Only use with the guarded Qwen4 prepared Marlin pair in ct_w4a8_ht.py.
"""
import torch
import os,time
from . import ct_ht_short_qual as _short
from .ct_ht_sum import _ht_sum
from . import ct_ht_glu_live as _group
_USE_HT_SUM = os.environ.get('DAS_QWEN4_HT_SUM_EXACT') == '1'
from functools import lru_cache
from .ct_ht_recv_meta import prepare as _receive_prepare
from .ct_ht_silu_check import activation as _activation
import triton
import triton.language as tl
import aiter
from aiter.fused_moe_c import (moe_align_block_size, per_token_quant_int8,
    moe_c_silu_and_mul, try_get_optimal_moe_config_marlin, triton_moe_sum)


@triton.jit
def _nonlocal_tail(Ids, SortIds, count, BLOCK: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = ix < count
    local = tl.load(Ids + ix, keep, other=-1)
    # Native sorter needs distinct slot IDs in a row. 128..135 are sort
    # keys only, never actual local weight indices.
    tl.store(SortIds + ix, tl.where(local >= 0, local, 128 + ix % 8), keep)


@triton.jit
def _trim_sorted_tail(ExpertIds, Count, capacity, BM: tl.constexpr,
                      BLOCK: tl.constexpr):
    blocks = tl.arange(0, BLOCK)
    size = tl.load(Count)
    live = (blocks < capacity) & (blocks * BM < size)
    e = tl.load(ExpertIds + blocks, live, other=256)
    local = live & (e >= 0) & (e < 128)
    # moe_align emits contiguous, monotone expert groups. Mask unused grid
    # entries as well; no non-local index can address the resident weights.
    tl.store(ExpertIds + blocks, tl.where(local, e, 0), blocks < capacity)
    tl.store(Count, tl.sum(local.to(tl.int32), 0) * BM)


def local_sort(ids,bm,keys=None):
    if keys is None:
        keys = torch.empty_like(ids)
        _nonlocal_tail[(triton.cdiv(ids.numel(), 512),)](ids, keys, ids.numel(), BLOCK=512, num_warps=2)
    enter=time.monotonic_ns()
    order, experts, count = moe_align_block_size(keys, bm, 256, None)
    _short.apply(experts,count,bm,_trim_sorted_tail,enter)
    return order, experts, count


_checked = set()


def _audit_once(ids, order, experts, count, bm):
    # Only on first encountered sample of each shape bin during qualification.
    import numpy as np
    key = (int(bm), int(ids.shape[0] >= 12000))
    if key in _checked or len(_checked) >= 4:
        return
    src = ids.detach().cpu().numpy().ravel()
    idx = order.detach().cpu().numpy()[:int(count.item())]
    e = np.repeat(experts.detach().cpu().numpy(), bm)[:len(idx)]
    live = (idx >= 0) & (idx < len(src))
    assert np.array_equal(np.sort(idx[live]), np.flatnonzero(src >= 0)), 'non-local slot or missing valid route'
    assert np.array_equal(src[idx[live]], e[live]), 'expert sort mismatch'
    _checked.add(key)
    print('HT_LOCAL_SORT_PROOF', key, 'rows', ids.shape[0], 'slots', len(src),
          'valid', int(live.sum()), 'aligned', len(idx), flush=True)


@lru_cache(maxsize=2048)
def _plan(p1_shape,p2_shape,n,dtype):
    # Immutable selections only. Exact dynamic n, no nearest-bucket override.
    cfg = try_get_optimal_moe_config_marlin(p1_shape,p2_shape,8,'int8_w4a8',n,
                 use_moe_wna16_cuda=True,indtype=dtype)
    mode, key = int(cfg['MODE']), int(cfg['selected_m_key'])
    down = try_get_optimal_moe_config_marlin(p1_shape,p2_shape,8,'int8_w4a8',n,
                use_moe_wna16_cuda=True,is_bottom=True,indtype=dtype)
    down_mode, down_key = int(down['MODE']), int(down['selected_m_key'])
    assert mode // 10000000 == 1 and down_mode // 10000000 == 2
    return int(cfg['BLOCK_SIZE_M']),mode,key,int(down['BLOCK_SIZE_M']),down_mode,down_key


def _reference(x, w, ids, p1, p2, prepared, out, wire_scale=None):
    n, h = x.shape
    assert h == 2048 and ids.shape == w.shape == (n, 8)
    keys = None
    if wire_scale is not None and ids.dtype == torch.int64:
        ids, keys, wire_scale = _receive_prepare(ids,wire_scale)
    assert ids.dtype == torch.int32 and ids.is_contiguous() and w.is_contiguous()
    assert prepared.layout == 'marlin' and p1.size(0) == p2.size(0) == 128
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    assert x.dtype == (torch.bfloat16 if wire_scale is None else torch.int8)
    bm,mode,key,dbm,down_mode,down_key = _plan(p1.shape,p2.shape,n,str(out.dtype))
    order, experts, count = local_sort(ids,bm,keys)
    if len(_checked) < 4:
        from .ct_w4a8_ht import _local_policy
        if _local_policy == 'shadow':
            _audit_once(ids, order, experts, count, bm)
    a1, s1 = per_token_quant_int8(x) if wire_scale is None else (x, wire_scale)
    scratch = torch.empty((n,8,2048), device=x.device, dtype=out.dtype)
    up = scratch.view(-1)[:n*8*1024].view(n,8,1024)
    # Empty slots are never read by either GEMM or the masked reduction.
    # Initialize them for the dense native SiLU/activation quantizer.
    # Keep both native SiLU/quantization and initialization for qualification.
    # Sorted local slots and EP-aware reduction never read the other rows.
    fused = _activation.warps != 0 and 6104 <= n <= 16384
    if not fused:
        up.zero_()
    aiter.moe_c_moe_gemm_marlin_w4a8(a1, p1.view(torch.int8), up, s1,
        prepared.w1_scale, None, order, experts, count, 8, mode, 8, key)
    if fused:
        a2,s2 = _group.apply(_activation,up.view(-1,1024),ids,order,count,bm)
    else:
        act = torch.empty((n*8,512), device=x.device, dtype=out.dtype)
        moe_c_silu_and_mul(act, up.view(-1,1024))
        a2,s2 = per_token_quant_int8(act)
        if _activation.state == 'check':
            def reference():
                moe_c_silu_and_mul(act, up.view(-1,1024))
                return per_token_quant_int8(act)
            _activation.validate(up.view(-1,1024), ids, (a2,s2), reference)
    if dbm != bm:
        order, experts, count = local_sort(ids,dbm,keys)
    aiter.moe_c_moe_gemm_marlin_w4a8(a2, p2.view(torch.int8), scratch, s2,
        prepared.w2_scale, w, order, experts, count, 1, down_mode, 8, down_key)
    if _USE_HT_SUM and 1024 <= n <= 16384 and out.is_contiguous() and scratch.is_contiguous():
        from .ct_ht_wire import _state
        if _state['wire']=='on' and not _state['check_ids']:
            if _state['ep_sum_trials']<8 or _state['ep_sum_bad']:
                raise RuntimeError('unqualified local sum')
            _ht_sum[(2*n,)](scratch,ids,out,WIDTH=1024,DYN=0,num_warps=2,num_stages=1)
            _state['ep_sum_active']+=1
            return
        if _state['check_ids'] and (_state['ep_sum_trials']<12 or
                                     (n>=6104 and _state['ep_sum_large']<8)):
            # Qualification consumes scratch as produced by both GEMMs; inactive
            # slots may be stale. Return the actual AITER result, never the trial.
            trial=torch.empty_like(out)
            _ht_sum[(2*n,)](scratch,ids,trial,WIDTH=1024,DYN=0,num_warps=2,num_stages=1)
            triton_moe_sum(scratch,out,topk_ids=ids,num_experts=128)
            _state['ep_sum_trials']+=1
            _state['ep_sum_large']+=int(n>=6104)
            _state['ep_sum_bad']+=int(not torch.equal(trial.view(torch.int16),out.view(torch.int16)))
            return
    triton_moe_sum(scratch,out,topk_ids=ids,num_experts=128)


import sys as _sys
from . import ct_ht_submit_guard as _submit

def valid_experts(x,w,ids,p1,p2,prepared,out,wire_scale=None):
    return _submit.apply(_reference,_sys.modules[__name__],x,w,ids,p1,p2,prepared,out,wire_scale)
