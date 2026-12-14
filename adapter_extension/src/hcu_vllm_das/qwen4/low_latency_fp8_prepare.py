# SPDX-License-Identifier: Apache-2.0
"""Decode FP8 routing/input and shared/routed activation preparation.

Match native softmax reduction order, tie ordering, BF16 boundaries, and
separate division/reciprocal FP8 quantization. No request tensor is retained.
"""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _exp(x, EXACT: tl.constexpr):
    if EXACT:
        return libdevice.exp(x)
    return tl.exp(x)


@triton.jit
def _inverse(x, EXACT: tl.constexpr):
    if EXACT:
        return tl.div_rn(1.0, x)
    return 1.0 / x


@triton.jit
def _router_select8(G, W, I, PAD, RENORM: tl.constexpr, HAS_PAD: tl.constexpr,
            EXACT_EXP: tl.constexpr, EXACT_DIV: tl.constexpr, PARTIAL: tl.constexpr = False):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    offset = row * 256 + lane * 8
    x0 = tl.load(G + offset + 0).to(tl.float32)
    x1 = tl.load(G + offset + 1).to(tl.float32)
    x2 = tl.load(G + offset + 2).to(tl.float32)
    x3 = tl.load(G + offset + 3).to(tl.float32)
    x4 = tl.load(G + offset + 4).to(tl.float32)
    x5 = tl.load(G + offset + 5).to(tl.float32)
    x6 = tl.load(G + offset + 6).to(tl.float32)
    x7 = tl.load(G + offset + 7).to(tl.float32)
    maximum = tl.maximum(tl.maximum(tl.maximum(x0, x1), tl.maximum(x2, x3)),
                         tl.maximum(tl.maximum(x4, x5), tl.maximum(x6, x7)))
    maximum = tl.max(maximum, 0)
    p0 = _exp(x0 - maximum, EXACT_EXP)
    p1 = _exp(x1 - maximum, EXACT_EXP)
    p2 = _exp(x2 - maximum, EXACT_EXP)
    p3 = _exp(x3 - maximum, EXACT_EXP)
    p4 = _exp(x4 - maximum, EXACT_EXP)
    p5 = _exp(x5 - maximum, EXACT_EXP)
    p6 = _exp(x6 - maximum, EXACT_EXP)
    p7 = _exp(x7 - maximum, EXACT_EXP)
    total = p0 + p1
    total += p2
    total += p3
    total += p4
    total += p5
    total += p6
    total += p7
    for shift in tl.static_range(5):
        total += tl.gather(total, lane ^ (16 >> shift), axis=0)
    inverse = _inverse(total, EXACT_DIV)
    p0 *= inverse
    p1 *= inverse
    p2 *= inverse
    p3 *= inverse
    p4 *= inverse
    p5 *= inverse
    p6 *= inverse
    p7 *= inverse
    expert = tl.arange(0, 256)
    group = expert // 8
    index = expert % 8
    probability = tl.where(index == 0, tl.gather(p0, group, 0), tl.gather(p1, group, 0))
    probability = tl.where(index == 2, tl.gather(p2, group, 0), probability)
    probability = tl.where(index == 3, tl.gather(p3, group, 0), probability)
    probability = tl.where(index == 4, tl.gather(p4, group, 0), probability)
    probability = tl.where(index == 5, tl.gather(p5, group, 0), probability)
    probability = tl.where(index == 6, tl.gather(p6, group, 0), probability)
    probability = tl.where(index == 7, tl.gather(p7, group, 0), probability)
    probability = tl.where((probability >= 0) & (probability <= 1), probability, 0.0)
    keys = (probability.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    slots = tl.arange(0, 8)
    if PARTIAL:
        best = tl.topk(keys, 8, dim=0, descending=True)
        values = (best >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
        ids = 255 - (best & 0xFFFFFFFF).to(tl.int32)
    else:
        values = tl.full((8,), 0.0, tl.float32)
        ids = tl.full((8,), -1, tl.int32)
        for selection in tl.static_range(8):
            best = tl.max(keys, 0)
            value = (best >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            token = 255 - (best & 0xFFFFFFFF).to(tl.int32)
            values = tl.where(slots == selection, value, values)
            ids = tl.where(slots == selection, token, ids)
            keys = tl.where(keys == best, 0, keys)
    if RENORM:
        selected = tl.sum(tl.where(slots == 0, values, 0), 0)
        for k in tl.static_range(1, 8):
            selected += tl.sum(tl.where(slots == k, values, 0), 0)
        values *= _inverse(tl.where(selected > 0, selected, 1.0), EXACT_DIV)
    if HAS_PAD:
        ids = tl.where(tl.load(PAD + row), -1, ids)
    tl.store(W + row * 8 + slots, values)
    tl.store(I + row * 8 + slots, ids)


from .low_latency_fp8_joint_moe import _pair_quant


@triton.jit
def _prepare(G,X,WEIGHTS,IDS,PAD,QC,QL,S,RENORM:tl.constexpr,HAS_PAD:tl.constexpr,PARTIAL:tl.constexpr=False):
    _router_select8(G,WEIGHTS,IDS,PAD,RENORM,HAS_PAD,True,True,PARTIAL)
    _pair_quant(X,QC,QL,S)


def prepare(logits,x,renormalize=True,int64_ids=False,padding=None,warps=1):
    assert logits.shape==(x.shape[0],256) and x.shape[1]==2048
    assert logits.dtype==x.dtype==torch.bfloat16 and logits.is_contiguous() and x.is_contiguous()
    m=x.shape[0]
    weights=torch.empty((m,8),device=x.device,dtype=torch.float32)
    ids=torch.empty((m,8),device=x.device,dtype=torch.int64 if int64_ids else torch.int32)
    qc=torch.empty_like(x,dtype=torch.float8_e4m3fn);ql=torch.empty_like(qc)
    scale=torch.empty((m,1),device=x.device,dtype=torch.float32)
    partial = os.getenv('HCU_QWEN4_FP8_MOE_PARTIAL_TOPK', '0') == '1'
    if partial:
        warps = 2 if m == 1 else 4
    _prepare[(m,)](logits,x,weights,ids,padding,qc,ql,scale,renormalize,padding is not None,partial,num_warps=warps,enable_fp_fusion=False)
    return weights,ids,qc,ql,scale


@triton.jit
def _act_quant(R, S, RQ, SQ, RS, SS, M:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,512)
    if row < M*8:
        gate=tl.load(R+row*1024+col).to(tl.float32)
        up=tl.load(R+row*1024+512+col).to(tl.float32)
        silu=tl.div_rn(gate,1.0+libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        activated=(silu*up).to(tl.bfloat16).to(tl.float32)
        scale=tl.maximum(tl.div_rn(tl.max(tl.abs(activated),0),448.0),4.359654017857143e-06)
        value=tl.div_rn(activated,scale)
        tl.store(RQ+row*512+col,tl.minimum(tl.maximum(value,-448.0),448.0))
        tl.store(RS+row,scale)
    else:
        shared=row-M*8
        gate=tl.load(S+shared*1024+col).to(tl.float32)
        up=tl.load(S+shared*1024+512+col).to(tl.float32)
        activated=(tl.div_rn(gate,1.0+libdevice.exp(-gate))*up).to(tl.bfloat16).to(tl.float32)
        scale=tl.maximum(tl.div_rn(tl.max(tl.abs(activated),0),448.0),4.359654017857143e-06)
        value=activated*tl.div_rn(1.0,scale)
        tl.store(SQ+shared*512+col,tl.minimum(tl.maximum(value,-448.0),448.0))
        tl.store(SS+shared,scale)


def joint_act_quant(routed,shared):
    m=shared.shape[0]
    rq=torch.empty((m*8,512),device=shared.device,dtype=torch.float8_e4m3fn)
    sq=torch.empty((m,512),device=shared.device,dtype=torch.float8_e4m3fn)
    rs=torch.empty((m*8,1),device=shared.device,dtype=torch.float32)
    ss=torch.empty((m,1),device=shared.device,dtype=torch.float32)
    _act_quant[(m*9,)](routed,shared,rq,sq,rs,ss,m,num_warps=4,enable_fp_fusion=False)
    return rq,rs,sq,ss


def routing_supported(router, indices_dtype):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
    return (type(router) is FusedTopKRouter
            and router.top_k == 8 and router.global_num_experts == 256
            and router.scoring_func == 'softmax' and router.eplb_state is None
            and router.capture_fn is None and router._routing_replay_out is None
            and indices_dtype in (None, torch.int32, torch.int64)
            and not rocm_aiter_ops.is_fused_moe_enabled())
