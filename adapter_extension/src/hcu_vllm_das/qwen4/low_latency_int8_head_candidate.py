# SPDX-License-Identifier: Apache-2.0
"""Unintegrated INT8 vocabulary-head experiment. Changes head weight precision."""
import torch
import triton
import triton.language as tl


@triton.jit
def quantize_head_weight(W, Q, S, N: tl.constexpr):
    row = tl.program_id(0)*4 + tl.arange(0,4)
    col = tl.arange(0,2048)
    w = tl.load(W+row[:,None]*2048+col[None,:],row[:,None]<N,0).to(tl.float32)
    amax = tl.max(tl.abs(w),1)
    inv = tl.where(amax==0.,0.,tl.div_rn(127.,amax))
    scaled = w*inv[:,None]
    nearest = tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',
        args=[scaled],dtype=tl.float32,is_pure=True,pack=1)
    q = tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8)
    tl.store(Q+row[:,None]*2048+col[None,:],q,row[:,None]<N)
    tl.store(S+row,tl.div_rn(amax,127.),row<N)


def quantize_weight(weight):
    if not (weight.ndim==2 and weight.shape[1]==2048 and weight.shape[0]>=65536
            and weight.dtype==torch.bfloat16 and weight.is_cuda and weight.is_contiguous()):
        raise ValueError('Unsupported vocabulary weight')
    n=weight.shape[0]
    q=torch.empty((n,2048),device=weight.device,dtype=torch.int8)
    s=torch.empty((n,1),device=weight.device,dtype=torch.float32)
    quantize_head_weight[(triton.cdiv(n,4),)](weight,q,s,n,num_warps=4,enable_fp_fusion=False)
    return q.t(),s


def project(x,w,ws,*,kind='matrix',bn=64,bk=256,warps=4,stages=2):
    from vllm import _custom_ops as ops
    from .low_latency_int8_packed_swizzle_candidate import packed_dense
    from .low_latency_w8a8_splitk_candidate import small_int8_mfma
    m,k=x.shape;n=w.shape[1]
    if not (1<=m<=4 and k==2048 and x.dtype==torch.bfloat16 and x.is_cuda
            and w.dtype==torch.int8 and w.stride()==(1,2048)
            and ws.dtype==torch.float32 and ws.is_contiguous() and ws.shape==(n,1)
            and x.device==w.device==ws.device):
        raise ValueError('Unsupported INT8 vocabulary projection')
    q,qs,zp=ops.scaled_int8_quant(x.contiguous(),None,None,symmetric=True)
    if zp is not None:raise RuntimeError('Unexpected symmetric quant zero-point')
    if kind=='matrix':
        return small_int8_mfma(q,w,qs,ws,bn=bn,bk=bk,warps=warps,stages=stages)
    if kind!='packed':raise ValueError(kind)
    out=torch.empty((m,n),device=x.device,dtype=x.dtype)
    packed_dense[(triton.cdiv(n,bn),)](q.view(torch.int32),w.t().view(torch.int32),qs,ws,out,n,k,m,bn,
                                    num_warps=warps,enable_fp_fusion=False)
    return out
