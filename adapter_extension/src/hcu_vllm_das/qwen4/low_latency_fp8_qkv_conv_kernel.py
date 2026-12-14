# SPDX-License-Identifier: Apache-2.0
"""FP8 QKV/conv fusion with native quantization and BF16 projection boundary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_conv(Q,W,QS,WS,C,CW,IDX,AC,Y,
              CSC:tl.constexpr,CSF:tl.constexpr,CST:tl.constexpr,
              M:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    mi=tl.arange(0,16);ni=tl.program_id(0)*BN+tl.arange(0,BN)
    ki=tl.arange(0,BK)
    acc=tl.zeros((16,BN),tl.float32)
    for base in range(0,2048,BK):
        kk=base+ki
        q=tl.load(Q+mi[:,None]*2048+kk[None,:],mi[:,None]<M,0.0)
        w=tl.load(W+ni[None,:]*2048+kk[:,None])
        acc+=tl.dot(q,w)
    qs=tl.load(QS+mi,mi<M,0);ws=tl.load(WS+ni)
    raw=((acc*qs[:,None])*ws[None,:]).to(tl.bfloat16)
    slot=tl.load(IDX).to(tl.int64)
    if (tl.program_id(0)*BN<8192)&(slot>0):
        accepted=tl.load(AC).to(tl.int64)
        ptr=C+slot*CSC+ni*CSF
        h0=tl.load(ptr+(accepted-1)*CST)
        h1=tl.load(ptr+accepted*CST)
        h2=tl.load(ptr+(accepted+1)*CST)
        tl.store(ptr,h1);tl.store(ptr+CST,h2)
        w0=tl.load(CW+ni*4);w1=tl.load(CW+ni*4+1)
        w2=tl.load(CW+ni*4+2);w3=tl.load(CW+ni*4+3)
        for t in tl.static_range(M):
            current=tl.reshape(tl.gather(raw,tl.full((1,BN),t,tl.int32),0),(BN,))
            tl.store(ptr+(2+t)*CST,current)
            v=tl.full((BN,),0.,tl.float32)
            v+=h0*w0;v+=h1*w1;v+=h2*w2;v+=current*w3
            v=v/(1.+tl.exp(-v))
            tl.store(Y+t*12288+ni,v)
            h0=h1;h1=h2;h2=current
    else:
        tl.store(Y+mi[:,None]*12288+ni[None,:],raw,mi[:,None]<M)


def project(q,w,qs,ws,conv_state,conv_weight,state_indices,accepted,*,bn=64,bk=256,warps=4,stages=2,resources=None):
    m=q.shape[0]
    assert m in (2,3,4) and q.shape==(m,2048)
    assert q.dtype==w.dtype==torch.float8_e4m3fn and q.is_contiguous()
    assert w.shape==(2048,12288) and w.stride()==(1,2048)
    assert qs.dtype==ws.dtype==torch.float32 and qs.numel()==m and ws.numel()==12288
    assert qs.is_contiguous() and ws.is_contiguous()
    assert conv_state.shape[1]==8192 and conv_state.shape[2]>=m+2
    assert conv_state.dtype==torch.bfloat16
    assert conv_weight.shape==(8192,4) and conv_weight.is_contiguous() and conv_weight.dtype==torch.bfloat16
    assert state_indices.numel()==accepted.numel()==1
    out=torch.empty((m,12288),device=q.device,dtype=torch.bfloat16)
    k=_qkv_conv[(12288//bn,)](q,w,qs,ws,conv_state,conv_weight,state_indices,accepted,out,*conv_state.stride(),m,bn,bk,num_warps=warps,num_stages=stages)
    if resources is not None:resources.update(registers=k.n_regs,spills=k.n_spills,shared=k.metadata.shared)
    return out
