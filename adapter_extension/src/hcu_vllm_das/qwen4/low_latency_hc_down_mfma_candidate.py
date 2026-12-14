# SPDX-License-Identifier: Apache-2.0
"""HC down projection with fused BF16 SiLU boundary; isolated tuning only."""
import torch
import triton
import triton.language as tl

@triton.jit
def hc_down_mfma(X,W,P,Y,M:tl.constexpr,SX:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr):
    mi=tl.arange(0,16);ni=tl.program_id(0)*BN+tl.arange(0,BN);ki=tl.arange(0,BK)
    split=tl.program_id(1)
    acc=tl.zeros((16,BN),tl.float32)
    for base in range(8192//(SPLIT*BK)):
        kk=split*(8192//SPLIT)+base*BK+ki
        x=tl.load(X+mi[:,None]*SX+kk[None,:],mi[:,None]<M,0)
        w=tl.load(W+ni[None,:]*8192+kk[:,None],ni[None,:]<272,0)
        acc+=tl.dot(x,w)
    if SPLIT==1:
        rounded=acc.to(tl.bfloat16).to(tl.float32)
        low=rounded/4.0
        result=tl.where(ni[None,:]<256,low*tl.sigmoid(low),rounded)
        tl.store(Y+mi[:,None]*272+ni[None,:],result,(mi[:,None]<M)&(ni[None,:]<272))
    else:
        tl.store(P+(split*M+mi[:,None])*272+ni[None,:],acc,(mi[:,None]<M)&(ni[None,:]<272))

@triton.jit
def hc_down_finish(P,Y,M:tl.constexpr,SPLIT:tl.constexpr):
    i=tl.program_id(0)*256+tl.arange(0,256);v=tl.zeros((256,),tl.float32)
    for split in tl.static_range(SPLIT):v+=tl.load(P+split*M*272+i,i<M*272,0)
    rounded=v.to(tl.bfloat16).to(tl.float32);low=rounded/4.0
    result=tl.where(i%272<256,low*tl.sigmoid(low),rounded)
    tl.store(Y+i,result,i<M*272)

def project(x,w,*,bn=16,bk=128,split=1,warps=4,stages=2):
    m=x.shape[0]
    assert 1<=m<=4 and x.shape[1]==8192 and x.stride(1)==1 and w.shape==(272,8192) and w.is_contiguous()
    assert x.dtype==w.dtype==torch.bfloat16 and x.device==w.device
    y=torch.empty((m,272),device=x.device,dtype=x.dtype)
    p=torch.empty((split,m,272),device=x.device,dtype=torch.float32) if split>1 else y
    hc_down_mfma[(triton.cdiv(272,bn),split)](x,w,p,y,m,x.stride(0),bn,bk,split,num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    if split>1:hc_down_finish[(triton.cdiv(m*272,256),)](p,y,m,split,num_warps=4,enable_fp_fusion=False)
    return y
