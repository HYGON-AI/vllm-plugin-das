"""Static HY4 projection variants, preserving FP8 dot and FP32 rescaling order."""
import torch
import triton
import triton.language as tl
ROWS=(6,12,18,24)
DIMS=((1024,8192),(1024,16384),(3072,8192),(3072,16384))
LAYOUTS=('TN','NN','P128')
def variants(m):
    # BM, BN, BK, warps, stages. N and K exactly divide the selected block.
    bm=16 if m<=16 else 32
    common=((32,128,1,2),(32,128,2,2),(32,256,2,2),(64,64,2,2),
            (64,128,2,2),(64,128,4,2),(64,256,4,2),(128,128,4,2))
    for layout in LAYOUTS:
        for bn,bk,nw,stages in common:
            if layout=='P128' and bk!=128:continue
            yield layout,bm,bn,bk,nw,stages
        for bn,nw in ((32,1),(64,2)):
            yield layout,bm,bn,128,nw,3
    for bn,bk,nw in ((16,128,1),(16,256,1),(32,64,1),(128,64,2),(128,256,4)):
        yield 'TN',bm,bn,bk,nw,2
    for bn,bk,nw in ((32,128,2),(64,128,4),(64,256,4),(128,128,4)):
        yield 'TN',64,bn,bk,nw,2
    if bm==16:
        for bn,bk,nw in ((32,128,1),(64,128,2),(64,256,4),(128,128,4)):
            yield 'TN',32,bn,bk,nw,2
def pack(weight,layout):
    # weight is checkpoint [N,K]. Copy bytes only, never convert FP8 values.
    n,k=weight.shape
    if layout=='TN':return weight
    raw=weight.view(torch.uint8)
    if layout=='NN':return raw.t().contiguous().view(weight.dtype)
    assert layout=='P128' and k%128==0
    return raw.view(n,k//128,128).transpose(0,1).contiguous().view(weight.dtype)
@triton.jit
def small78(a,b,sa,sb,y,M,K,N,MODE:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    # Single row block, no split-K, no inter-CTA reduction.
    m=tl.arange(0,BM)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),tl.float32)
    for i in range(0,tl.cdiv(K,BK)):
        kk=i*BK+k
        x=tl.load(a+m[:,None]*K+kk[None,:],mask=m[:,None]<M,other=0.)
        if MODE==0:
            v=tl.trans(tl.load(b+n[:,None]*K+kk[None,:]))
        elif MODE==1:
            v=tl.load(b+kk[:,None]*N+n[None,:])
        else:
            v=tl.trans(tl.load(b+i*N*BK+n[:,None]*BK+k[None,:]))
        acc=tl.dot(x,v,acc,out_dtype=tl.float32)
    alpha=tl.load(sa+m,mask=m<M,other=0.)
    beta=tl.load(sb+n)
    acc=alpha[:,None]*acc.to(tl.float32)
    acc=beta[None,:]*acc.to(tl.float32)
    tl.store(y+m[:,None]*N+n[None,:],acc.to(y.type.element_ty),mask=m[:,None]<M)
def project(a,b,sa,sb,cfg,dtype=torch.bfloat16):
    layout,bm,bn,bk,nw,stages=cfg
    m,k=a.shape
    n=sb.numel()
    assert m in ROWS and (k,n) in DIMS and bm>=m and n%bn==0 and k%bk==0
    assert layout!='P128' or bk==128
    assert b.numel()==n*k and a.is_contiguous() and b.is_contiguous()
    y=torch.empty((m,n),device=a.device,dtype=dtype)
    small78[(n//bn,)](a,b,sa,sb,y,m,k,n,LAYOUTS.index(layout),bm,bn,bk,num_warps=nw,num_stages=stages)
    return y
