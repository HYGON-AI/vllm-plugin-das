"""gfx938 fixed-M12 FP8. Weights are permuted bitwise once per model load."""
import torch,triton
import triton.language as tl

def packed(w,mode,bn,bk):
    n,k=w.shape
    if mode=='NN':return w.view(torch.uint8).t().contiguous().view(w.dtype)
    if mode=='TN':return w
    a=w.view(torch.uint8).reshape(n//bn,bn,k//bk,bk)
    if mode=='TILED':a=a.permute(0,2,1,3)
    elif mode=='KMAJOR':a=a.permute(0,2,3,1)
    elif mode=='STRIPE':a=a.permute(2,0,1,3)
    elif mode=='INTER':a=a.permute(2,0,3,1)
    else:raise ValueError(mode)
    return a.contiguous().view(w.dtype)

@triton.jit
def exact113(X,W,A,B,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
             MODE:tl.constexpr):
    tile=tl.program_id(0)
    i=tl.arange(0,16)
    j=tl.arange(0,BN)
    cols=tile*BN+j
    d=tl.arange(0,BK)
    acc=tl.zeros((16,BN),tl.float32)
    for block in range(0,K//BK):
        off=block*BK+d
        a=tl.load(X+i[:,None]*K+off[None,:],i[:,None]<12,0.)
        if MODE==0:
            b=tl.load(W+off[:,None]*N+cols[None,:])
        elif MODE==1:
            b=tl.trans(tl.load(W+cols[:,None]*K+off[None,:]))
        elif MODE==2:
            b=tl.trans(tl.load(W+tile*BN*K+block*BN*BK+j[:,None]*BK+d[None,:]))
        elif MODE==3:
            b=tl.load(W+tile*BN*K+off[:,None]*BN+j[None,:])
        elif MODE==4:
            b=tl.trans(tl.load(W+block*N*BK+cols[:,None]*BK+d[None,:]))
        else:
            b=tl.load(W+block*N*BK+tile*BN*BK+d[:,None]*BN+j[None,:])
        acc=tl.dot(a,b,acc,out_dtype=tl.float32)
    alpha=tl.load(A+i,i<12,0.)
    beta=tl.load(B+cols)
    v=alpha[:,None]*acc
    u=beta[None,:]*v
    tl.store(Y+i[:,None]*N+cols[None,:],u.to(Y.type.element_ty),i[:,None]<12)
def run(x,w,s,b,rule,dtype):
    mode,bn,bk,nw,stages=rule
    n,k=b.numel(),x.size(1)
    assert x.shape==(12,k) and n%bn==0 and k%bk==0 and s.numel()==12
    assert x.is_contiguous() and w.is_contiguous() and w.numel()==n*k and b.is_contiguous() and s.is_contiguous()
    y=torch.empty((12,n),device=x.device,dtype=dtype)
    exact113[(n//bn,)](x,w,s,b,y,n,k,bn,bk,('NN','TN','TILED','KMAJOR','STRIPE','INTER').index(mode),num_warps=nw,num_stages=stages)
    return y

