"""Consume live Marlin rows only, leave padded slots untouched."""
import torch, triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit(do_not_specialize=['n'])
def _group_silu(X, IDs, Q, S, Order, Count, n, GROUP:tl.constexpr, SORT:tl.constexpr):
    base=tl.program_id(0)*GROUP
    if SORT:
        if base >= tl.load(Count):
            return
    bid=base+tl.arange(0,GROUP)
    if SORT:
        row=tl.load(Order+bid,mask=bid<tl.load(Count),other=n)
        valid=(row>=0)&(row<n)
    else:
        row=bid
        expert=tl.load(IDs+row,mask=row<n,other=-1)
        valid=(expert>=0)&(expert<128)
    cols=tl.arange(0,512)
    idx=row[:,None]*1024+cols[None,:]
    gate=tl.load(X+idx,mask=valid[:,None],other=0).to(tl.float32)
    up=tl.load(X+512+idx,mask=valid[:,None],other=0).to(tl.float32)
    # The native HIP GLU multiplies the reciprocal, not an exact division.
    power = tl.inline_asm_elementwise('v_exp_f32 $0, $1', constraints='=v,v',
        args=[-gate * 1.4426950408889634], dtype=tl.float32, is_pure=True, pack=1)
    inv = tl.inline_asm_elementwise('v_rcp_f32 $0, $1', constraints='=v,v',
        args=[1.0 + power], dtype=tl.float32, is_pure=True, pack=1)
    silu = (gate * inv).to(tl.bfloat16).to(tl.float32)
    value = (silu * up).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(value),axis=1), 1e-10)
    q = libdevice.nearbyint(value * (127 / peak[:,None])).to(tl.int8)
    tl.store(Q+row[:,None]*512+cols[None,:],q,mask=valid[:,None])
    tl.store(S+row,peak/127,mask=valid)


def grouped(x,ids,order,count,q,s,g,w,sort):
    n=ids.numel()
    assert x.shape==(n,1024) and q.shape==(n,512) and s.shape==(n,1) and order.ndim==1 and count.numel()==1
    assert ids.dtype==order.dtype==count.dtype==torch.int32 and x.dtype==torch.bfloat16 and s.dtype==torch.float32 and q.dtype==torch.int8
    assert all(t.is_contiguous() and t.is_cuda and t.device==x.device for t in (x,q,s,order,count,ids))
    _group_silu[(triton.cdiv(order.numel() if sort else n,g),)](x,ids,q,s,order,count,n,GROUP=g,SORT=sort,num_warps=w,num_stages=1)
