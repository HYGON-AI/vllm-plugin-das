"""One kernel for the live-row mask, expert permutation and MLS input checks."""
import torch
import triton
import triton.language as tl

@triton.jit
def _remap(X,W,Ids,Active,Plan,OutX,OutW,OutIds,Checks):
    r=tl.program_id(0)
    live=tl.load(Active+r)!=0
    j=r*16+tl.arange(0,16)
    logical=tl.where(live,tl.load(Ids+j),-1)
    valid=(logical>=0)&(logical<512)
    physical=tl.load(Plan+logical,valid,-1)
    tl.store(OutIds+j,physical)
    bad_id=(logical < -1)|(logical>=512)
    weights=tl.where(valid,tl.load(W+j),0)
    tl.store(OutW+j,weights)
    any_route=tl.max(valid.to(tl.int32),0)!=0
    c=tl.arange(0,2048)
    ix=r*1536+c
    values=tl.load(X+ix,(c<1536)&any_route,0)
    tl.store(OutX+ix,values,c<1536)
    bad_x=(values & 0x7F80)==0x7F80
    bad_w=(weights & 0x7F800000)==0x7F800000
    if tl.max(bad_id.to(tl.int32),0)!=0:
        tl.atomic_xchg(Checks,0,sem='relaxed')
    if (tl.max(bad_x.to(tl.int32),0)|tl.max(bad_w.to(tl.int32),0))!=0:
        tl.atomic_xchg(Checks+1,0,sem='relaxed')

def remap(x,ids,weights,active,plan):
    n=x.shape[0]
    if not (x.shape==(n,1536) and x.dtype==torch.bfloat16 and n<=128
            and ids.shape==weights.shape==(n,16) and ids.dtype==torch.int64
            and weights.dtype==torch.float32 and plan.shape==(512,) and plan.dtype==torch.int64
            and active.ndim==2 and active.shape[0]>=n and active.shape[1]==1 and active.dtype==torch.bool
            and x.is_cuda and all(t.device==x.device for t in (ids,weights,active,plan))):
        raise ValueError("invalid EP8 activation/plan geometry")
    if not n:return x,ids,weights
    x=x.contiguous();ids=ids.contiguous();weights=weights.contiguous()
    out=torch.empty_like(x); physical=torch.empty_like(ids); w=torch.empty_like(weights)
    checks=torch.ones(2,device=x.device,dtype=torch.int32)
    _remap[(n,)](x.view(torch.int16),weights.view(torch.int32),ids,active.contiguous(),plan,
                 out.view(torch.int16),w.view(torch.int32),physical,checks,num_warps=4)
    torch._assert_async(checks[0],"D8 invalid logical ID")
    torch._assert_async(checks[1],"D8 nonfinite dispatch")
    return out,physical,w

