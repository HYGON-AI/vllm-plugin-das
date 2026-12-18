"""Eager HT: use the exact GEMM1 live-slot permutation, no extra sort or host readback."""
import os,torch
from collections import Counter
from .ct_ht_group_silu import grouped

_enabled=os.getenv('DAS_QWEN4_HT_GROUP_GLU')=='1'
_checked=Counter()
_frozen=False
_allowed=set()
_bad=False
_used=Counter()


def state(freeze=False):
    global _frozen
    if freeze:
        assert _enabled and not _bad and not _frozen
        _allowed.update(k for k,v in _checked.items()if v>=8)
        _frozen=True
    return dict(enabled=_enabled,checked=dict(_checked),allowed=sorted(_allowed),bad=_bad,used=dict(_used),frozen=_frozen)


def apply(act,up,ids,order,count,bm):
    global _bad
    n=ids.shape[0];key=str(bm)
    if (not _enabled or act.state!='active' or act.warps!=1 or bm not in (32,64)
        or not 6104<=n<=16384 or ids.shape!=(n,8) or order.numel()!=8*n+256*(bm-1)
        or count.shape!=(1,) or (_frozen and key not in _allowed)
        or (not _frozen and _checked[key]>=12)):
        return act.apply(up,ids)
    q=torch.empty((8*n,512),device=up.device,dtype=torch.int8)
    sc=torch.empty((8*n,1),device=up.device,dtype=torch.float32)
    if not _frozen:
        size=count.item()
        assert 0<=size<=order.numel() and size%bm==0
        good=((ids>=0)&(ids<128)).reshape(-1,1)
        slots=order[:size];live=slots[(slots>=0)&(slots<8*n)].long()
        assert torch.equal(live.sort().values,torch.nonzero(good.view(-1)).view(-1))
        q.fill_(-128);sc.fill_(-1.)
    grouped(up,ids,order,count,q,sc,32,8,True)
    if not _frozen:
        ref=act.apply(up,ids)
        if (not torch.equal(q,torch.where(good,ref[0],-128)) or
            not torch.equal(sc.view(torch.int32),torch.where(good,ref[1],-1.).view(torch.int32))):
            _bad=True
            raise RuntimeError(('activation mismatch',bm,n))
        _checked[key]+=1
        return ref
    act.active+=1
    _used[key]+=1
    return q,sc
