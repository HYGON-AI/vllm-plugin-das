"""Eager HT: use the exact GEMM1 live-slot permutation, no extra sort or host readback."""
import os,torch
from collections import Counter
from .ct_ht_group_silu import grouped

_enabled=os.getenv('DAS_QWEN4_HT_GROUP_GLU')=='1'
_used=Counter()


def state():
    return dict(enabled=_enabled, used=dict(_used))


def apply(act,up,ids,order,count,bm):
    n=ids.shape[0]
    if (not _enabled or act.state!='active' or act.warps!=1 or bm not in (32,64)
        or not 6104<=n<=16384 or ids.shape!=(n,8) or order.numel()!=8*n+256*(bm-1)
        or count.shape!=(1,)):
        return act.apply(up,ids)
    q=torch.empty((8*n,512),device=up.device,dtype=torch.int8)
    sc=torch.empty((8*n,1),device=up.device,dtype=torch.float32)
    grouped(up,ids,order,count,q,sc,32,8,True)
    act.active+=1
    _used[str(bm)]+=1
    return q,sc
