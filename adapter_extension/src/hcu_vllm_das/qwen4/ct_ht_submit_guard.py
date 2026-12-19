"""HT local MoE submit fast path.

The optimized submission is used whenever its own topology/shape conditions
hold; there is no runtime qualification window.
"""
from collections import Counter
import os
import torch
from . import ct_ht_local_submit as impl

_enabled = os.environ.get('DAS_QWEN4_HT_LOCAL_SUBMIT') == '1'
_live=Counter()


def state():
    return dict(enabled=_enabled, used=dict(_live), variants=len(impl._code))


def apply(ref,route,x,w,ids,p1,p2,packed,out,scale):
    n=ids.shape[0]
    if (not _enabled or not 6104<=n<=16384 or scale is None
        or ids.dtype!=torch.int64 or not route._USE_HT_SUM):
        return ref(x,w,ids,p1,p2,packed,out,scale)
    from .ct_ht_wire import _state
    act=route._activation;gp=route._group;st=route._short
    if (act.state!='active' or act.warps!=1 or _state['wire']!='on'
        or not gp._enabled or not st._enabled):
        return ref(x,w,ids,p1,p2,packed,out,scale)
    plan=route._plan(p1.shape,p2.shape,n,str(out.dtype));key=str(plan[0]);trim='trim:'+key
    if impl.run(x,w,ids,scale,p1,p2,packed,out,plan):
        gp._used[key]+=1;act.active+=1;st._calls[trim]+=1;_state['ep_sum_active']+=1
        _live[key]+=1
        return
    return ref(x,w,ids,p1,p2,packed,out,scale)
