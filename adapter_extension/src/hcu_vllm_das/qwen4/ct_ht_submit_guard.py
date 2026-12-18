"""Enable the submit path only after bitwise comparison with the existing path."""
from collections import Counter
import torch
from . import ct_ht_local_submit as impl

_mode='off'
_bad=0
_checked=Counter()
_live=Counter()
_allowed=set()


def report(mode):
    global _mode
    if mode=='check':
        assert _mode=='off'
        _mode='shadow'
    elif mode=='on':
        assert _mode=='shadow' and not _bad
        _allowed.update(k for k,v in _checked.items() if v>=8)
        _mode='live'
    return dict(mode=_mode,bad=_bad,checked=dict(_checked),used=dict(_live),allowed=sorted(_allowed),variants=len(impl._code))


def apply(ref,route,x,w,ids,p1,p2,packed,out,scale):
    global _bad
    n=ids.shape[0]
    if _mode=='off' or not 6104<=n<=16384 or scale is None or ids.dtype!=torch.int64 or not route._USE_HT_SUM:
        return ref(x,w,ids,p1,p2,packed,out,scale)
    from .ct_ht_wire import _state
    act=route._activation;gp=route._group;st=route._short
    if (act.state!='active' or act.warps!=1 or _state['wire']!='on' or _state['check_ids'] or _state['fixed']
        or _state['ep_sum_trials']<8 or _state['ep_sum_bad']):
        return ref(x,w,ids,p1,p2,packed,out,scale)
    plan=route._plan(p1.shape,p2.shape,n,str(out.dtype));key=str(plan[0]);trim='trim:'+key
    if _mode=='shadow':
        ref(x,w,ids,p1,p2,packed,out,scale)
        if _checked[key]<12:
            tmp=torch.empty_like(out);tmp.fill_(float('nan'))
            if impl.run(x,w,ids,scale,p1,p2,packed,tmp,plan):
                if not torch.equal(out.view(torch.int16),tmp.view(torch.int16)):
                    _bad+=1
                    raise RuntimeError(('HT local submit output mismatch',n,key))
                _checked[key]+=1
        return
    if (key in _allowed and gp._frozen and key in gp._allowed and st._frozen and trim in st._allowed
        and impl.run(x,w,ids,scale,p1,p2,packed,out,plan)):
        gp._used[key]+=1;act.active+=1;st._calls[trim]+=1;_state['ep_sum_active']+=1
        _live[key]+=1
        return
    return ref(x,w,ids,p1,p2,packed,out,scale)
