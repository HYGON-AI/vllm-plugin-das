"""Opt-in wide GDN prefill: same contiguous states and checkpoint boundaries.
Only checked 8192-token pure prefill is eligible. No scheduler or model change.
"""
import os
from collections import Counter
_MODE='off'
_H=False
_O=False
_CT=Counter()
_REPORT=[]
_TAG='_w4a8_chunk_o_bench_pure_c16_v1'

def policy(mode):
    global _MODE,_H,_O
    assert os.environ.get('DAS_QWEN4_HT_GDN_WIDE')=='1'
    if mode=='check':
        assert _MODE=='off'
        _MODE='check'
    elif mode=='on':
        assert _MODE=='check'
        _H=not _CT['bad_h'] and all(_CT['h'+str(g)]>=4 for g in (1,2))
        _O=not _CT['bad_o'] and all(_CT['o'+str(g)]>=4 for g in (1,2))
        _MODE='on'
    elif mode!='status':raise RuntimeError(mode)
    return dict(mode=_MODE,counts=dict(_CT),h=_H,o=_O,comparison=_REPORT)

def group(n):return 1 if n<=32 else 2

def want_o():return _O or (_MODE=='check' and not _CT['bad_o'])

def check_o(shape,out,native):
    if _MODE=='on':
        assert _O
        _CT['used_o']+=1
        return True
    assert _MODE=='check'
    import torch
    branch='o'+str(group(shape[0]))
    if _CT[branch]<8:
        orig=native()
        if not torch.equal(orig.view(torch.int16),out.view(torch.int16)):
            _CT['bad_o']+=1
            raise RuntimeError('wide GDN O diverged')
        _CT[branch]+=1
    return False  # never return an unqualified result in shadow mode

def dispatch_h(kw,orig,op):
    if not _H and _MODE!='check':return orig(**kw)
    cu=kw['cu_seqlens'];ci=kw['chunk_indices'];co=kw['chunk_offsets'];tag=getattr(ci,_TAG,None)
    n=cu.shape[0]-1
    if (tag is None or tag[0] is not cu or tag[1][:3]!=(n,8192,len(ci)) or not 17<=n<=64
            or not 128<=len(ci)<=143 or kw['k'].shape[1]!=8192 or str(cu.dtype)!='torch.int32'
            or str(ci.dtype)!='torch.int32' or kw['initial_state'] is None
            or not kw['output_final_state'] or not kw['save_new_value']):
        _CT['fallback_h']+=1
        return orig(**kw)
    if _MODE=='on':
        assert _H
        _CT['used_h']+=1
        return op(**kw,transpose_state_layout=True)
    base=orig(**kw);branch='h'+str(group(n))
    if _CT[branch]>=8 or _CT['bad_h']:return base
    import torch
    vec=getattr(ci,'_ht_gdn_wide_cpu_cu');assert len(vec)==n+1
    candidate=op(**kw,transpose_state_layout=True)
    # Actual state hand-off must agree exactly with <=16 sequence calls.
    pos=0;acc=0
    for i in range(0,n,16):
        j=min(i+16,n);end=vec[j];cnt=sum((vec[z+1]-vec[z]+63)//64 for z in range(i,j));start=vec[i]
        assert start==pos and cnt>0
        local=dict(kw)
        for key in ('k','w','u','g'):local[key]=kw[key][:,start:end]
        sub_ci=ci[acc:acc+cnt].clone();sub_ci[:,0]-=i
        local.update(initial_state=kw['initial_state'][i:j],cu_seqlens=cu[i:j+1]-start,
                     chunk_offsets=co[i:j+int(len(co)==n+1)]-acc,chunk_indices=sub_ci)
        small=op(**local,transpose_state_layout=True)
        for x,y in zip(small,(candidate[0][:,acc:acc+cnt],candidate[1][:,start:end],candidate[2][i:j])):
            if x.shape!=y.shape or x.dtype!=y.dtype or not torch.equal(x.view(torch.int16),y.view(torch.int16)):
                _CT['bad_h']+=1
                raise RuntimeError('wide DeltaH not equal to <=16 partitions')
        acc+=cnt;pos=end
    assert pos==8192 and acc==len(ci)
    # Independently compare to the previous Triton fallback (different reduction).
    errors=[]
    for x,y in zip(candidate,base):
        assert x.dtype==y.dtype and x.shape==y.shape
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        diff=x.float()-y.float();rel=float(diff.norm()/y.float().norm().clamp_min(1e-12))
        errors.append(dict(relative_l2=rel,max_abs=float(diff.abs().max()),bitwise=torch.equal(x.view(torch.int16),y.view(torch.int16))))
        if not rel<=.005:_CT['bad_h']+=1
    _REPORT.append(dict(n=n,nt=len(ci),split_bits=True,vs_triton=errors));_CT[branch]+=1
    return base
